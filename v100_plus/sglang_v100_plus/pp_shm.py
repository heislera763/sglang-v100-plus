"""Single-host shared-memory control, output, and proxy-header transport for PP2.

Replaces per-step Gloo TCP roundtrips on a single 8-GPU host with lock-free
64-bit tagged /dev/shm ring slots (and falls back cleanly to stock Gloo/NCCL
whenever a payload is non-empty or outside the fast-path layout).
"""

from __future__ import annotations

import atexit
import ctypes
import logging
import os
import time
from multiprocessing import shared_memory
from typing import Any, Dict, List, Optional, Tuple
from unittest.mock import patch

import torch
import torch.distributed as dist

logger = logging.getLogger(__name__)

_RING = 4
_VAL_BITS = 40
_TAG_BITS = 23
_TAG_MASK = (1 << _TAG_BITS) - 1
_VAL_MASK = (1 << _VAL_BITS) - 1
_MAX_TP = 8
_MAX_DFLY_WIDTH = 16

# Layout offsets in int64 words for the unified PP2 SHM segment:
# [0 .. 8)          : PP0->PP1 req link (4 slots x 2: hdr, ack)
# [8 .. 124)        : PP1->PP0 DFLY output link (4 slots x 29: hdr, payload[20], ack[8])
# [124 .. 252)      : PP0->PP1 proxy link (8 pairs x 4 slots x 4: meta0, meta1, hdr, ack)
_REQ_BASE = 0
_REQ_SLOT_STRIDE = 2
_OUT_BASE = _REQ_BASE + _RING * _REQ_SLOT_STRIDE  # 8
_OUT_PAYLOAD_LEN = 20  # max width 16 + 3 scalars + 1 spare
_OUT_SLOT_STRIDE = 1 + _OUT_PAYLOAD_LEN + _MAX_TP  # 29
_PROXY_BASE = _OUT_BASE + _RING * _OUT_SLOT_STRIDE  # 124
_PROXY_SLOT_STRIDE = 4
_PROXY_PAIR_STRIDE = _RING * _PROXY_SLOT_STRIDE  # 16
_TOTAL_WORDS = _PROXY_BASE + _MAX_TP * _PROXY_PAIR_STRIDE  # 252

_DTYPE_TO_CODE = {
    torch.float16: 1,
    torch.bfloat16: 2,
}
_CODE_TO_DTYPE = {v: k for k, v in _DTYPE_TO_CODE.items()}

_DFLY_FAST_KEYS = frozenset(
    {
        "next_token_ids",
        "spec_accept_lens",
        "spec_new_seq_lens",
        "spec_bonus_tokens",
    }
)


class _NoopWork:
    def wait(self):
        return True


class _NoopP2PWork:
    __slots__ = ("work", "tensor")

    def __init__(self):
        self.work = _NoopWork()
        self.tensor = None


_NOOP_P2P_WORK = _NoopP2PWork()


def make_shm_sent_work() -> List[_NoopP2PWork]:
    # _pp_commit_comm_work calls work.clear() in place, so return a fresh list.
    return [_NOOP_P2P_WORK]


def _wait_tag(table, index: int, expected_tag: int, timeout_s: float, label: str) -> int:
    """Spin briefly (~500 us) with sched_yield, then back off to 50 us sleep."""
    x = table[index]
    if (x >> _VAL_BITS) == expected_tag:
        return x & _VAL_MASK
    spins = 0
    spin_end = None
    deadline = None
    while (x >> _VAL_BITS) != expected_tag:
        spins += 1
        if spins < 256:
            os.sched_yield()
        else:
            now = time.monotonic()
            if spin_end is None:
                spin_end = now + 0.0005
                deadline = now + timeout_s
            elif now < spin_end:
                os.sched_yield()
            elif now > deadline:
                raise RuntimeError(
                    f"PP2 SHM transport timed out after {timeout_s:.0f}s waiting on {label}"
                )
            else:
                time.sleep(0.00005)
        x = table[index]
    return x & _VAL_MASK


class PP2ShmTransport:
    """Unified single-host SHM rings for PP2 req-poll, DFLY outputs, and proxy headers."""

    def __init__(
        self,
        *,
        world_cpu_group: dist.ProcessGroup,
        tp_cpu_group: Optional[dist.ProcessGroup],
        pp_rank: int,
        tp_rank: int,
        tp_size: int,
        device: torch.device | str,
    ):
        from sglang.srt.managers.scheduler_components.shm_tag_exchange import (
            ShmTagExchange,
        )
        from sglang.srt.utils.stale_shm_cleanup import make_shm_name

        self.pp_rank = int(pp_rank)
        self.tp_rank = int(tp_rank)
        self.tp_size = int(tp_size)
        self.device = torch.device(device)
        self.timeout_s = float(
            os.environ.get("TORCH_DISTRIBUTED_DEFAULT_TIMEOUT", "1800")
        )
        self._closed = False

        nbytes = _TOTAL_WORDS * 8
        world_ranks = dist.get_process_group_ranks(world_cpu_group)
        world_rank = dist.get_rank(world_cpu_group)
        self._creator = world_rank == 0
        if self._creator:
            self.shm = shared_memory.SharedMemory(
                create=True, size=nbytes, name=make_shm_name("v100pp2")
            )
            self.shm.buf[:nbytes] = bytes(nbytes)
            dist.broadcast_object_list(
                [self.shm.name], src=world_ranks[0], group=world_cpu_group
            )
        else:
            recv = [None]
            dist.broadcast_object_list(
                recv, src=world_ranks[0], group=world_cpu_group
            )
            with patch(
                "multiprocessing.resource_tracker.register", lambda *a, **k: None
            ):
                self.shm = shared_memory.SharedMemory(name=recv[0])

        self.table = (ctypes.c_int64 * _TOTAL_WORDS).from_buffer(self.shm.buf)
        dist.barrier(group=world_cpu_group)
        # All peers have mapped the segment; unlink immediately so SIGKILL cannot leak /dev/shm.
        self._unlinked = False
        if self._creator:
            try:
                self.shm.unlink()
                self._unlinked = True
            except FileNotFoundError:
                self._unlinked = True

        # Intra-stage TP SHM exchange for recv_requests (same-node TP > 1).
        self.tp_recv_exchange = (
            ShmTagExchange(tp_cpu_group, f"v100r{self.pp_rank}")
            if tp_cpu_group is not None and self.tp_size > 1
            else None
        )

        # Per-channel monotonically increasing sequence counters (starts at 1; 0 = empty).
        self._req_seq = 0
        self._out_seq = 0
        self._proxy_seq = 0

        # Preallocated pinned host + small GPU buffers for DFLY output fast path.
        self._pin_out_send: Optional[torch.Tensor] = None
        self._pin_out_recv: Optional[torch.Tensor] = None
        self._gpu_out_recv: Optional[torch.Tensor] = None
        if self.device.type == "cuda":
            if self.pp_rank == 1 and self.tp_rank == 0:
                self._pin_out_send = torch.empty(
                    (_OUT_PAYLOAD_LEN,), dtype=torch.int64, pin_memory=True
                )
            elif self.pp_rank == 0:
                self._pin_out_recv = torch.empty(
                    (3,), dtype=torch.int64, pin_memory=True
                )
                self._gpu_out_recv = torch.empty(
                    (2, 3), dtype=torch.int64, device=self.device
                )

        # Double-buffered small proxy receive buffers on PP1 (indexed by seq & 1).
        self._proxy_recv_cache: Dict[
            Tuple[int, int, torch.dtype], Tuple[List[torch.Tensor], List[torch.Tensor]]
        ] = {}

        atexit.register(self.close)

    def close(self):
        if self._closed:
            return
        self._closed = True
        if self.tp_recv_exchange is not None:
            self.tp_recv_exchange.close()
            self.tp_recv_exchange = None
        try:
            del self.table
        except Exception:
            pass
        try:
            self.shm.close()
            if self._creator and not self._unlinked:
                self.shm.unlink()
                self._unlinked = True
        except Exception:
            pass

    # --- Channel 1: PP0 -> PP1 request poll (empty fast path) ---

    def send_req_flag(self, has_payload: bool) -> None:
        self._req_seq += 1
        seq = self._req_seq
        slot = seq & (_RING - 1)
        base = _REQ_BASE + slot * _REQ_SLOT_STRIDE
        if seq > _RING:
            prev_tag = (seq - _RING) & _TAG_MASK
            _wait_tag(self.table, base + 1, prev_tag, self.timeout_s, "pp_req_ack")
        tag = seq & _TAG_MASK
        self.table[base] = (tag << _VAL_BITS) | (1 if has_payload else 0)

    def recv_req_flag(self) -> int:
        self._req_seq += 1
        seq = self._req_seq
        slot = seq & (_RING - 1)
        base = _REQ_BASE + slot * _REQ_SLOT_STRIDE
        tag = seq & _TAG_MASK
        flag = _wait_tag(self.table, base, tag, self.timeout_s, "pp_req_hdr")
        self.table[base + 1] = tag << _VAL_BITS
        return flag

    # --- Channel 2: PP1 TP0 -> PP0 all TP ranks DFLY 1-req output ---

    def can_fast_send_dfly_output(self, tensor_dict: Dict[str, Any]) -> bool:
        keys = set(tensor_dict.keys())
        keys.discard("__v100_dfly_wire_pack__")
        if keys != _DFLY_FAST_KEYS:
            return False
        nt = tensor_dict["next_token_ids"]
        al = tensor_dict["spec_accept_lens"]
        nsl = tensor_dict["spec_new_seq_lens"]
        bt = tensor_dict["spec_bonus_tokens"]
        if not (
            torch.is_tensor(nt)
            and torch.is_tensor(al)
            and torch.is_tensor(nsl)
            and torch.is_tensor(bt)
        ):
            return False
        width = nt.numel()
        return (
            1 <= width <= _MAX_DFLY_WIDTH
            and al.numel() == 1
            and nsl.numel() == 1
            and bt.numel() == 1
            and nt.ndim == 1
            and al.ndim == 1
            and nsl.ndim == 1
            and bt.ndim == 1
        )

    def send_dfly_output_fast(
        self,
        tensor_dict: Dict[str, Any],
        ready_event: Optional[torch.Event],
    ) -> None:
        """Called on PP1 (last stage). Only TP0 copies 80B to pinned RAM and publishes SHM."""
        if self.tp_rank != 0:
            return
        self._out_seq += 1
        seq = self._out_seq
        slot = seq & (_RING - 1)
        base = _OUT_BASE + slot * _OUT_SLOT_STRIDE
        ack_base = base + 1 + _OUT_PAYLOAD_LEN
        if seq > _RING:
            prev_tag = (seq - _RING) & _TAG_MASK
            for r in range(self.tp_size):
                _wait_tag(
                    self.table,
                    ack_base + r,
                    prev_tag,
                    self.timeout_s,
                    f"dfly_out_ack[{r}]",
                )

        wire_pack = tensor_dict.get("__v100_dfly_wire_pack__")
        nt = tensor_dict["next_token_ids"]
        nsl = tensor_dict["spec_new_seq_lens"]
        width = int(nt.numel())
        n_words = width + 3
        mode = width | (0x20 if nsl.dtype == torch.int64 else 0)
        if wire_pack is None:
            al = tensor_dict["spec_accept_lens"]
            bt = tensor_dict["spec_bonus_tokens"]
            if nt.is_cuda:
                if ready_event is not None:
                    torch.cuda.current_stream(self.device).wait_event(ready_event)
                wire_pack = torch.cat(
                    (
                        nt.to(torch.int64),
                        al.to(torch.int64),
                        nsl.to(torch.int64),
                        bt.to(torch.int64),
                    )
                )
            else:
                vals = (
                    nt.to(torch.int64).tolist()
                    + [int(al.item()), int(nsl.item()), int(bt.item())]
                )
                for i, v in enumerate(vals):
                    self.table[base + 1 + i] = v
                tag = seq & _TAG_MASK
                self.table[base] = (tag << _VAL_BITS) | mode
                return
        elif wire_pack.is_cuda and ready_event is not None:
            torch.cuda.current_stream(self.device).wait_event(ready_event)

        if wire_pack.is_cuda:
            pin = self._pin_out_send[:n_words]
            pin.copy_(wire_pack, non_blocking=False)
            vals = pin.tolist()
        else:
            vals = wire_pack.to(torch.int64).tolist()

        for i in range(n_words):
            self.table[base + 1 + i] = int(vals[i])
        tag = seq & _TAG_MASK
        self.table[base] = (tag << _VAL_BITS) | mode

    def send_dfly_output_fallback(self) -> None:
        """Signal PP0 ranks that this output travels over the stock wire transport."""
        if self.tp_rank != 0:
            return
        self._out_seq += 1
        seq = self._out_seq
        slot = seq & (_RING - 1)
        base = _OUT_BASE + slot * _OUT_SLOT_STRIDE
        ack_base = base + 1 + _OUT_PAYLOAD_LEN
        if seq > _RING:
            prev_tag = (seq - _RING) & _TAG_MASK
            for r in range(self.tp_size):
                _wait_tag(
                    self.table,
                    ack_base + r,
                    prev_tag,
                    self.timeout_s,
                    f"dfly_out_ack[{r}]",
                )
        tag = seq & _TAG_MASK
        self.table[base] = tag << _VAL_BITS  # mode = 0 -> fallback

    def recv_dfly_output(self) -> Optional[Dict[str, Any]]:
        """Called on PP0 (first stage). Returns fast-path dict or None for stock wire fallback."""
        self._out_seq += 1
        seq = self._out_seq
        slot = seq & (_RING - 1)
        base = _OUT_BASE + slot * _OUT_SLOT_STRIDE
        ack_base = base + 1 + _OUT_PAYLOAD_LEN
        tag = seq & _TAG_MASK
        mode = _wait_tag(self.table, base, tag, self.timeout_s, "dfly_out_hdr")
        if mode == 0:
            self.table[ack_base + self.tp_rank] = tag << _VAL_BITS
            return None

        width = int(mode & 0x1F)
        nsl_dtype = torch.int64 if (mode & 0x20) else torch.int32
        n_words = width + 3
        vals = [int(self.table[base + 1 + i]) for i in range(n_words)]
        self.table[ack_base + self.tp_rank] = tag << _VAL_BITS

        accept_len = vals[width]
        new_seq_len = vals[width + 1]
        bonus_tok = vals[width + 2]

        next_token_ids_cpu = torch.tensor(vals[:width], dtype=torch.int64)
        accept_lens_cpu = torch.tensor([accept_len], dtype=torch.int32)
        new_seq_lens_cpu = torch.tensor([new_seq_len], dtype=nsl_dtype)

        if self.device.type == "cuda":
            pin = self._pin_out_recv
            pin[0] = accept_len
            pin[1] = new_seq_len
            pin[2] = bonus_tok
            gpu_slot = self._gpu_out_recv[seq & 1]
            gpu_slot.copy_(pin, non_blocking=True)
            accept_lens_gpu = gpu_slot[0:1].to(torch.int32)
            new_seq_lens_gpu = (
                gpu_slot[1:2]
                if nsl_dtype == torch.int64
                else gpu_slot[1:2].to(nsl_dtype)
            )
            bonus_gpu = gpu_slot[2:3]
            return {
                "next_token_ids": next_token_ids_cpu,
                "spec_accept_lens": accept_lens_gpu,
                "spec_new_seq_lens": new_seq_lens_gpu,
                "spec_bonus_tokens": bonus_gpu,
                "__v100_host_scalars__": (
                    new_seq_lens_cpu,
                    next_token_ids_cpu,
                    accept_lens_cpu,
                ),
            }

        return {
            "next_token_ids": next_token_ids_cpu,
            "spec_accept_lens": accept_lens_cpu,
            "spec_new_seq_lens": new_seq_lens_cpu,
            "spec_bonus_tokens": torch.tensor([bonus_tok], dtype=torch.int64),
            "__v100_host_scalars__": (
                new_seq_lens_cpu,
                next_token_ids_cpu,
                accept_lens_cpu,
            ),
        }

    # --- Channel 3: PP0 -> PP1 single-tensor proxy header (zero Gloo TCP!) ---

    def _proxy_slot_base(self, seq: int) -> int:
        slot = seq & (_RING - 1)
        return _PROXY_BASE + self.tp_rank * _PROXY_PAIR_STRIDE + slot * _PROXY_SLOT_STRIDE

    def send_proxy_fast(
        self,
        scheduler,
        tensor_dict: Dict[str, Any],
        ready_event: Optional[torch.Event],
    ) -> Optional[List]:
        """Fast SHM-header + raw NCCL shard send for single-tensor hidden_states proxy.

        Returns list of P2PWork on fast path, or None if caller must use stock Gloo path.
        """
        from sglang.srt.distributed.parallel_state import P2PWork

        self._proxy_seq += 1
        seq = self._proxy_seq
        base = self._proxy_slot_base(seq)
        if seq > _RING:
            prev_tag = (seq - _RING) & _TAG_MASK
            _wait_tag(self.table, base + 3, prev_tag, self.timeout_s, "pp_proxy_ack")

        keys = set(tensor_dict.keys())
        keys.discard("__msg_type__")
        t = tensor_dict.get("hidden_states") if keys == {"hidden_states"} else None
        dtype_code = _DTYPE_TO_CODE.get(t.dtype, 0) if torch.is_tensor(t) else 0
        can_fast = (
            t is not None
            and t.is_cuda
            and t.ndim == 2
            and t.is_contiguous()
            and dtype_code != 0
            and t.numel() > 0
            and (t.numel() % self.tp_size == 0)
            and t.shape[0] < (1 << 30)
            and t.shape[1] < (1 << 30)
        )
        tag = seq & _TAG_MASK
        if not can_fast:
            self.table[base + 0] = 0
            self.table[base + 1] = 0
            self.table[base + 2] = tag << _VAL_BITS
            return None

        rows, cols = int(t.shape[0]), int(t.shape[1])
        self.table[base + 0] = rows
        self.table[base + 1] = (cols << 4) | dtype_code
        self.table[base + 2] = (tag << _VAL_BITS) | 1

        shard = t.reshape(self.tp_size, -1)[self.tp_rank]
        pp_group = scheduler.pp_group
        dst = pp_group.ranks[(pp_group.rank_in_group + 1) % pp_group.world_size]
        with scheduler.pp_comm_stream_ctx:
            if ready_event is not None:
                scheduler.device_module.current_stream().wait_event(ready_event)
            work = dist.isend(shard, dst=dst, group=pp_group.device_group)
        return [P2PWork(work, shard)]

    def recv_proxy_fast(self, scheduler) -> Optional[Tuple[Dict[str, torch.Tensor], Optional[torch.Event]]]:
        """Receive single-tensor proxy via SHM header + raw NCCL irecv + all_gather.

        Returns (tensor_dict, recv_event) on fast path, or None to fall back to stock Gloo.
        """
        self._proxy_seq += 1
        seq = self._proxy_seq
        base = self._proxy_slot_base(seq)
        tag = seq & _TAG_MASK
        mode = _wait_tag(self.table, base + 2, tag, self.timeout_s, "pp_proxy_hdr")
        if mode == 0:
            self.table[base + 3] = tag << _VAL_BITS
            return None

        rows = int(self.table[base + 0])
        meta1 = int(self.table[base + 1])
        self.table[base + 3] = tag << _VAL_BITS

        cols = meta1 >> 4
        dtype = _CODE_TO_DTYPE[meta1 & 0xF]
        shard_numel = (rows * cols) // self.tp_size

        # Reuse double-buffered GPU storage for small decode/verify shapes (rows <= 64).
        if rows <= 64:
            key = (rows, cols, dtype)
            cached = self._proxy_recv_cache.get(key)
            if cached is None:
                slices = [
                    torch.empty((shard_numel,), dtype=dtype, device=self.device)
                    for _ in range(2)
                ]
                fulls = [
                    torch.empty((rows, cols), dtype=dtype, device=self.device)
                    for _ in range(2)
                ]
                cached = (slices, fulls)
                self._proxy_recv_cache[key] = cached
            buf_idx = seq & 1
            recv_slice = cached[0][buf_idx]
            recv_full = cached[1][buf_idx]
        else:
            recv_slice = torch.empty((shard_numel,), dtype=dtype, device=self.device)
            recv_full = torch.empty((rows, cols), dtype=dtype, device=self.device)

        pp_group = scheduler.pp_group
        src = pp_group.ranks[(pp_group.rank_in_group - 1) % pp_group.world_size]
        with scheduler.pp_comm_stream_ctx:
            work = dist.irecv(recv_slice, src=src, group=pp_group.device_group)
            work.wait()
            if self.tp_size > 1:
                scheduler.attn_tp_group.all_gather_into_tensor(
                    recv_full.reshape(-1), recv_slice
                )
            else:
                recv_full.reshape(-1).copy_(recv_slice)
            recv_event = scheduler._pp_record_comm_event()
        return {"hidden_states": recv_full}, recv_event


def maybe_create_pp2_shm(scheduler) -> Optional[PP2ShmTransport]:
    """Create unified PP2 SHM transport when running single-host PP2 single-request."""
    if not dist.is_initialized():
        return None
    from sglang.srt.distributed.parallel_state import in_the_same_node_as
    from sglang.srt.runtime_context import get_device, get_parallel

    parallel = get_parallel()
    if (
        parallel.pp_size != 2
        or parallel.attn_dp_size != 1
        or parallel.attn_cp_size != 1
        or get_device().sleep_on_idle
        or getattr(scheduler, "recv_skipper", None) is not None
    ):
        return None
    world_group = getattr(scheduler, "world_group", None)
    if world_group is None or getattr(world_group, "cpu_group", None) is None:
        return None
    try:
        if not all(in_the_same_node_as(world_group.cpu_group, source_rank=0)):
            return None
    except Exception:
        return None

    tp_group = parallel.tp_group
    tp_cpu = getattr(tp_group, "cpu_group", None) if tp_group is not None else None
    transport = PP2ShmTransport(
        world_cpu_group=world_group.cpu_group,
        tp_cpu_group=tp_cpu,
        pp_rank=parallel.pp_rank,
        tp_rank=parallel.attn_tp_rank,
        tp_size=parallel.tp_size,
        device=getattr(scheduler, "device", "cuda"),
    )
    logger.info(
        "V100 PP2 single-host SHM transport enabled (pp_rank=%d tp_rank=%d tp_size=%d)",
        parallel.pp_rank,
        parallel.attn_tp_rank,
        parallel.tp_size,
    )
    return transport
