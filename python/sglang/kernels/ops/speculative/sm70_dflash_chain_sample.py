"""Fused SM70 DFlash/DFly target-only linear-chain sampler and commit packer."""

from typing import Optional

import torch

from sglang.kernels.jit.utils import cache_once, load_jit
from sglang.srt.runtime_context import get_buffer

_CHUNKS = 32
_MAX_BS = 4
_MAX_WIDTH = 16


@cache_once
def _module():
    return load_jit(
        "sm70_dflash_chain_sample",
        cuda_files=["speculative/sm70_dflash_chain_sample.cuh"],
        cuda_wrappers=[
            ("sample", "sm70_dflash_chain_sample_run"),
            ("commit_pack", "sm70_dflash_commit_pack_run"),
        ],
    )


def sm70_dflash_chain_sample_supported(
    candidates: torch.Tensor,
    logits: torch.Tensor,
    sampling_info,
) -> bool:
    if (
        sampling_info is None
        or sampling_info.is_all_greedy
        or sampling_info.need_top_p_sampling
        or sampling_info.need_top_k_sampling
        or sampling_info.need_min_p_sampling
        or getattr(sampling_info, "sampling_seed", None) is not None
    ):
        return False
    if (
        not logits.is_cuda
        or not candidates.is_cuda
        or logits.device != candidates.device
        or logits.dtype != torch.float32
        or candidates.dtype != torch.int64
        or logits.ndim != 2
        or candidates.ndim != 2
        or not logits.is_contiguous()
        or not candidates.is_contiguous()
        or logits.data_ptr() % 16 != 0
    ):
        return False
    bs, width = candidates.shape
    if not (
        1 <= bs <= _MAX_BS
        and 1 <= width <= _MAX_WIDTH
        and logits.shape[0] == bs * width
        and logits.shape[1] > 0
    ):
        return False
    temps = sampling_info.temperatures
    if (
        not torch.is_tensor(temps)
        or not temps.is_cuda
        or temps.device != logits.device
        or temps.dtype != torch.float32
        or temps.numel() != bs
    ):
        return False
    return torch.cuda.get_device_capability(logits.device) == (7, 0)


def sm70_dflash_chain_sample(
    candidates: torch.Tensor,
    logits: torch.Tensor,
    temperatures: torch.Tensor,
    *,
    threshold_single: float,
    threshold_acc: float,
    uniform_samples: Optional[torch.Tensor] = None,
    uniform_samples_for_final_sampling: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Return packed [bs, 2] int64 tensor: (num_correct_drafts, bonus_token)."""
    bs, width = candidates.shape
    device = logits.device
    stream = torch.cuda.current_stream(device).cuda_stream
    chunk_max, chunk_sum, rand_buf = get_buffer(
        f"sm70_dflash_chain_sample:{device}:{stream}",
        lambda: (
            torch.empty((_MAX_BS * _MAX_WIDTH, _CHUNKS), device=device, dtype=torch.float32),
            torch.empty((_MAX_BS * _MAX_WIDTH, _CHUNKS), device=device, dtype=torch.float32),
            torch.empty((_MAX_BS * (_MAX_WIDTH + 1),), device=device, dtype=torch.float32),
        ),
    )
    if uniform_samples is None and uniform_samples_for_final_sampling is None:
        # One RNG launch for both accept coins and final bonus coin (both contiguous).
        r = rand_buf[: bs * (width + 1)]
        r.uniform_(0.0, 1.0)
        coins = r[: bs * width].view(bs, width)
        coin_final = r[bs * width :]
    else:
        coins = (
            torch.rand((bs, width), device=device, dtype=torch.float32)
            if uniform_samples is None
            else uniform_samples.to(device=device, dtype=torch.float32).contiguous()
        )
        coin_final = (
            torch.rand((bs,), device=device, dtype=torch.float32)
            if uniform_samples_for_final_sampling is None
            else uniform_samples_for_final_sampling.to(
                device=device, dtype=torch.float32
            ).contiguous()
        )
    temps = temperatures.reshape(bs).contiguous()
    out_packed = torch.empty((bs, 2), device=device, dtype=torch.int64)
    _module().sample(
        logits,
        candidates,
        temps,
        coins,
        coin_final,
        chunk_max[: bs * width],
        chunk_sum[: bs * width],
        out_packed,
        float(threshold_single),
        max(float(threshold_acc), 1e-9),
    )
    return out_packed


def sm70_dflash_commit_pack(
    candidates: torch.Tensor,
    packed_accept: torch.Tensor,
    prefix_lens: torch.Tensor,
    *,
    write_wire_pack: bool = False,
):
    """Fused commit_accept + new_seq_lens + source_rows (+ optional bs=1 SHM wire pack)."""
    bs, width = candidates.shape
    device = candidates.device
    out_tokens = torch.empty((bs, width), device=device, dtype=torch.int64)
    commit_lens = torch.empty((bs,), device=device, dtype=torch.int32)
    new_seq_lens = torch.empty((bs,), device=device, dtype=prefix_lens.dtype)
    source_rows = torch.empty((bs,), device=device, dtype=torch.int64)
    wire_pack = (
        torch.empty((width + 3,), device=device, dtype=torch.int64)
        if (write_wire_pack and bs == 1)
        else torch.empty((1,), device=device, dtype=torch.int64)
    )
    _module().commit_pack(
        candidates.contiguous(),
        packed_accept.contiguous(),
        prefix_lens.contiguous(),
        out_tokens,
        commit_lens,
        new_seq_lens,
        source_rows,
        wire_pack,
        1 if (write_wire_pack and bs == 1) else 0,
    )
    return (
        out_tokens,
        commit_lens,
        new_seq_lens,
        source_rows,
        wire_pack if (write_wire_pack and bs == 1) else None,
    )
