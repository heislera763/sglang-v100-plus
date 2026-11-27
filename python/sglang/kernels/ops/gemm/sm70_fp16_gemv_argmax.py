"""Fused SM70 FP16 GEMV (FP32 accumulation) + local argmax for DFly2 greedy drafting."""

import torch

from sglang.kernels.jit.utils import cache_once, load_jit
from sglang.srt.runtime_context import get_buffer

_MAX_BLOCKS = 320


@cache_once
def _module():
    return load_jit(
        "sm70_fp16_gemv_argmax",
        cuda_files=["gemm/sm70_fp16_gemv_argmax.cuh"],
        cuda_wrappers=[("run", "sm70_fp16_gemv_argmax_run")],
    )


def sm70_fp16_gemv_argmax_supported(x: torch.Tensor, w: torch.Tensor) -> bool:
    return (
        x.is_cuda
        and w.is_cuda
        and x.device == w.device
        and x.dtype == torch.float16
        and w.dtype == torch.float16
        and x.ndim == 2
        and w.ndim == 2
        and x.shape[0] == 1
        and x.shape[1] == w.shape[1]
        and w.shape[0] > 0
        and x.shape[1] > 0
        and x.shape[1] % 8 == 0
        and x.shape[1] <= 16384
        and x.is_contiguous()
        and w.is_contiguous()
        and x.data_ptr() % 16 == 0
        and w.data_ptr() % 16 == 0
        and torch.cuda.get_device_capability(x.device) == (7, 0)
    )


def sm70_fp16_gemv_argmax(
    x: torch.Tensor, w: torch.Tensor, vocab_start: int
) -> torch.Tensor:
    """Return packed [1, 2] int32 tensor: (float32_as_int32(max_logit), argmax + vocab_start)."""
    stream = torch.cuda.current_stream(x.device).cuda_stream
    block_vals, block_idxs = get_buffer(
        f"sm70_fp16_gemv_argmax:{x.device}:{stream}",
        lambda: (
            torch.empty((_MAX_BLOCKS,), device=x.device, dtype=torch.float32),
            torch.empty((_MAX_BLOCKS,), device=x.device, dtype=torch.int32),
        ),
    )
    out_packed = torch.empty((1, 2), device=x.device, dtype=torch.int32)
    _module().run(x, w, block_vals, block_idxs, out_packed, int(vocab_start))
    return out_packed
