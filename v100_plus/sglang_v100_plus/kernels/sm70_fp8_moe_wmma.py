"""Grouped small-M (1..8 rows) Volta HMMA (m8n32k16) block-128 FP8 routed MoE.

Groups all active local routes by expert ID (<=8 tokens per group) in shared memory,
reads each active expert's packed SM70 Marlin w13 and w2 weights once across all tokens
routed to it, applies SwiGLU (+ optional clamp), and combines weighted outputs in FP32.
"""

import torch

from sglang.kernels.jit.utils import cache_once, load_jit


@cache_once
def _moe_wmma_module():
    return load_jit(
        "sm70_fp8_moe_wmma",
        cuda_files=["gemm/sm70_fp8_moe_wmma.cuh"],
        cuda_wrappers=[("run", "sm70_fp8_moe_wmma_run")],
    )


def fp8_moe_wmma(
    x: torch.Tensor,
    w13: torch.Tensor,
    w2: torch.Tensor,
    s13: torch.Tensor,
    s2: torch.Tensor,
    ids: torch.Tensor,
    weights: torch.Tensor,
    *,
    clamp: float | None = None,
    routed_scale: float = 1.0,
    splits_13: int | None = None,
    reuse_buffers: bool = True,
) -> torch.Tensor:
    """Grouped small-M FP8 routed MoE over SM70 Marlin packed weights and scales."""
    from sglang.srt.runtime_context import get_buffer

    rows, hidden = x.shape
    topk = ids.shape[1]
    inner = w2.shape[1] * 16
    num_experts = w13.shape[0]
    num_routes = rows * topk
    use_bitonic = rows <= 8 and num_routes <= 256
    if (
        x.ndim != 2
        or rows < 1
        or hidden % 128
        or inner % 128
        or ids.ndim != 2
        or ids.shape != (rows, topk)
        or num_routes < 1
        or (not use_bitonic and num_experts > 512)
        or ids.dtype != torch.int32
        or weights.shape != ids.shape
        or weights.dtype != torch.float32
        or x.dtype != torch.float16
        or w13.dtype != torch.int32
        or w2.dtype != torch.int32
        or s13.dtype != torch.float16
        or s2.dtype != torch.float16
        or tuple(w13.shape[1:]) != (hidden // 16, 8 * inner)
        or tuple(w2.shape[1:]) != (inner // 16, 4 * hidden)
        or w2.shape[0] != num_experts
        or s13.shape != (num_experts, hidden // 128, 2 * inner)
        or s2.shape != (num_experts, inner // 128, hidden)
    ):
        raise ValueError("Unsupported SM70 grouped FP8 MoE WMMA layout")
    if x.device.type != "cuda" or torch.cuda.get_device_capability(x.device) != (7, 0):
        raise ValueError("SM70 grouped FP8 MoE WMMA requires SM70 CUDA")
    tensors = (x, w13, w2, s13, s2, ids, weights)
    if any(t.device != x.device or not t.is_contiguous() for t in tensors):
        raise ValueError("SM70 grouped FP8 MoE WMMA requires contiguous colocated tensors")

    max_groups = (
        num_routes
        if use_bitonic or num_routes <= num_experts
        else num_experts + (num_routes - num_experts) // 8
    )

    if splits_13 is None:
        # Pick an exact divisor of total_kb (<= 4) to target >= 3 waves (240 CTAs)
        # across 80 Volta SMs based on expected active local experts.
        total_kb = hidden // 128
        n13 = 2 * inner
        n13_tiles = n13 // (256 if n13 % 256 == 0 else 128)
        if use_bitonic:
            if num_experts <= 64:
                est_groups = max(1, min(num_routes // 4, 8))
            elif num_experts <= 128:
                est_groups = max(1, min(num_routes // 3, 24))
            else:
                est_groups = max(1, min(num_routes // 2, 48))
        else:
            est_groups = max(1, min(num_routes // 2, max_groups))
        est_ctas = est_groups * n13_tiles
        target = min(4, max(1, (240 + est_ctas - 1) // est_ctas))
        splits_13 = 1
        for d in range(target, 5):
            if total_kb % d == 0:
                splits_13 = d
                break
        else:
            for d in range(target - 1, 0, -1):
                if total_kb % d == 0:
                    splits_13 = d
                    break

    def allocate():
        meta_i32 = torch.empty((1 + 18 * max_groups,), device=x.device, dtype=torch.int32)
        meta_f32 = torch.empty((8 * max_groups,), device=x.device, dtype=torch.float32)
        gate_up = torch.empty((num_routes, 2 * inner), device=x.device, dtype=torch.float16)
        partials = torch.empty(
            (splits_13, num_routes, 2 * inner) if splits_13 > 1 else (1,),
            device=x.device,
            dtype=torch.float32,
        )
        act = torch.empty((num_routes, inner), device=x.device, dtype=torch.float16)
        out_fp32 = torch.empty((rows, hidden), device=x.device, dtype=torch.float32)
        return meta_i32, meta_f32, gate_up, partials, act, out_fp32

    if reuse_buffers:
        stream = torch.cuda.current_stream(x.device).cuda_stream
        meta_i32, meta_f32, gate_up, partials, act, out_fp32 = get_buffer(
            f"v100_fp8_moe_wmma:{x.device}:{stream}:{rows}:{topk}:{hidden}:{inner}:{splits_13}",
            allocate,
        )
    else:
        meta_i32, meta_f32, gate_up, partials, act, out_fp32 = allocate()

    output = torch.empty_like(x)
    clamp_val = 0.0 if clamp is None else float(clamp)
    _moe_wmma_module().run(
        x,
        w13,
        w2,
        s13,
        s2,
        ids,
        weights,
        output,
        meta_i32,
        meta_f32,
        gate_up,
        partials,
        act,
        out_fp32,
        clamp_val,
        float(routed_scale),
        int(splits_13),
    )
    return output
