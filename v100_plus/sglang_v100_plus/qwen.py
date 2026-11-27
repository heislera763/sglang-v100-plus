"""Qwen3.8/Qwen4Exp SM70 hyperconnection, GDN and embedding hooks."""

import os

import msgspec
import torch

from .dispatch import in_prefill, reject_fallback


def initialize(original, self, config, *args, **kwargs):
    config = msgspec.structs.replace(config, params_dtype=torch.float16)
    return original(self, config, *args, **kwargs)


def sm70_hc_down_gemv_silu_supported(
    x: torch.Tensor, w_down: torch.Tensor, w_up: torch.Tensor
) -> bool:
    return (
        x.is_cuda
        and torch.cuda.get_device_capability(x.device) == (7, 0)
        and x.dtype == torch.float16
        and w_down.dtype == torch.float16
        and w_up.dtype == torch.float16
        and w_down.device == x.device
        and w_up.device == x.device
        and x.ndim == 2
        and x.shape[1] == 10240
        and (
            x.shape[0] == 1
            or (
                x.shape[0] in (2, 3, 4)
                and os.environ.get("SGLANG_SM70_HC_NATIVE", "1") == "1"
                and os.environ.get("SGLANG_SM70_MTP_HC", "1") == "1"
                and x.data_ptr() % 16 == 0
                and w_down.data_ptr() % 16 == 0
                and w_up.data_ptr() % 16 == 0
            )
        )
        and w_down.shape == (320, 10240)
        and w_up.shape == (10240, 320)
        and x.is_contiguous()
        and w_down.is_contiguous()
        and w_up.is_contiguous()
    )


def mix(original, self, hyper_input, *, normalized_input=None):
    if normalized_input is not None:
        reject_fallback("qwen.hc_mix", "prepared HC norms require SM70 qualification")
        return original(self, hyper_input, normalized_input=normalized_input)

    if (
        hyper_input.ndim == 2
        and hyper_input.shape[0] > 4
        and hyper_input.shape[1] == 10240
        and hyper_input.dtype == torch.float16
        and hyper_input.is_cuda
        and torch.cuda.get_device_capability(hyper_input.device) == (7, 0)
        and in_prefill()
    ):
        from .prefill import gather_input, local_input

        hyper_input = local_input(hyper_input)
        # Prefill deliberately uses FP16 cuBLAS, not the small persistent
        # decode kernel. Keep the upstream prefill equations and rounding.
        if self.config.hc_per_branch_norm:
            normed = self.hc_norm(hyper_input)
        else:
            normed = self.hc_norm(
                hyper_input.unflatten(-1, (self.hc_count, self.hidden_size))
            ).flatten(-2)
        result = self._mix_compute(
            normed,
            self.input_mix_weight_down.weight,
            self.input_mix_weight_up.weight,
            self.hc_count,
            self.hidden_size,
        ).to(self.params_dtype)
        return gather_input(result), (hyper_input, normed, None)
    if (
        hyper_input.ndim != 2
        or hyper_input.shape[0] not in (1, 2, 3, 4)
        or hyper_input.shape[1] != 10240
        or hyper_input.dtype != torch.float16
    ):
        reject_fallback(
            "qwen.hc_mix",
            "native HC requires FP16 [rows, 10240] with rows in (1, 2, 3, 4)",
            hyper_input=hyper_input,
        )
        return original(self, hyper_input)
    if self.config.hc_per_branch_norm:
        normed = self.hc_norm(hyper_input)
    else:
        normed = self.hc_norm(
            hyper_input.unflatten(-1, (self.hc_count, self.hidden_size))
        ).flatten(-2)
    if not sm70_hc_down_gemv_silu_supported(
        normed, self.input_mix_weight_down.weight, self.input_mix_weight_up.weight
    ):
        reject_fallback(
            "qwen.hc_mix",
            "native HC requires contiguous, aligned SM70 FP16 input/weights "
            "with down/up shapes (320, 10240)/(10240, 320); batched HC "
            "requires SGLANG_SM70_HC_NATIVE=1 and SGLANG_SM70_MTP_HC=1",
            input=normed,
            down_weight=self.input_mix_weight_down.weight,
            up_weight=self.input_mix_weight_up.weight,
        )
        return original(self, hyper_input)
    from .kernels.sm70_hc_mix import gate_supported, hc_down, hc_down_with_gate, hc_up

    gate = None
    if getattr(self, "_split_combine_ok", False) and gate_supported(
        normed, self.block_inject_weight.weight
    ):
        down, gate = hc_down_with_gate(
            normed, self.input_mix_weight_down.weight, self.block_inject_weight.weight
        )
    else:
        down = hc_down(normed, self.input_mix_weight_down.weight)
    result = hc_up(down, normed, self.input_mix_weight_up.weight).to(self.params_dtype)
    return result, (hyper_input, normed, gate)


def combine(original, self, block_output, residuals):
    if in_prefill():
        from .prefill import local_input

        block_output = local_input(block_output)
    if len(residuals) == 3 and residuals[2] is not None:
        from .kernels.sm70_hc_mix import hc_apply_gate

        return hc_apply_gate(block_output, residuals[0], residuals[2])
    if (
        len(residuals) in (2, 3)
        and block_output.is_cuda
        and block_output.dtype == torch.float16
        and block_output.ndim == 2
        and block_output.shape[1] == 2560
        and torch.cuda.get_device_capability(block_output.device) == (7, 0)
        and all(
            x.shape == (block_output.shape[0], 10240)
            and x.dtype == block_output.dtype
            and x.device == block_output.device
            and x.is_contiguous()
            for x in residuals[:2]
        )
        and self.block_inject_weight.weight.shape == (4, 10240)
        and self.block_inject_weight.weight.dtype == block_output.dtype
        and self.block_inject_weight.weight.device == block_output.device
        and self.block_inject_weight.weight.is_contiguous()
    ):
        from sglang.kernels.ops.elementwise.hc_combine import (
            hc_combine,
            hc_combine_split,
        )

        # Both are native FP16 CUDA kernels supported on SM70. Preserve the
        # original split/unsplit policy without delegating backend selection.
        op = (
            hc_combine_split
            if self._split_combine_ok and block_output.shape[0] <= 32
            else hc_combine
        )
        return op(
            block_output,
            residuals[0],
            residuals[1],
            self.block_inject_weight.weight,
            4,
            2560,
        )
    reject_fallback(
        "qwen.hc_combine",
        "native combine requires the HC gate state or contiguous SM70 FP16 "
        "[rows, 2560] output, [rows, 10240] residuals and [4, 10240] injection weights",
        output=block_output,
    )
    return original(
        self, block_output, residuals if len(residuals) == 3 else (*residuals, None)
    )


def embedding_output(original, self, *args, **kwargs):
    return original(self, *args, **kwargs).to(torch.float16)


def dispatcher_init(
    original, self, decode_backend, prefill_backend, verify_backend=None
):
    from sglang.srt.layers.attention.linear.utils import LinearAttnKernelBackend
    from sglang.srt.runtime_context import get_exec

    mamba = get_exec().mamba
    use_tilelang = (
        prefill_backend.is_custom()
        and (mamba.linear_attn_prefill_backend or mamba.linear_attn_backend)
        == "tilelang_v100"
    )
    original(
        self,
        decode_backend,
        LinearAttnKernelBackend.TRITON if use_tilelang else prefill_backend,
        verify_backend,
    )
    if use_tilelang:
        from .kernels.gdn import TileLangGDNKernel

        self.extend_kernel = TileLangGDNKernel()
