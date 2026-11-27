"""Opt-in SM70 (V100) plugin bootstrap and shared operator hooks."""

import torch
from sgl_kernel.sampling import (
    _top_k_renorm_probs_internal,
    _top_p_renorm_probs_internal,
)
from sgl_kernel.utils import _to_tensor_scalar_tuple

from .dispatch import eager_extend, reject_fallback


def install():
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (7, 0):
        raise RuntimeError("SGLANG_V100_PLUS=1 requires an SM70 CUDA device")

    import sgl_kernel.elementwise as norm_ops

    import sglang.srt.layers.layernorm as norms
    from sglang.srt.arg_groups.choices import add_linear_attn_kernel_backend_choices
    from sglang.srt.mem_cache.qsa_kv_pool import QSATokenToKVPool
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType

    from .attention import (
        kda_dispatcher_init,
        prepare_cache_checkpoint,
        register_profile,
        resolve_profile,
        supports_cache_snapshots,
    )
    from .checkpoint import load_glm_csf_weights
    from .commit_graph import commit_relayed_states
    from .cuda_memory import install as install_module_memory_guard
    from .fp8 import (
        apply_fp8_dense,
        apply_fp8_moe,
        create_fp8_moe_runner,
        fp8_marlin_scalar_type,
        fp8_minimum_capability,
        fp8_quant_method,
        fp8_route_block_size,
        mixed_quant_method,
        prepare_fp8_dense,
        prepare_fp8_moe,
    )
    from .fp16_moe import invoke_fp16_moe
    from .glm_dsa import (
        SM70IndexerKPool,
        SM70SparseAttnBackend,
        sm70_dsa_cache_default,
    )
    from .glm_mhc import mhc_post, mhc_pre, mhc_pre_dispatch
    from .hc_state import SM70GatedResidualState
    from .mqa import qsa_mqa_prefill
    from .paired_prefill import all_reduce as paired_all_reduce
    from .paired_prefill import model_forward as paired_model_forward
    from .pipeline import (
        broadcast_reqs,
        initialize_local_output,
        pull_raw_reqs,
        receive_output,
        recv_proxy,
        send_output,
        send_output_dict,
        send_proxy,
        send_reqs,
        set_local_relay,
    )
    from .ple import (
        Qwen4ExpPinnedHostEmbedding,
        _gather_ple_embedding_from_pinned_kernel,
    )
    from .prefill import model_forward, prepare_attention
    from .quad_collectives import all_gather as quad_all_gather
    from .qsa import QwenSparseAttnBackend, mqa_decode, project_qk, scoring_dtype
    from .quantization import (
        dense_marlin_gemm,
        marlin_gemm,
        minimum_capability,
        moe_runner,
        prepare_nvfp4_dense,
        prepare_nvfp4_moe,
    )
    from .qwen import (
        combine as qwen_hc_combine,
    )
    from .qwen import (
        dispatcher_init as qwen_gdn_dispatcher_init,
    )
    from .qwen import (
        embedding_output as qwen_embedding_output,
    )
    from .qwen import (
        initialize as qwen_hc_initialize,
    )
    from .qwen import (
        mix as qwen_hc_mix,
    )
    from .sample_graph import eagle_sample_graph

    install_module_memory_guard()
    norm_ops._has_flashinfer = False
    norms._flashinfer_layernorm_available = False
    norms._flashinfer_rmsnorm_quant_available = False
    QSATokenToKVPool.index_state_dtype = torch.float16
    add_linear_attn_kernel_backend_choices(["tilelang_v100"])
    register_profile()

    hooks = [
        # Attention profiles & hybrid cache checkpoints
        (
            "sglang.srt.managers.schedule_batch.ScheduleBatch._mamba_radix_cache_v2_req_prepare_for_extend",
            prepare_cache_checkpoint,
            HookType.AROUND,
        ),
        (
            "sglang.srt.arg_groups.overrides.supports_mamba_cache_extra_buffer",
            supports_cache_snapshots,
            HookType.AROUND,
        ),
        (
            "sglang.srt.arg_groups.overrides._dsa_split_backend_resolution",
            resolve_profile,
            HookType.AROUND,
        ),
        (
            "sglang.srt.layers.attention.linear.kda_backend.KDAKernelDispatcher.__init__",
            kda_dispatcher_init,
            HookType.AROUND,
        ),
        # FP16 / FP8 / NVFP4 GEMM & MoE
        (
            "sglang.kernels.ops.moe.fused_moe_triton_kernels.invoke_fused_moe_kernel",
            invoke_fp16_moe,
            HookType.AROUND,
        ),
        (
            "sglang.srt.layers.moe.fused_moe_triton.fused_marlin_moe.select_marlin_moe_block_size",
            fp8_route_block_size,
            HookType.AROUND,
        ),
        (
            "sglang.srt.layers.moe.fused_moe_triton.fused_marlin_moe.get_scalar_type",
            fp8_marlin_scalar_type,
            HookType.AROUND,
        ),
        (
            "sglang.srt.layers.quantization.modelopt_quant.ModelOptMixedPrecisionConfig.get_quant_method",
            mixed_quant_method,
            HookType.AROUND,
        ),
        (
            "sglang.srt.layers.quantization.modelopt_quant.ModelOptFp4Config.get_min_capability",
            minimum_capability,
            HookType.AROUND,
        ),
        (
            "sglang.srt.layers.quantization.modelopt_quant.prepare_moe_nvfp4_layer_for_marlin",
            prepare_nvfp4_moe,
            HookType.AROUND,
        ),
        (
            "sglang.srt.layers.quantization.marlin_utils_fp4.prepare_nvfp4_layer_for_marlin",
            prepare_nvfp4_dense,
            HookType.AROUND,
        ),
        (
            "sglang.kernels.ops.gemm.gptq_marlin.gptq_marlin_gemm",
            dense_marlin_gemm,
            HookType.AROUND,
        ),
        (
            "sglang.kernels.ops.moe.moe_wna16_marlin.moe_wna16_marlin_gemm",
            marlin_gemm,
            HookType.AROUND,
        ),
        (
            "sglang.srt.layers.moe.moe_runner.base.FusedOpPool.get_fused_func",
            moe_runner,
            HookType.AROUND,
        ),
        (
            "sglang.srt.layers.quantization.fp8.Fp8Config.get_min_capability",
            fp8_minimum_capability,
            HookType.AROUND,
        ),
        (
            "sglang.srt.layers.quantization.fp8.Fp8Config.get_quant_method",
            fp8_quant_method,
            HookType.AROUND,
        ),
        (
            "sglang.srt.layers.quantization.fp8.Fp8LinearMethod.process_weights_after_loading",
            prepare_fp8_dense,
            HookType.AROUND,
        ),
        (
            "sglang.srt.layers.quantization.fp8.Fp8LinearMethod.apply",
            apply_fp8_dense,
            HookType.AROUND,
        ),
        (
            "sglang.srt.layers.quantization.fp8.Fp8MoEMethod.create_moe_runner",
            create_fp8_moe_runner,
            HookType.AROUND,
        ),
        (
            "sglang.srt.layers.quantization.fp8.Fp8MoEMethod.process_weights_after_loading",
            prepare_fp8_moe,
            HookType.AROUND,
        ),
        (
            "sglang.srt.layers.quantization.fp8.Fp8MoEMethod.apply",
            apply_fp8_moe,
            HookType.AROUND,
        ),
        (
            "sglang.srt.layers.quantization.unquant.UnquantizedLinearMethod.apply",
            apply_unquant,
            HookType.AROUND,
        ),
        # Pipeline & speculative sampling/commit graphs
        (
            "sglang.srt.managers.scheduler_pp_mixin.SchedulerPPMixin.init_pp_loop_state",
            initialize_local_output,
            HookType.AROUND,
        ),
        (
            "sglang.srt.managers.scheduler_pp_mixin.SchedulerPPMixin._pp_send_output_to_next_stage",
            send_output,
            HookType.AROUND,
        ),
        (
            "sglang.srt.managers.scheduler_pp_mixin.SchedulerPPMixin._pp_recv_dict_from_prev_stage",
            receive_output,
            HookType.AROUND,
        ),
        (
            "sglang.srt.managers.scheduler_pp_mixin.SchedulerPPMixin._pp_send_dict_to_next_stage",
            send_output_dict,
            HookType.AROUND,
        ),
        (
            "sglang.srt.managers.scheduler_pp_mixin.SchedulerPPMixin._pp_spec_set_relay",
            set_local_relay,
            HookType.AROUND,
        ),
        (
            "sglang.srt.managers.scheduler_pp_mixin.SchedulerPPMixin._pp_send_reqs_to_next_stage",
            send_reqs,
            HookType.AROUND,
        ),
        (
            "sglang.srt.managers.scheduler_components.request_receiver.SchedulerRequestReceiver._pull_raw_reqs",
            pull_raw_reqs,
            HookType.AROUND,
        ),
        (
            "sglang.srt.managers.scheduler_components.request_receiver.SchedulerRequestReceiver._broadcast_reqs_across_ranks",
            broadcast_reqs,
            HookType.AROUND,
        ),
        (
            "sglang.srt.managers.scheduler_pp_mixin.SchedulerPPMixin._pp_send_proxy_to_next_stage",
            send_proxy,
            HookType.AROUND,
        ),
        (
            "sglang.srt.managers.scheduler_pp_mixin.SchedulerPPMixin._pp_recv_proxy_tensors",
            recv_proxy,
            HookType.AROUND,
        ),
        (
            "sglang.srt.speculative.spec_utils.commit_mamba_states_after_verify",
            commit_relayed_states,
            HookType.AROUND,
        ),
        (
            "sglang.srt.speculative.eagle_utils.eagle_sample",
            eagle_sample_graph,
            HookType.AROUND,
        ),
        (
            "sglang.srt.speculative.eagle_worker_common.eagle_sample",
            eagle_sample_graph,
            HookType.AROUND,
        ),
        (
            "flashinfer.sampling.top_k_renorm_probs",
            top_k_renorm_probs,
            HookType.REPLACE,
        ),
        (
            "flashinfer.sampling.top_p_renorm_probs",
            top_p_renorm_probs,
            HookType.REPLACE,
        ),
        # Prefill scope, paired prefill & collectives
        (
            "sglang.srt.model_executor.runner.eager_runner.EagerRunner._execute_extend",
            eager_extend,
            HookType.AROUND,
        ),
        (
            "sglang.srt.distributed.parallel_state.GroupCoordinator.all_reduce",
            paired_all_reduce,
            HookType.AROUND,
        ),
        (
            "sglang.srt.distributed.parallel_state.GroupCoordinator._all_gather_into_tensor",
            quad_all_gather,
            HookType.AROUND,
        ),
        (
            "sglang.srt.model_executor.model_runner.ModelRunner.init_attention_backends",
            init_quad_collectives,
            HookType.AROUND,
        ),
        # GLM-5.3-Flash (CSF32, mHC, DSA pool4, paired prefill)
        (
            "sglang.srt.models.glm5_next.Glm5NextForConditionalGeneration.load_weights",
            load_glm_csf_weights,
            HookType.AROUND,
        ),
        (
            "sglang.srt.models.glm5_next.Glm5NextModel.forward",
            paired_model_forward,
            HookType.AROUND,
        ),
        ("sglang.kernels.ops.layernorm.mhc._mhc_pre_torch", mhc_pre, HookType.AROUND),
        (
            "sglang.kernels.ops.layernorm.mhc._mhc_pre_dispatch",
            mhc_pre_dispatch,
            HookType.AROUND,
        ),
        ("sglang.kernels.ops.layernorm.mhc._mhc_post_torch", mhc_post, HookType.AROUND),
        (
            "sglang.srt.arg_groups.overrides._dsa_kv_cache_dtype_default",
            sm70_dsa_cache_default,
            HookType.AROUND,
        ),
        (
            "sglang.srt.layers.attention.dsa.dsa_indexer_kpool.IndexerKPool",
            SM70IndexerKPool,
            HookType.REPLACE,
        ),
        (
            "sglang.srt.layers.attention.dsa_backend.DeepseekSparseAttnBackend",
            SM70SparseAttnBackend,
            HookType.REPLACE,
        ),
        # Qwen3.8-Flash / Qwen4Exp (GDN, QSA, HC, PLE)
        (
            "sglang.srt.layers.attention.linear.gdn_backend.GDNKernelDispatcher.__init__",
            qwen_gdn_dispatcher_init,
            HookType.AROUND,
        ),
        (
            "sglang.srt.layers.attention.qwen_sparse_attn_backend.QwenSparseAttnBackend",
            QwenSparseAttnBackend,
            HookType.REPLACE,
        ),
        (
            "sglang.srt.layers.attention.qsa.qsa_indexer.QSAIndexer.project_qk",
            project_qk,
            HookType.AROUND,
        ),
        (
            "sglang.srt.layers.attention.qsa.mqa._scoring_dtype",
            scoring_dtype,
            HookType.AROUND,
        ),
        (
            "sglang.srt.layers.attention.qsa.mqa.qsa_mqa_decode",
            mqa_decode,
            HookType.AROUND,
        ),
        (
            "sglang.srt.layers.attention.qsa.mqa.qsa_mqa_prefill",
            qsa_mqa_prefill,
            HookType.REPLACE,
        ),
        (
            "sglang.srt.models.qwen4_exp.GatedResidualState",
            SM70GatedResidualState,
            HookType.REPLACE,
        ),
        (
            "sglang.srt.models.qwen4_exp._gather_ple_embedding_from_pinned_kernel",
            _gather_ple_embedding_from_pinned_kernel,
            HookType.REPLACE,
        ),
        (
            "sglang.srt.models.qwen4_exp.Qwen4ExpPinnedHostEmbedding",
            Qwen4ExpPinnedHostEmbedding,
            HookType.REPLACE,
        ),
        (
            "sglang.srt.layers.hyperconnection.GatedResidual.__init__",
            qwen_hc_initialize,
            HookType.AROUND,
        ),
        (
            "sglang.srt.layers.hyperconnection.GatedResidual.mix",
            qwen_hc_mix,
            HookType.AROUND,
        ),
        (
            "sglang.srt.layers.hyperconnection.GatedResidual.combine",
            qwen_hc_combine,
            HookType.AROUND,
        ),
        (
            "sglang.srt.models.qwen4_exp.Qwen4ExpNGramEmbedding._finish_embedding_lookup",
            qwen_embedding_output,
            HookType.AROUND,
        ),
        (
            "sglang.srt.models.qwen4_exp.Qwen4ExpModel.forward",
            model_forward,
            HookType.AROUND,
        ),
        (
            "sglang.srt.models.qwen4_exp.Qwen4ExpLayerExtensionMixin._prepare_attn_stage",
            prepare_attention,
            HookType.AROUND,
        ),
    ]
    for target, replacement, kind in hooks:
        HookRegistry.register(target, replacement, kind)
    global REQUIRED_HOOKS
    REQUIRED_HOOKS = frozenset(target for target, _, _ in hooks)


def init_quad_collectives(original, runner, *args, **kwargs):
    from .quad_collectives import initialize

    result = original(runner, *args, **kwargs)
    initialize(runner)
    return result


def apply_unquant(original, self, layer, x, bias=None):
    from .kernels.gemm import blas_supported, linear_dense, supported

    if supported(x, layer.weight, bias):
        return linear_dense(x, layer.weight)
    if blas_supported(x, layer.weight, bias):
        return torch.nn.functional.linear(x, layer.weight, bias)
    reject_fallback(
        "gemm.unquantized_linear",
        "no declared SM70 linear backend; native dense/small GEMM requires SGLANG_SM70_DENSE_GEMV=1, "
        "aligned contiguous SM70 FP16 input/weights, no bias and a tuned "
        "shape (rows 1, 2, 3 or 4); batched shapes require SGLANG_SM70_MTP_SMALL_GEMM=1",
        input=x,
        weight=layer.weight,
        bias=bias,
    )
    return original(self, layer, x, bias)


def top_k_renorm_probs(probs, top_k):
    if (
        probs.ndim == 2
        and 1 <= probs.shape[0] <= 4
        and 131072 <= probs.shape[1] <= 262144
        and probs.dtype == torch.float32
        and probs.is_cuda
    ):
        from sglang.kernels.ops.sampling.renorm_triton import (
            top_k_renorm_probs_triton,
        )

        # Small batches of wide probability rows leave most Volta SMs idle in
        # the one-block-per-row implementation. This selection depends on the
        # probability tensor, not weight quantization or distributed placement.
        # Sorting plus parallel mask/reduction retains the same cutoff ties.
        return top_k_renorm_probs_triton(probs, top_k)
    return _top_k_renorm_probs_internal(probs, *_to_tensor_scalar_tuple(top_k))


def top_p_renorm_probs(probs, top_p, is_deterministic=False):
    if is_deterministic:
        from sglang.kernels.ops.sampling.renorm_triton import top_p_renorm_probs_triton

        # Fixed sort/prefix/reduction ordering provides reproducibility on SM70;
        # FlashInfer's newer integer-histogram implementation is not our backend.
        return top_p_renorm_probs_triton(probs, top_p)
    return _top_p_renorm_probs_internal(probs, *_to_tensor_scalar_tuple(top_p))
