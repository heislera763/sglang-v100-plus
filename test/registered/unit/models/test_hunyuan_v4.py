import sys
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from sglang.srt.models import hunyuan_v4
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=11, suite="base-a-test-cpu")


def test_attention_gate_uses_attention_tp(monkeypatch):
    attn_tp_size = 2
    parallel = SimpleNamespace(
        attn_tp_rank=min(1, attn_tp_size - 1), attn_tp_size=attn_tp_size
    )
    captured = {}

    def fake_attention_init(module, **kwargs):
        nn.Module.__init__(module)
        module.hidden_size = kwargs["hidden_size"]
        module.num_local_heads = kwargs["num_heads"] // parallel.attn_tp_size

    class FakeColumnParallelLinear(nn.Module):
        def __init__(self, input_size, output_size, **kwargs):
            super().__init__()
            captured.update(kwargs)
            self.output_size_per_partition = output_size // parallel.attn_tp_size

    monkeypatch.setattr(
        hunyuan_v4.DeepseekV2AttentionMLA, "__init__", fake_attention_init
    )
    monkeypatch.setattr(hunyuan_v4, "ColumnParallelLinear", FakeColumnParallelLinear)
    monkeypatch.setattr(hunyuan_v4, "get_parallel", lambda: parallel)
    monkeypatch.setattr(
        hunyuan_v4.HYV4Attention,
        "_hpc_gated_mla_supported",
        staticmethod(lambda *args: False),
    )

    config = SimpleNamespace(
        rope_parameters={"rope_theta": 10_000, "rope_type": "default"},
        hidden_size=6144,
        num_attention_heads=64,
        qk_nope_head_dim=8,
        qk_rope_head_dim=4,
        v_head_dim=256,
        q_lora_rank=32,
        kv_lora_rank=16,
        max_position_embeddings=1024,
        gating_type="elementwise",
    )

    attention = hunyuan_v4.HYV4Attention(config, layer_id=0)

    assert captured["parallel_group"] == "attn_tp"
    assert attention.local_gate_width == (64 // attn_tp_size) * 256
    assert attention.linear_gate.output_size_per_partition == attention.local_gate_width


class TupleLinear(nn.Module):
    def __init__(self, input_size, output_size, dtype):
        super().__init__()
        self.weight = nn.Parameter(
            torch.randn(output_size, input_size, dtype=dtype), requires_grad=False
        )

    def forward(self, inputs):
        return nn.functional.linear(inputs, self.weight), None


def test_attention_gate_non_bf16_model_fallback_parity():
    torch.manual_seed(0)
    attention = hunyuan_v4.HYV4Attention.__new__(hunyuan_v4.HYV4Attention)
    nn.Module.__init__(attention)
    attention.linear_gate = TupleLinear(8, 256, torch.float32)
    attention.local_gate_width = 256
    attention._gate_backend = "eager"
    attention._gate_fallback_backend = "eager"
    hidden_states = torch.randn(3, 8)
    attn_out = torch.randn(3, 256)

    gate = attention.prepare_attention_output_gate(hidden_states)
    actual = attention.apply_attention_output_gate(attn_out, gate)
    expected = attn_out * torch.sigmoid(
        nn.functional.linear(hidden_states, attention.linear_gate.weight)
    )

    torch.testing.assert_close(actual, expected)


def test_hpc_attention_gate_is_bf16_only(monkeypatch):
    fake_hpc = SimpleNamespace(
        gemm=SimpleNamespace(gated_mla_gemm=object()), __version__="test"
    )
    monkeypatch.setitem(sys.modules, "hpc", fake_hpc)
    monkeypatch.setattr(hunyuan_v4, "get_device_capability", lambda: (10, 0))
    supported = hunyuan_v4.HYV4Attention._hpc_gated_mla_supported
    supported.cache_clear()
    try:
        assert supported("elementwise", torch.bfloat16, (256, 6144), 256, 6144)
        assert not supported("elementwise", torch.float32, (256, 6144), 256, 6144)
    finally:
        supported.cache_clear()


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))


def test_flash_pipeline_carries_all_ihc_streams(monkeypatch):
    from sglang.srt.models import hunyuan_v4_flash as flash

    # The pipeline break lies immediately before the third Engram in the
    # checkpoint. Its layer consumes a fully applied, four-stream residual.
    def post(output, residual, gates):
        return residual + gates * output[:, None, :]

    monkeypatch.setattr(flash, "fused_hy4_ihc_post", post)
    counts = []

    def block(index):
        def forward(positions, hidden, batch, allocator, hashes, pending):
            counts.append(index)
            if pending is not None:
                hidden = flash.HYV4FlashDecoderLayer._finish_post(hidden, pending)
            if hidden.ndim == 2:
                hidden = hidden[:, None, :].expand(-1, 4, -1)
            gates = torch.arange(1, 5).view(1, 4, 1)
            return hidden, (hidden[:, 0] + index + 1, gates, None)

        return forward

    inputs = torch.arange(15, dtype=torch.float32).reshape(3, 5)
    tokens = torch.arange(3)
    layers = [block(i) for i in range(4)]

    def stage(start, end):
        return SimpleNamespace(
            pp_group=SimpleNamespace(is_first_rank=start == 0, is_last_rank=end == 4),
            config=SimpleNamespace(hc_mult=4, hidden_size=5),
            embed_tokens=lambda _: inputs,
            layers=layers,
            start_layer=start,
            end_layer=end,
            engram_hasher=None,
            engram_index={},
            rope_store=None,
            hc_head=lambda x, _: x,
            norm=None,
        )

    run = flash.HYV4FlashModel.forward
    batch = SimpleNamespace()
    reference = run(stage(0, 4), tokens, tokens, batch)
    counts.clear()
    proxy = run(stage(0, 2), tokens, tokens, batch)
    assert proxy["hidden_states"].shape == (3, 20)
    result = run(stage(2, 4), tokens, tokens, batch, pp_proxy_tensors=proxy)
    assert counts == [0, 1, 2, 3]
    assert torch.equal(result, reference)


def test_hy4_flash_row_layout_and_window_indexer_cache(monkeypatch):
    from sglang.srt.layers.attention.dsa.dsa_topk_backend import TopkTransformMethod
    from sglang.srt.model_executor.forward_mode import ForwardMode
    from sglang.srt.models import hunyuan_v4_flash as flash

    attn_md = SimpleNamespace(
        dsa_seqlens_expanded=torch.tensor([10, 11, 12], dtype=torch.int32),
        real_page_table=torch.zeros((3, 2), dtype=torch.int32),
    )

    def make_wrapper():
        return SimpleNamespace(
            attn_metadata=attn_md,
            indexer_page_table=None,
            topk_transform_method=TopkTransformMethod.PAGED,
            get_seqlens_expanded=lambda: attn_md.dsa_seqlens_expanded,
            get_page_table_64=lambda: attn_md.real_page_table,
        )

    batch = SimpleNamespace(
        forward_mode=ForwardMode.TARGET_VERIFY,
        seq_lens=torch.tensor([9], dtype=torch.int32),
        seq_lens_cpu=torch.tensor([9], dtype=torch.int32),
        batch_size=1,
        hy4f_layouts={},
    )
    layout_a = flash._row_layout(batch, make_wrapper(), 3)
    layout_b = flash._row_layout(batch, make_wrapper(), 3)
    assert layout_a is layout_b

    calls = []

    def fake_window_indices(pos, pages, r2b, ragged, window, topk):
        calls.append((window, topk))
        return torch.arange(pos.shape[0] * topk, dtype=torch.int32).view(
            pos.shape[0], topk
        )

    monkeypatch.setattr(flash.indexpool_kernels, "window_indices", fake_window_indices)
    monkeypatch.setattr(
        flash,
        "get_attn_backend",
        lambda: SimpleNamespace(get_indexer_metadata=lambda _lid, _fb: make_wrapper()),
    )
    monkeypatch.setattr(flash, "get_token_to_kv_pool", lambda: object())

    indexer0 = flash.FlashWindowIndexer(512, 512)
    indexer1 = flash.FlashWindowIndexer(512, 512)
    q_lora = torch.zeros((3, 8))
    out0 = indexer0(None, q_lora, None, batch, layer_id=0)
    out1 = indexer1(None, q_lora, None, batch, layer_id=1)
    assert len(calls) == 1
    assert out0 is out1


def test_dfly_greedy_packs_single_all_gather(monkeypatch):
    from sglang.srt.models import hunyuan_v4_flash_dfly as dfly_mod

    gather_calls = []

    class FakeTPGroup:
        world_size = 4

        def all_gather_into_tensor(self, output, input_tensor):
            gather_calls.append(tuple(input_tensor.shape))
            rows = input_tensor.shape[0]
            # Construct 4 ranks with distinct maxima so rank 2 wins row 0 and rank 1 wins row 1.
            vals = torch.tensor(
                [[1.0, 2.0], [1.5, 9.0], [8.0, 3.0], [4.0, 5.0]], dtype=torch.float32
            )[:, :rows]
            ids = torch.tensor(
                [[10, 20], [110, 120], [210, 220], [310, 320]], dtype=torch.int32
            )[:, :rows]
            packed = torch.stack((vals.view(torch.int32), ids), dim=-1).reshape(-1, 2)
            output.copy_(packed)

    monkeypatch.setattr(
        dfly_mod, "get_parallel", lambda: SimpleNamespace(tp_group=FakeTPGroup())
    )
    monkeypatch.setattr(
        dfly_mod.torch, "mm", lambda a, b, out_dtype=None: (a @ b).to(out_dtype or a.dtype)
    )
    model = SimpleNamespace(
        lm_head=SimpleNamespace(
            shard_indices=SimpleNamespace(
                num_org_elements=4, org_vocab_start_index=100
            ),
            weight=torch.randn(4, 8, dtype=torch.float32),
        )
    )
    hidden = torch.randn(2, 8, dtype=torch.float32)
    result = dfly_mod.HYV4FlashDFly._greedy(model, hidden)
    assert gather_calls == [(2, 2)]
    assert result.tolist() == [210, 120]


def test_dflash_draft_input_reuses_cached_length_buffers():
    from sglang.srt.speculative.draft_worker_common import make_draft_input_v2

    a = make_draft_input_v2(
        bonus_tokens=torch.tensor([1]), new_seq_lens=torch.tensor([8], dtype=torch.int32)
    )
    a._ensure_prepare_length_buffers(1, "cpu")
    b = make_draft_input_v2(
        bonus_tokens=torch.tensor([2]), new_seq_lens=torch.tensor([9], dtype=torch.int32)
    )
    b._ensure_prepare_length_buffers(1, "cpu")
    assert b._prepare_batch_seq_lens_cpu_buf is a._prepare_batch_seq_lens_cpu_buf
    assert b._prepare_cur_kv_lens_cpu_buf is a._prepare_cur_kv_lens_cpu_buf
    assert b._prepare_nxt_kv_lens_cpu_buf is a._prepare_nxt_kv_lens_cpu_buf
    assert b._prepare_cur_kv_lens_gpu_buf is a._prepare_cur_kv_lens_gpu_buf
    assert b._prepare_nxt_kv_lens_gpu_buf is a._prepare_nxt_kv_lens_gpu_buf


def test_sm70_dflash_chain_sample_and_commit_pack_parity():
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (7, 0):
        return
    from sglang.kernels.ops.speculative.sm70_dflash_chain_sample import (
        sm70_dflash_chain_sample,
        sm70_dflash_chain_sample_supported,
        sm70_dflash_commit_pack,
    )
    from sglang.srt.sampling.sampling_batch_info import SamplingBatchInfo
    from sglang.srt.speculative.dflash_utils import (
        commit_accept,
        compute_dflash_sampling_correct_drafts_and_bonus,
    )

    device = torch.device("cuda:0")
    gen = torch.Generator(device=device).manual_seed(123)
    bs, width, vocab = 1, 7, 1024
    logits = torch.randn((bs * width, vocab), device=device, dtype=torch.float32, generator=gen) * 2.5
    logits[:, :128] = float("-inf")
    cands = torch.randint(128, vocab, (bs, width), device=device, dtype=torch.int64, generator=gen)
    sbi = SamplingBatchInfo(
        temperatures=torch.tensor([[0.9]], device=device, dtype=torch.float32),
        top_ps=torch.tensor([1.0], device=device, dtype=torch.float32),
        top_ks=torch.tensor([-1], device=device, dtype=torch.int32),
        min_ps=torch.tensor([0.0], device=device, dtype=torch.float32),
        is_all_greedy=False,
        need_top_p_sampling=False,
        need_top_k_sampling=False,
        need_min_p_sampling=False,
        vocab_size=vocab,
    )
    assert sm70_dflash_chain_sample_supported(cands, logits, sbi)
    for _ in range(32):
        c1 = torch.rand((bs, width), device=device, generator=gen)
        c2 = torch.rand((bs,), device=device, generator=gen)
        ref_n, ref_b = compute_dflash_sampling_correct_drafts_and_bonus(
            candidates=cands,
            next_token_logits=logits,
            sampling_info=sbi,
            threshold_single=1.0,
            threshold_acc=1.0,
            uniform_samples=c1,
            uniform_samples_for_final_sampling=c2,
        )
        packed = sm70_dflash_chain_sample(
            cands,
            logits,
            sbi.temperatures,
            threshold_single=1.0,
            threshold_acc=1.0,
            uniform_samples=c1,
            uniform_samples_for_final_sampling=c2,
        )
        assert torch.equal(packed[:, 0], ref_n.to(torch.int64))
        assert torch.equal(packed[:, 1], ref_b.to(torch.int64))
        prefix = torch.tensor([8192], device=device, dtype=torch.int32)
        ref_out, ref_cl = commit_accept(cands, ref_n, ref_b)
        out, cl, nsl, sr, wp = sm70_dflash_commit_pack(
            cands, packed, prefix, write_wire_pack=True
        )
        assert torch.equal(out, ref_out)
        assert torch.equal(cl, ref_cl)
        assert nsl.dtype == torch.int32 and nsl.item() == 8192 + ref_cl.item()
        assert sr.item() == ref_n.item()
        assert torch.equal(wp[:width], out[0])
        assert wp[width].item() == ref_cl.item()
        assert wp[width + 1].item() == nsl.item()
        assert wp[width + 2].item() == ref_b.item()
