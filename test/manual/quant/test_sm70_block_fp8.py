"""SM70 block-FP8 loading/routing versus independently dequantized weights.

Run with the V100 plugin and strict dispatch enabled. Distinct scale blocks,
signed E4M3 values and masked EP routes catch scale/layout/type confusion.
"""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch.nn.functional as F

from sglang.test.test_utils import CustomTestCase


class TestSM70BlockFP8(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        assert torch.cuda.get_device_capability() == (7, 0)
        from sglang.srt.plugins import load_plugins

        load_plugins()

    def test_dense_draft_projections_and_graph_replay(self):
        from sglang_v100_plus.fp8 import apply_fp8_dense, prepare_fp8_dense

        from sglang.srt.layers.quantization.fp8 import Fp8Config, Fp8LinearMethod
        from sglang.srt.runtime_context import get_context

        self.enterContext(
            get_context().override_server_args(
                model_path="dummy", disable_overlap_schedule=True
            )
        )
        torch.manual_seed(85)
        method = Fp8LinearMethod(
            Fp8Config(is_checkpoint_fp8_serialized=True, weight_block_size=[128, 128])
        )
        for n, k in (
            (4096, 20480),
            (768, 4096),
            (4096, 512),
            (3072, 4096),
            (4096, 1536),
        ):
            codes = torch.randint(254, (n, k), device="cuda", dtype=torch.int32)
            codes = (codes + (codes >= 127)).to(torch.uint8)
            weight = codes.view(torch.float8_e4m3fn)
            scales = torch.rand(n // 128, k // 128, device="cuda") * 0.001 + 0.0005
            expanded = scales.half().repeat_interleave(128, 0).repeat_interleave(128, 1)
            reference = (weight.float() * expanded.float()).half()
            layer = torch.nn.Module()
            layer.orig_dtype = torch.float16
            layer.output_size_per_partition, layer.input_size_per_partition = n, k
            layer.register_parameter(
                "weight", torch.nn.Parameter(weight, requires_grad=False)
            )
            layer.register_parameter(
                "weight_scale_inv", torch.nn.Parameter(scales, requires_grad=False)
            )
            prepare_fp8_dense(None, method, layer)
            for rows in (1, 8, 37, 129, 385):
                with self.subTest(n=n, k=k, rows=rows), torch.inference_mode():
                    x = torch.randn(rows, k, device="cuda", dtype=torch.float16) * 0.1
                    actual = apply_fp8_dense(None, method, layer, x)
                    torch.testing.assert_close(
                        actual,
                        F.linear(x.float(), reference.float()).half(),
                        rtol=0.005,
                        atol=0.003,
                    )
                    graph = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(graph):
                        output = apply_fp8_dense(None, method, layer, x)
                    x.normal_(std=0.1)
                    graph.replay()
                    torch.testing.assert_close(
                        output,
                        F.linear(x.float(), reference.float()).half(),
                        rtol=0.005,
                        atol=0.003,
                    )

    def test_tp8_unquantized_projection_shapes(self):
        from sglang_v100_plus.kernels.gemm import linear_dense, supported

        torch.manual_seed(45)
        for n, k in (
            (2048, 2560),
            (12, 2560),
            (2560, 768),
            (160, 2560),
            (2560, 80),
            (31040, 2560),
        ):
            weight = torch.randn(n, k, device="cuda", dtype=torch.float16) * 0.02
            for rows in (1, 2, 3, 4):
                with self.subTest(n=n, k=k, rows=rows):
                    x = torch.randn(rows, k, device="cuda", dtype=torch.float16)
                    self.assertTrue(supported(x, weight))
                    actual = linear_dense(x, weight)
                    torch.testing.assert_close(
                        actual, F.linear(x, weight), rtol=0.005, atol=0.003
                    )

    def test_tp8_three_head_sparse_attention(self):
        from sglang_v100_plus.kernels.qsa_cuda import (
            sm70_cuda_qsa_decode,
            sm70_cuda_qsa_prefill,
        )
        from sglang_v100_plus.qsa import QwenSparseAttnBackend

        torch.manual_seed(31)
        pool, length, rows, heads = 96, 64, 3, 3
        keys = torch.randn(pool, 1, 256, device="cuda", dtype=torch.float16)
        values = torch.randn_like(keys)
        table = torch.randperm(pool, device="cuda")[:length].to(torch.int32)[None]
        queries = torch.randn(rows, heads, 256, device="cuda", dtype=torch.float16)
        selected = torch.arange(length, device="cuda", dtype=torch.int32)[None].repeat(
            rows, 1
        )
        requests = torch.zeros(rows, device="cuda", dtype=torch.int32)
        lengths = torch.full((rows,), length, device="cuda", dtype=torch.int32)
        scale = 256**-0.5
        dense_slots = table[0, :rows].long()
        dense_k, dense_v = keys[dense_slots].half(), values[dense_slots].half()
        dense = QwenSparseAttnBackend._forward_sm70_dense_prefill(
            queries, dense_k, dense_v, [rows], scale
        )
        dense_reference = torch.stack(
            [
                (
                    queries[row].float() @ dense_k[: row + 1, 0].float().T * scale
                ).softmax(-1)
                @ dense_v[: row + 1, 0].float()
                for row in range(rows)
            ]
        ).half()
        torch.testing.assert_close(dense, dense_reference, rtol=0.005, atol=0.003)

        def reference(selections, counts):
            result = []
            for row, count in enumerate(counts):
                positions = selections[row, :count].long()
                positions = positions[positions >= 0]
                slots = table[0, positions].long()
                k = keys[slots, 0].float()
                v = values[slots, 0].float()
                result.append((queries[row].float() @ k.T * scale).softmax(-1) @ v)
            return torch.stack(result).half()

        actual = sm70_cuda_qsa_decode(
            queries, keys, values, table, requests, selected, lengths, scale
        )
        torch.testing.assert_close(
            actual, reference(selected, [length] * rows), rtol=0.005, atol=0.003
        )
        # Prefix-sized causal selections vary per query, including a masked
        # candidate; the native prefill kernel must honor these row boundaries.
        selections = torch.full_like(selected, -1)
        counts = [17, 33, 64]
        for row, count in enumerate(counts):
            selections[row, :count] = torch.arange(
                count, device="cuda", dtype=torch.int32
            )
        actual = sm70_cuda_qsa_prefill(
            queries, keys, values, table, requests[:1], selections, lengths[:1], scale
        )
        torch.testing.assert_close(
            actual, reference(selections, counts), rtol=0.005, atol=0.003
        )

    def test_tensor_core_prefill_keeps_each_querys_sparse_causal_set(self):
        """A shared KV tile must not turn the selected union into every row's keys."""
        from sglang_v100_plus.kernels.qsa_prefill import qsa_masked_prefill

        torch.manual_seed(83)
        rows, length, topk, pool = 129, 257, 64, 321
        keys = torch.randn(pool, 1, 256, device="cuda", dtype=torch.float16)
        values = torch.randn_like(keys)
        table = torch.stack(
            [torch.randperm(pool, device="cuda")[:length] for _ in range(2)]
        ).int()
        requests = torch.tensor([1], dtype=torch.int32, device="cuda")
        # Distinct per-row candidates, including bit 31, future keys, a completely
        # masked row and a ragged last query/head tile.
        indices = (
            torch.rand(rows, length, device="cuda")
            .argsort(1)[:, :topk]
            .int()
            .contiguous()
        )
        indices[0].fill_(-1)
        indices[1, :4] = torch.tensor([-1, length + 5, 31, 32], device="cuda")
        remaining = torch.arange(length, device="cuda")
        indices[1, 4:] = remaining[(remaining != 31) & (remaining != 32)][: topk - 4]
        visible = length - rows + torch.arange(rows, device="cuda") + 1
        valid = (indices >= 0) & (indices < visible[:, None])
        valid &= torch.arange(topk, device="cuda")[None] < visible[:, None]
        slots = table[1, indices.clamp(0, length - 1).long()].long()
        k, v = keys[slots, 0].float(), values[slots, 0].float()
        for heads in (3, 6):
            with self.subTest(heads=heads):
                q = torch.randn(rows, heads, 256, device="cuda", dtype=torch.float16)
                logits = torch.bmm(q.float(), k.transpose(1, 2)) * (256**-0.5)
                probabilities = logits.masked_fill(~valid[:, None], -torch.inf).softmax(
                    -1
                )
                expected = torch.bmm(probabilities.nan_to_num(), v).half()
                actual = qsa_masked_prefill(
                    q, keys, values, table, requests, indices, length, 256**-0.5
                )
                torch.testing.assert_close(actual, expected, rtol=0.005, atol=0.003)
                self.assertFalse(bool(actual[0].any()))

    def test_routed_experts_and_masked_rows(self):
        from sglang_v100_plus.fp8 import apply_fp8_moe, prepare_fp8_moe

        from sglang.srt.layers.moe.fused_moe_triton.fused_marlin_moe import (
            fused_marlin_moe,
        )
        from sglang.srt.layers.moe.token_dispatcher.standard import (
            StandardDispatchOutput,
        )
        from sglang.srt.layers.moe.topk import StandardTopKOutput
        from sglang.srt.layers.moe.utils import initialize_moe_config
        from sglang.srt.layers.quantization.fp8 import Fp8Config, Fp8MoEMethod
        from sglang.srt.runtime_context import get_context

        with get_context().override_server_args(
            model_path="dummy", moe_runner_backend="marlin"
        ):
            initialize_moe_config()
            torch.manual_seed(24)
            e, h, intermediate = 4, 2560, 640
            layer = torch.nn.Module()
            layer.params_dtype = torch.float16
            reference = {}
            for prefix, n, k in (("w13", 2 * intermediate, h), ("w2", h, intermediate)):
                # Cover every finite E4M3 encoding, including subnormals and
                # negative zero. Scale separately for realistic magnitudes.
                codes = torch.randint(254, (e, n, k), device="cuda", dtype=torch.int32)
                codes = (codes + (codes >= 127)).to(torch.uint8)
                weight = codes.view(torch.float8_e4m3fn)
                scales = (
                    torch.rand(e, n // 128, k // 128, device="cuda") * 0.001 + 0.0005
                )
                expanded = (
                    scales.half().repeat_interleave(128, 1).repeat_interleave(128, 2)
                )
                reference[prefix] = (weight.float() * expanded.float()).half()
                layer.register_parameter(
                    prefix + "_weight", torch.nn.Parameter(weight, requires_grad=False)
                )
                layer.register_parameter(
                    prefix + "_weight_scale_inv",
                    torch.nn.Parameter(scales, requires_grad=False),
                )
            method = Fp8MoEMethod(
                Fp8Config(
                    is_checkpoint_fp8_serialized=True, weight_block_size=[128, 128]
                )
            )
            prepare_fp8_moe(None, method, layer)
            for rows in (1, 2, 3, 4, 128):
                for masked in (False, True):
                    with self.subTest(rows=rows, masked=masked):
                        x = (
                            torch.randn(rows, h, device="cuda", dtype=torch.float16)
                            * 0.1
                        )
                        ids = (
                            torch.arange(
                                rows * 2, device="cuda", dtype=torch.int32
                            ).reshape(rows, 2)
                            % e
                        )
                        if masked:
                            ids[::2, 1] = -1
                            ids[0].fill_(-1)
                        weights = torch.rand(
                            rows, 2, device="cuda", dtype=torch.float32
                        )
                        expected = torch.zeros_like(x, dtype=torch.float32)
                        for row in range(rows):
                            for route in range(2):
                                expert = int(ids[row, route])
                                if expert < 0:
                                    continue
                                gu = F.linear(
                                    x[row : row + 1], reference["w13"][expert]
                                )
                                gate, up = gu.float().chunk(2, dim=-1)
                                activation = (F.silu(gate) * up).half()
                                down = F.linear(activation, reference["w2"][expert])
                                expected[row] += (
                                    (down.float() * weights[row, route])
                                    .half()[0]
                                    .float()
                                )
                        actual = fused_marlin_moe(
                            x,
                            layer.w13_weight,
                            layer.w2_weight,
                            layer.w13_weight_scale_inv,
                            layer.w2_weight_scale_inv,
                            torch.zeros(rows, e, device="cuda"),
                            weights,
                            ids,
                            num_bits=8,
                            inplace=False,
                            expert_map=torch.arange(e, device="cuda", dtype=torch.int32)
                            if masked
                            else None,
                            global_num_experts=e,
                        )
                        self.assertTrue(bool(torch.isfinite(actual).all()))
                        if rows == 128:
                            from sglang_v100_plus.kernels import moe_marlin

                            # Keep the same routing, weights and FP16 boundaries;
                            # compare actual bits, including signed zero.
                            with patch.object(
                                moe_marlin, "_sm70_marlin_user_tuning", True
                            ):
                                native = fused_marlin_moe(
                                    x,
                                    layer.w13_weight,
                                    layer.w2_weight,
                                    layer.w13_weight_scale_inv,
                                    layer.w2_weight_scale_inv,
                                    torch.zeros(rows, e, device="cuda"),
                                    weights,
                                    ids,
                                    num_bits=8,
                                    inplace=False,
                                    expert_map=torch.arange(
                                        e, device="cuda", dtype=torch.int32
                                    )
                                    if masked
                                    else None,
                                    global_num_experts=e,
                                )
                            self.assertTrue(
                                torch.equal(
                                    actual.view(torch.int16), native.view(torch.int16)
                                )
                            )
                        torch.testing.assert_close(
                            actual, expected.half(), rtol=0.005, atol=0.003
                        )
                        if rows <= 4:
                            from sglang_v100_plus.kernels.sm70_fp8_moe_decode import (
                                fp8_moe_decode,
                            )

                            vector = fp8_moe_decode(
                                x,
                                layer.w13_weight,
                                layer.w2_weight,
                                layer.w13_weight_scale_inv,
                                layer.w2_weight_scale_inv,
                                ids,
                                weights,
                            )
                            torch.testing.assert_close(
                                vector, expected.half(), rtol=0.005, atol=0.003
                            )
                            per_row = torch.cat(
                                [
                                    fp8_moe_decode(
                                        x[row : row + 1],
                                        layer.w13_weight,
                                        layer.w2_weight,
                                        layer.w13_weight_scale_inv,
                                        layer.w2_weight_scale_inv,
                                        ids[row : row + 1],
                                        weights[row : row + 1],
                                    )
                                    for row in range(rows)
                                ]
                            )
                            self.assertTrue(
                                torch.equal(
                                    vector.view(torch.int16), per_row.view(torch.int16)
                                )
                            )
                            vector_graph = torch.cuda.CUDAGraph()
                            with torch.cuda.graph(vector_graph):
                                replay = fp8_moe_decode(
                                    x,
                                    layer.w13_weight,
                                    layer.w2_weight,
                                    layer.w13_weight_scale_inv,
                                    layer.w2_weight_scale_inv,
                                    ids,
                                    weights,
                                )
                            vector_graph.replay()
                            torch.testing.assert_close(
                                replay, expected.half(), rtol=0.005, atol=0.003
                            )
                            # Real EP decode retains ten global route slots.
                            # Masked slots may contain stale scratch from the
                            # preceding layer or graph replay and must vanish.
                            ten_ids = torch.full(
                                (rows, 10), -1, device="cuda", dtype=torch.int32
                            )
                            for row in range(rows):
                                slots = torch.tensor(
                                    [(i * 3 + row) % 10 for i in range(e)],
                                    device="cuda",
                                )
                                ten_ids[row, slots] = (
                                    torch.arange(e, device="cuda", dtype=torch.int32)
                                    + row
                                ) % e
                            ten_weights = torch.rand(
                                (rows, 10), device="cuda", dtype=torch.float32
                            )
                            ten_expected = torch.zeros_like(x, dtype=torch.float32)
                            for row in range(rows):
                                for i in range(e):
                                    route, expert = (i * 3 + row) % 10, (i + row) % e
                                    gu = F.linear(
                                        x[row : row + 1], reference["w13"][expert]
                                    )
                                    gate, up = gu.float().chunk(2, dim=-1)
                                    act = (F.silu(gate) * up).half()
                                    down = F.linear(act, reference["w2"][expert])
                                    ten_expected[row : row + 1] += (
                                        (down.float() * ten_weights[row, route])
                                        .half()
                                        .float()
                                    )
                            ten_actual = fp8_moe_decode(
                                x,
                                layer.w13_weight,
                                layer.w2_weight,
                                layer.w13_weight_scale_inv,
                                layer.w2_weight_scale_inv,
                                ten_ids,
                                ten_weights,
                            )
                            torch.testing.assert_close(
                                ten_actual, ten_expected.half(), rtol=0.005, atol=0.003
                            )
                            if not masked:
                                # Place the same independently checked experts
                                # at the end of real TP8/TP4 local banks. This
                                # exercises dispatch and large expert offsets.
                                for local_experts, tp, pp in ((64, 8, 1), (128, 4, 2)):
                                    bank = SimpleNamespace(
                                        **{
                                            name: torch.zeros(
                                                (
                                                    local_experts,
                                                    *getattr(layer, name).shape[1:],
                                                ),
                                                device="cuda",
                                                dtype=getattr(layer, name).dtype,
                                            )
                                            for name in (
                                                "w13_weight",
                                                "w2_weight",
                                                "w13_weight_scale_inv",
                                                "w2_weight_scale_inv",
                                            )
                                        }
                                    )
                                    # Only the final experts contain data: an
                                    # index wrapped into the prefix must fail.
                                    for name, value in vars(bank).items():
                                        value[-e:].copy_(getattr(layer, name))
                                    bank_ids = torch.where(
                                        ten_ids >= 0,
                                        ten_ids + local_experts - e,
                                        ten_ids,
                                    )
                                    vector_method = SimpleNamespace(
                                        moe_runner_config=SimpleNamespace(
                                            is_gated=True,
                                            activation="silu",
                                            apply_router_weight_on_input=False,
                                            routed_scaling_factor=None,
                                            gemm1_alpha=None,
                                            gemm1_clamp_limit=None,
                                            swiglu_limit=None,
                                        )
                                    )
                                    dispatch = StandardDispatchOutput(
                                        x,
                                        None,
                                        StandardTopKOutput(ten_weights, bank_ids, None),
                                    )
                                    with get_context().override_server_args(
                                        model_path="dummy",
                                        tp_size=tp,
                                        ep_size=tp,
                                        pp_size=pp,
                                        disable_overlap_schedule=True,
                                        max_running_requests=1,
                                    ):
                                        result = apply_fp8_moe(
                                            None, vector_method, bank, dispatch
                                        ).hidden_states
                                        bank_graph = torch.cuda.CUDAGraph()
                                        with torch.cuda.graph(bank_graph):
                                            bank_output = apply_fp8_moe(
                                                None, vector_method, bank, dispatch
                                            ).hidden_states
                                        bank_ids.fill_(-1)
                                        bank_graph.replay()
                                        self.assertEqual(
                                            int(torch.count_nonzero(bank_output)), 0
                                        )
                                        bank_ids.copy_(
                                            torch.where(
                                                ten_ids >= 0,
                                                ten_ids + local_experts - e,
                                                ten_ids,
                                            )
                                        )
                                        bank_graph.replay()
                                        self.assertTrue(
                                            torch.equal(
                                                result.view(torch.int16),
                                                ten_actual.view(torch.int16),
                                            )
                                        )
                                        self.assertTrue(
                                            torch.equal(
                                                bank_output.view(torch.int16),
                                                ten_actual.view(torch.int16),
                                            )
                                        )
                                        if rows == 4:
                                            # Ragged prefill changes route padding
                                            # but must preserve every output bit.
                                            import importlib

                                            marlin = importlib.import_module(
                                                "sglang.srt.layers.moe.fused_moe_triton.fused_marlin_moe"
                                            )
                                            bank.w13_weight_scale_inv._sm70_fp8_scale = True
                                            bank.w2_weight_scale_inv._sm70_fp8_scale = (
                                                True
                                            )
                                            prefill_rows = 4165
                                            repeats = (prefill_rows + rows - 1) // rows
                                            prefill_x = x.repeat(repeats, 1)[
                                                :prefill_rows
                                            ].contiguous()
                                            prefill_ids = bank_ids.repeat(repeats, 1)[
                                                :prefill_rows
                                            ].contiguous()
                                            prefill_ids[:2].fill_(-1)
                                            prefill_weights = ten_weights.repeat(
                                                repeats, 1
                                            )[:prefill_rows].contiguous()

                                            def run_prefill():
                                                return fused_marlin_moe(
                                                    prefill_x,
                                                    bank.w13_weight,
                                                    bank.w2_weight,
                                                    bank.w13_weight_scale_inv,
                                                    bank.w2_weight_scale_inv,
                                                    torch.zeros(
                                                        prefill_rows,
                                                        local_experts,
                                                        device="cuda",
                                                    ),
                                                    prefill_weights,
                                                    prefill_ids,
                                                    num_bits=8,
                                                    inplace=False,
                                                    expert_map=torch.arange(
                                                        local_experts,
                                                        device="cuda",
                                                        dtype=torch.int32,
                                                    ),
                                                    global_num_experts=local_experts,
                                                )

                                            aligned = run_prefill()
                                            with patch.object(
                                                marlin,
                                                "select_marlin_moe_block_size",
                                                return_value=64,
                                            ):
                                                control = run_prefill()
                                            self.assertTrue(
                                                torch.equal(
                                                    aligned.view(torch.uint8),
                                                    control.view(torch.uint8),
                                                )
                                            )
                                            self.assertEqual(
                                                int(torch.count_nonzero(aligned[:2])), 0
                                            )
                                            del (
                                                aligned,
                                                control,
                                                prefill_x,
                                                prefill_ids,
                                                prefill_weights,
                                            )
                                    del bank_graph, bank, bank_output, result
                            live_graph = torch.cuda.CUDAGraph()
                            with torch.cuda.graph(live_graph):
                                live_out = fp8_moe_decode(
                                    x,
                                    layer.w13_weight,
                                    layer.w2_weight,
                                    layer.w13_weight_scale_inv,
                                    layer.w2_weight_scale_inv,
                                    ten_ids,
                                    ten_weights,
                                )
                            saved_ids = ten_ids.clone()
                            ten_ids.fill_(-1)
                            live_graph.replay()
                            self.assertEqual(int(torch.count_nonzero(live_out)), 0)
                            ten_ids.copy_(saved_ids)
                            live_graph.replay()
                            torch.testing.assert_close(
                                live_out, ten_expected.half(), rtol=0.005, atol=0.003
                            )
                        if masked:
                            self.assertEqual(int(torch.count_nonzero(actual[0])), 0)
                        if rows in (3, 128) and masked:
                            # Verify the same expert masking under the graph
                            # replay used for ordinary/speculative decoding.
                            graph = torch.cuda.CUDAGraph()
                            with torch.cuda.graph(graph):
                                graphed = fused_marlin_moe(
                                    x,
                                    layer.w13_weight,
                                    layer.w2_weight,
                                    layer.w13_weight_scale_inv,
                                    layer.w2_weight_scale_inv,
                                    torch.zeros(rows, e, device="cuda"),
                                    weights,
                                    ids,
                                    num_bits=8,
                                    inplace=False,
                                    expert_map=torch.arange(
                                        e, device="cuda", dtype=torch.int32
                                    ),
                                    global_num_experts=e,
                                )
                            for _ in range(2):
                                graph.replay()
                                torch.testing.assert_close(
                                    graphed, expected.half(), rtol=0.005, atol=0.003
                                )

    def test_routed_experts_wmma_small_verify_and_graph_replay(self):
        from sglang_v100_plus.fp8 import apply_fp8_moe, prepare_fp8_moe

        from sglang.srt.layers.moe.token_dispatcher.standard import (
            StandardDispatchOutput,
        )
        from sglang.srt.layers.moe.topk import StandardTopKOutput
        from sglang.srt.layers.moe.utils import initialize_moe_config
        from sglang.srt.layers.quantization.fp8 import Fp8Config, Fp8MoEMethod
        from sglang.srt.runtime_context import get_context

        with get_context().override_server_args(
            model_path="dummy",
            moe_runner_backend="marlin",
            disable_overlap_schedule=True,
            max_running_requests=1,
        ):
            initialize_moe_config()
            torch.manual_seed(91)
            for h, inter, topk, clamp, scale, e, row_list in (
                (1536, 768, 16, 10.0, 3.998, 8, (3, 7, 8)),
                (2560, 640, 10, None, None, 8, (7,)),
                (1536, 768, 16, 10.0, 3.998, 64, (37,)),
            ):
                layer = torch.nn.Module()
                layer.params_dtype = torch.float16
                reference = {}
                for prefix, n, k in (("w13", 2 * inter, h), ("w2", h, inter)):
                    codes = torch.randint(
                        254, (e, n, k), device="cuda", dtype=torch.int32
                    )
                    codes = (codes + (codes >= 127)).to(torch.uint8)
                    weight = codes.view(torch.float8_e4m3fn)
                    scales = (
                        torch.rand(e, n // 128, k // 128, device="cuda") * 0.001
                        + 0.0005
                    )
                    expanded = (
                        scales.half()
                        .repeat_interleave(128, 1)
                        .repeat_interleave(128, 2)
                    )
                    reference[prefix] = (weight.float() * expanded.float()).half()
                    layer.register_parameter(
                        prefix + "_weight",
                        torch.nn.Parameter(weight, requires_grad=False),
                    )
                    layer.register_parameter(
                        prefix + "_weight_scale_inv",
                        torch.nn.Parameter(scales, requires_grad=False),
                    )
                method = Fp8MoEMethod(
                    Fp8Config(
                        is_checkpoint_fp8_serialized=True, weight_block_size=[128, 128]
                    )
                )
                prepare_fp8_moe(None, method, layer)
                wmma_method = SimpleNamespace(
                    moe_runner_config=SimpleNamespace(
                        is_gated=True,
                        activation="silu",
                        apply_router_weight_on_input=False,
                        no_combine=False,
                        routed_scaling_factor=scale,
                        gemm1_alpha=None,
                        gemm1_clamp_limit=None,
                        swiglu_limit=clamp,
                    )
                )
                for rows in row_list:
                    with self.subTest(h=h, inter=inter, topk=topk, rows=rows):
                        x = (
                            torch.randn(rows, h, device="cuda", dtype=torch.float16)
                            * 0.1
                        )
                        ids = torch.full(
                            (rows, topk), -1, device="cuda", dtype=torch.int32
                        )
                        for r in range(rows):
                            active = min(e, topk // 2)
                            ids[r, :active] = (
                                torch.arange(active, device="cuda", dtype=torch.int32)
                                + r
                            ) % e
                        ids[0].fill_(-1)
                        weights = torch.rand(
                            rows, topk, device="cuda", dtype=torch.float32
                        )
                        expected = torch.zeros_like(x, dtype=torch.float32)
                        for r in range(rows):
                            for k_idx in range(topk):
                                ei = int(ids[r, k_idx])
                                if ei < 0:
                                    continue
                                gu = F.linear(x[r : r + 1], reference["w13"][ei])
                                g, u = gu.float().chunk(2, dim=-1)
                                if clamp is not None:
                                    g = g.clamp(max=clamp)
                                    u = u.clamp(-clamp, clamp)
                                    act = (F.silu(g).half().float() * u).half()
                                else:
                                    act = (F.silu(g) * u).half()
                                dn = F.linear(act, reference["w2"][ei])
                                expected[r] += (
                                    (dn.float() * weights[r, k_idx]).half()[0].float()
                                )
                        if scale is not None:
                            expected = expected * scale
                        expected_h = expected.half()

                        dispatch = StandardDispatchOutput(
                            x, None, StandardTopKOutput(weights, ids, None)
                        )
                        actual = apply_fp8_moe(
                            None, wmma_method, layer, dispatch
                        ).hidden_states
                        torch.testing.assert_close(
                            actual, expected_h, rtol=0.005, atol=0.003
                        )
                        self.assertEqual(int(torch.count_nonzero(actual[0])), 0)

                        graph = torch.cuda.CUDAGraph()
                        with torch.cuda.graph(graph):
                            graphed = apply_fp8_moe(
                                None, wmma_method, layer, dispatch
                            ).hidden_states
                        saved = ids.clone()
                        ids.fill_(-1)
                        graph.replay()
                        self.assertEqual(int(torch.count_nonzero(graphed)), 0)
                        ids.copy_(saved)
                        graph.replay()
                        torch.testing.assert_close(
                            graphed, expected_h, rtol=0.005, atol=0.003
                        )


if __name__ == "__main__":
    unittest.main()
