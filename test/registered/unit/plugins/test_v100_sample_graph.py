"""Unit tests for V100 speculative rejection-sampling CUDA graph gating."""

import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.environ import envs
from sglang.srt.runtime_context import get_context
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

register_cpu_ci(est_time=2, suite="base-a-test-cpu")
maybe_stub_sgl_kernel()

with patch.object(
    sys, "path", [str(Path(__file__).resolve().parents[4] / "v100_plus"), *sys.path]
):
    from sglang_v100_plus.sample_graph import (
        eagle_sample_graph,
        eligible,
        sample_graph,
    )


def _inputs():
    info = SimpleNamespace(
        is_any_greedy=False,
        need_min_p_sampling=False,
        sampling_seed=None,
        step_penalties=None,
        logit_bias=None,
        has_custom_logit_processor=False,
        return_sampling_masks=[False],
    )
    batch = SimpleNamespace(
        sampling_info=info,
        forward_mode=SimpleNamespace(is_idle=lambda: False),
        seq_lens=torch.tensor([32]),
        has_grammar=False,
        return_logprob=False,
    )
    plan = SimpleNamespace(
        tree_topk=1,
        draft_token_num=3,
        max_tree_depth=3,
        draft_probs=torch.zeros(1, 2, 8),
    )
    return plan, batch, SimpleNamespace(next_token_logits=torch.ones(3, 8))


class TestV100SampleGraph(CustomTestCase):
    def test_supported_policy_is_independent_of_tp_and_pp_placement(self):
        for tp, pp in ((4, 1), (4, 2), (8, 1)):
            with get_context().override_server_args(
                model_path="dummy",
                tp_size=tp,
                pp_size=pp,
                disable_overlap_schedule=True,
                max_running_requests=1,
                speculative_algorithm="EAGLE",
                speculative_use_rejection_sampling=True,
            ):
                plan, batch, _ = _inputs()
                self.assertTrue(eligible(plan, batch, None, None))

    def test_feature_exclusions_preserve_all_sampler_arguments(self):
        cases = (
            ("return_logprob", True),
            ("has_grammar", True),
            ("is_any_greedy", True),
            ("need_min_p_sampling", True),
            ("sampling_seed", torch.tensor([531])),
            ("step_penalties", object()),
            ("logit_bias", torch.zeros(1, 8)),
            ("has_custom_logit_processor", True),
            ("return_sampling_masks", [True]),
        )
        with (
            get_context().override_server_args(
                model_path="dummy",
                disable_overlap_schedule=True,
                max_running_requests=1,
                speculative_algorithm="EAGLE",
                speculative_use_rejection_sampling=True,
            ),
            patch(
                "sglang_v100_plus.sample_graph.SampleGraph",
                side_effect=AssertionError("GPU allocation"),
            ),
        ):
            for name, value in cases:
                with self.subTest(field=name):
                    plan, batch, output = _inputs()
                    owner = batch if hasattr(batch, name) else batch.sampling_info
                    setattr(owner, name, value)
                    calls = []

                    def ordinary(*args, **kwargs):
                        calls.append((args, kwargs))
                        return "ordinary"

                    self.assertEqual(
                        sample_graph(ordinary, plan, batch, output), "ordinary"
                    )
                    self.assertEqual(len(calls), 1)
                    self.assertIs(calls[0][0][0], plan)
                    self.assertIs(calls[0][0][1], batch)
                    self.assertIs(calls[0][0][2], output)

    def test_incomplete_and_branched_trees_do_not_allocate_a_graph(self):
        with (
            get_context().override_server_args(
                model_path="dummy",
                disable_overlap_schedule=True,
                max_running_requests=1,
                speculative_algorithm="EAGLE",
                speculative_use_rejection_sampling=True,
            ),
            patch(
                "sglang_v100_plus.sample_graph.SampleGraph",
                side_effect=AssertionError("GPU allocation"),
            ),
        ):
            for topk, tokens, depth in ((2, 3, 3), (1, 3, 2), (1, 5, 5)):
                with self.subTest(topk=topk, tokens=tokens, depth=depth):
                    plan, batch, output = _inputs()
                    plan.tree_topk = topk
                    plan.draft_token_num = tokens
                    plan.max_tree_depth = depth
                    self.assertFalse(eligible(plan, batch, None, None))
                    self.assertEqual(
                        sample_graph(lambda *a, **kw: "ordinary", plan, batch, output),
                        "ordinary",
                    )

    def test_eagle_sample_graph_forwards_extra_kwargs_and_bypasses_when_disabled(self):
        plan, batch, output = _inputs()
        watermark = object()
        injected = torch.tensor([2])
        generator = torch.Generator().manual_seed(531)
        local_keys = object()

        def native(p, b, out, mask, **kwargs):
            return kwargs

        with (
            patch(
                "sglang_v100_plus.sample_graph.sample_graph",
                side_effect=AssertionError("should bypass graph"),
            ),
        ):
            with envs.SGLANG_OPT_SM70_SPEC_SAMPLE_GRAPH.override(False):
                got = eagle_sample_graph(native, plan, batch, output)
                self.assertIsNone(got["watermark"])

            with envs.SGLANG_OPT_SM70_SPEC_SAMPLE_GRAPH.override(True):
                for extra in (
                    {"watermark": watermark},
                    {"simulated_acc_len": injected},
                    {"simulated_acc_len_rng": generator},
                    {"sparse_bonus_argmax": True},
                    {"local_keys": local_keys},
                    {"has_custom_logit_processor": True},
                ):
                    with self.subTest(extra=tuple(extra)):
                        got = eagle_sample_graph(native, plan, batch, output, **extra)
                        for key, val in extra.items():
                            self.assertIs(got[key], val)


if __name__ == "__main__":
    unittest.main()
