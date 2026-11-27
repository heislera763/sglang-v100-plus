"""Checkpoint FP8 KV metadata must stay FP16 when auto-resolved on SM70."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.mem_cache.kv_cache_dtype import configure_kv_cache_dtype
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=1, suite="base-a-test-cpu")


class TestV100KVCacheDtype(CustomTestCase):
    def test_auto_fp8_recipe_keeps_fp16_on_sm70_without_mutating_quant_config(self):
        for draft in (False, True):
            with self.subTest(draft=draft):
                quant = SimpleNamespace(kv_cache_quant_algo="FP8")
                args = dict(
                    server_args_kv_cache_dtype="auto",
                    quant_config=quant,
                    model_dtype=torch.float16,
                    is_draft_worker=draft,
                    is_dflash=False,
                    speculative_draft_attention_backend="triton",
                )
                with patch(
                    "sglang.srt.mem_cache.kv_cache_dtype.get_device_sm",
                    return_value=90,
                ):
                    self.assertEqual(
                        configure_kv_cache_dtype(**args),
                        ("fp8_e4m3", torch.float8_e4m3fn),
                    )
                with patch(
                    "sglang.srt.mem_cache.kv_cache_dtype.get_device_sm",
                    return_value=70,
                ):
                    self.assertEqual(
                        configure_kv_cache_dtype(**args),
                        ("auto", torch.float16),
                    )
                self.assertEqual(quant.kv_cache_quant_algo, "FP8")

    def test_explicit_or_non_fp16_policies_keep_upstream_resolution(self):
        base = dict(
            server_args_kv_cache_dtype="auto",
            quant_config=SimpleNamespace(kv_cache_quant_algo="FP8"),
            model_dtype=torch.float16,
            is_draft_worker=False,
            is_dflash=False,
            speculative_draft_attention_backend="triton",
        )
        cases = (
            (dict(server_args_kv_cache_dtype="fp8_e4m3"), ("fp8_e4m3", torch.float8_e4m3fn)),
            (dict(model_dtype=torch.bfloat16), ("fp8_e4m3", torch.float8_e4m3fn)),
            (dict(quant_config=None), ("auto", torch.float16)),
            (
                dict(quant_config=SimpleNamespace(kv_cache_quant_algo=None)),
                ("auto", torch.float16),
            ),
            (
                dict(is_draft_worker=True, speculative_draft_kv_cache_dtype="fp8_e4m3"),
                ("fp8_e4m3", torch.float8_e4m3fn),
            ),
        )
        with patch(
            "sglang.srt.mem_cache.kv_cache_dtype.get_device_sm", return_value=70
        ):
            for overrides, expected in cases:
                with self.subTest(overrides=overrides):
                    self.assertEqual(
                        configure_kv_cache_dtype(**(base | overrides)), expected
                    )


if __name__ == "__main__":
    unittest.main()
