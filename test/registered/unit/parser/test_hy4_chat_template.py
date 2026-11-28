"""Hy4-Flash Python chat template parity and selection tests."""

import unittest
from types import SimpleNamespace

from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast

from sglang.srt.parser.hy4_chat_template import (
    render_hy4_flash,
    render_hy4_flash_max,
    render_hy4_flash_segments,
)
from sglang.srt.parser.python_chat_template import (
    HY4_FLASH,
    HY4_FLASH_MAX,
    get_python_chat_template,
    render_chat_segments,
    resolve_python_chat_template,
)
from sglang.srt.parser.template_detection import is_hy4_flash_template
from sglang.srt.parser.template_manager import TemplateManager
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=3.0, suite="base-a-test-cpu")


def _hy4_like_template(allow_max: bool = False) -> str:
    efforts = "['max', 'high', 'no_think']" if allow_max else "['no_think', 'high']"
    return (
        "{%- set HYTK = ':opensource' -%}"
        "{%- set hy_start_token = '<｜hy_start{}｜>'.format(HYTK) -%}"
        "{%- set reasoning_mode_token = '<｜reasoning_mode{}｜>'.format(HYTK) -%}"
        f"{{%- if reasoning_effort not in {efforts} -%}}{{%- endif -%}}"
        "{%- if fallback_strategy == 'reasoning_toolcall_retry' -%}{%- endif -%}"
        "{%- macro merge_tool_responses(messages) -%}{%- endmacro -%}"
        "{%- macro render_tool_responses(tool_messages, tool_call_ids) -%}{%- endmacro -%}"
    )


def _tiny_tokenizer(chat_template=None):
    backend = Tokenizer(models.WordLevel(vocab={"[UNK]": 0}, unk_token="[UNK]"))
    backend.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=backend, unk_token="[UNK]", eos_token="<｜hy_end:opensource｜>"
    )
    tokenizer.add_tokens(
        [
            "<｜hy_start:opensource｜>",
            "<｜hy_middle:opensource｜>",
            "<｜hy_end:opensource｜>",
            "<think:opensource>",
            "</think:opensource>",
            "<｜reasoning_mode:opensource｜>",
        ]
    )
    tokenizer.chat_template = chat_template
    return tokenizer


class TestHy4ChatTemplate(CustomTestCase):
    def test_basic_system_user_generation_prompt(self):
        prompt = render_hy4_flash(
            [
                {"role": "system", "content": "Be concise."},
                {"role": "user", "content": "Hi"},
            ],
            add_generation_prompt=True,
        )
        self.assertEqual(
            prompt,
            "<｜hy_start:opensource｜>system<｜hy_middle:opensource｜>Be concise."
            "<｜reasoning_mode:opensource｜>reasoning_effort:high<｜hy_end:opensource｜>"
            "<｜hy_start:opensource｜>user<｜hy_middle:opensource｜>Hi<｜hy_end:opensource｜>"
            "<｜hy_start:opensource｜>assistant<｜hy_middle:opensource｜><think:opensource>",
        )

    def test_synthesized_system_and_no_think(self):
        prompt = render_hy4_flash(
            [
                {"role": "user", "content": "q1"},
                {"role": "assistant", "reasoning_content": "r1", "content": "a1"},
                {"role": "user", "content": "q2"},
            ],
            reasoning_effort="no_think",
            add_generation_prompt=True,
        )
        self.assertEqual(
            prompt,
            "<｜hy_start:opensource｜>system<｜hy_middle:opensource｜>"
            "<｜reasoning_mode:opensource｜>reasoning_effort:no_think<｜hy_end:opensource｜>"
            "<｜hy_start:opensource｜>user<｜hy_middle:opensource｜>q1<｜hy_end:opensource｜>"
            "<｜hy_start:opensource｜>assistant<｜hy_middle:opensource｜>"
            "<think:opensource></think:opensource>a1<｜hy_end:opensource｜>"
            "<｜hy_start:opensource｜>user<｜hy_middle:opensource｜>q2<｜hy_end:opensource｜>"
            "<｜hy_start:opensource｜>assistant<｜hy_middle:opensource｜>"
            "<think:opensource></think:opensource>",
        )

    def test_reasoning_effort_variants_and_errors(self):
        with self.assertRaisesRegex(ValueError, "should be no_think/high$"):
            render_hy4_flash([{"role": "user", "content": "q"}], reasoning_effort="max")
        with self.assertRaisesRegex(ValueError, "None, should be no_think/high$"):
            render_hy4_flash([{"role": "user", "content": "q"}], reasoning_effort=None)
        prompt_max = render_hy4_flash_max(
            [{"role": "user", "content": "q"}], reasoning_effort="max"
        )
        self.assertIn("reasoning_effort:max", prompt_max)
        with self.assertRaisesRegex(ValueError, "should be no_think/high/max$"):
            render_hy4_flash_max(
                [{"role": "user", "content": "q"}], reasoning_effort="low"
            )

    def test_tool_calls_clustering_and_reordering(self):
        tools = [
            {
                "type": "function",
                "function": {
                    "name": "read_file",
                    "description": "Read",
                    "strict": True,
                    "parameters": {"type": "object"},
                },
            },
            {"type": "function", "function": {"name": "hidden", "defer_loading": True}},
        ]
        messages = [
            {"role": "user", "content": "read both"},
            {
                "role": "assistant",
                "reasoning": "plan",
                "content": "",
                "tool_calls": [
                    {"id": "c1", "function": {"name": "read_file", "arguments": {"path": "a.py", "n": 2}}},
                    {"id": "c2", "function": {"name": "read_file", "arguments": {"path": "b.py"}}},
                ],
            },
            {"role": "tool", "tool_call_id": "c2", "content": "B"},
            {"role": "tool", "tool_call_id": "c1", "content": "A"},
        ]
        prompt = render_hy4_flash(messages, tools=tools, add_generation_prompt=True)
        self.assertIn('"name": "read_file"', prompt)
        self.assertNotIn("hidden", prompt)
        self.assertNotIn("strict", prompt)
        self.assertIn("<think:opensource>plan</think:opensource>", prompt)
        self.assertIn(
            "<｜hy_start:opensource｜>tool<｜hy_middle:opensource｜>"
            "<tool_response:opensource>A</tool_response:opensource>"
            "<tool_response:opensource>B</tool_response:opensource>"
            "<｜hy_end:opensource｜>",
            prompt,
        )

    def test_segments_keep_control_tokens_standalone(self):
        segs = render_hy4_flash_segments(
            [{"role": "user", "content": "hello"}], add_generation_prompt=True
        )
        self.assertIn("<｜hy_start:opensource｜>", segs)
        self.assertIn("<｜hy_middle:opensource｜>", segs)
        self.assertIn("<｜hy_end:opensource｜>", segs)
        self.assertIn("<think:opensource>", segs)
        self.assertEqual("".join(segs), render_hy4_flash([{"role": "user", "content": "hello"}], add_generation_prompt=True))

    def test_selection_and_template_manager(self):
        tmpl_std = _hy4_like_template(allow_max=False)
        tmpl_max = _hy4_like_template(allow_max=True)
        self.assertTrue(is_hy4_flash_template(tmpl_std))
        self.assertTrue(is_hy4_flash_template(tmpl_max))
        self.assertFalse(is_hy4_flash_template("custom template"))

        cfg = SimpleNamespace(architectures=["HYV4FlashForConditionalGeneration"])
        self.assertIs(resolve_python_chat_template(cfg, tmpl_std), HY4_FLASH)
        self.assertIs(resolve_python_chat_template(cfg, tmpl_max), HY4_FLASH_MAX)
        self.assertIsNone(
            resolve_python_chat_template(SimpleNamespace(architectures=["LlamaForCausalLM"]), tmpl_std)
        )
        self.assertIs(get_python_chat_template("hy4-flash"), HY4_FLASH)
        self.assertIs(get_python_chat_template("hy4-flash-max"), HY4_FLASH_MAX)

        tm = SimpleNamespace(
            tokenizer=_tiny_tokenizer(tmpl_std),
            processor=None,
            model_config=SimpleNamespace(hf_config=cfg),
        )
        mgr = TemplateManager()
        mgr.load_chat_template(tm, None, "tencent/Hy4-flash")
        self.assertIs(mgr.python_chat_template, HY4_FLASH)
        self.assertEqual(mgr.suggested_reasoning_parser, "hunyuan")
        self.assertEqual(mgr.suggested_tool_call_parser, "hunyuan")
        self.assertTrue(mgr.jinja_template_may_reorder_tool_results)
        segs = render_chat_segments(
            tm.tokenizer,
            HY4_FLASH,
            [{"role": "user", "content": "hi"}],
            add_generation_prompt=True,
        )
        self.assertIsNotNone(segs)
        self.assertEqual("".join(segs), render_hy4_flash([{"role": "user", "content": "hi"}], add_generation_prompt=True))

    def test_text_only_vlm_turn_skips_wasted_decode_while_image_turn_decodes(self):
        from unittest.mock import MagicMock

        from sglang.srt.entrypoints.openai.protocol import ChatCompletionRequest
        from sglang.srt.entrypoints.openai.serving_chat import OpenAIServingChat
        from sglang.srt.runtime_context import publish, reset_context
        from sglang.srt.server_args import ServerArgs

        reset_context()
        self.addCleanup(reset_context)
        publish(ServerArgs(model_path="dummy", default_chat_template_kwargs=None), role="tokenizer")

        tok = _tiny_tokenizer(_hy4_like_template(allow_max=False))
        server_args = SimpleNamespace(
            model_path="hy4",
            revision=None,
            chat_template=None,
            reasoning_parser="hunyuan",
            tool_call_parser="hunyuan",
            enable_cache_report=False,
            stream_response_default_include_usage=False,
            default_chat_template_kwargs=None,
            return_input_ids=False,
            return_output_ids=False,
            incremental_streaming_output=False,
            grammar_backend="xgrammar",
            enable_trace=False,
            disable_radix_cache=False,
        )
        tm = SimpleNamespace(
            tokenizer=tok,
            processor=None,
            mm_processor=None,
            served_model_name="hy4",
            model_path="hy4",
            server_args=server_args,
            config_value=lambda name: getattr(server_args, name, None),
            request_logger=SimpleNamespace(log_requests=False, log_requests_level=0),
            model_config=SimpleNamespace(
                is_multimodal=True,
                vocab_size=32000,
                get_default_sampling_params=lambda: {},
                hf_config=SimpleNamespace(
                    architectures=["HYV4FlashForConditionalGeneration"],
                    model_type="hy_v4_flash",
                    to_dict=lambda: {},
                ),
            ),
        )
        mgr = TemplateManager()
        mgr.load_chat_template(tm, None, "tencent/Hy4-flash")
        chat = OpenAIServingChat(tm, mgr)
        tok.decode = MagicMock(return_value="decoded-prompt")

        text_req = ChatCompletionRequest(
            model="hy4", messages=[{"role": "user", "content": "hello"}]
        )
        res_text = chat._apply_jinja_template(text_req, None, is_multimodal=True)
        self.assertTrue(res_text.prompt_ids)
        self.assertEqual(res_text.prompt, "")
        tok.decode.assert_not_called()
        self.assertEqual(len(chat._chat_template_cache), 0)

        img_req = ChatCompletionRequest(
            model="hy4",
            messages=[
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "look"},
                        {"type": "image_url", "image_url": {"url": "http://example/a.png"}},
                    ],
                }
            ],
        )
        res_img = chat._apply_jinja_template(img_req, None, is_multimodal=True)
        self.assertEqual(res_img.prompt, "decoded-prompt")
        tok.decode.assert_called_once()
        self.assertEqual(len(chat._chat_template_cache), 1)


if __name__ == "__main__":
    unittest.main()
