"""Python version of the Hy4-Flash chat template.

Byte-identical to the checkpoint's ``chat_template.jinja`` (supporting both the
``['no_think', 'high']`` and ``['max', 'high', 'no_think']`` reasoning-effort
variants), while eliminating Jinja's O(N^2) ``merge_tool_responses`` list
concatenation and emitting standalone control-token segments for
``encode_prompt_segments`` caching.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from typing import Any, Optional

_UNDEFINED = object()

_HYTK = ":opensource"
_HY_START = f"<｜hy_start{_HYTK}｜>"
_HY_MIDDLE = f"<｜hy_middle{_HYTK}｜>"
_HY_END = f"<｜hy_end{_HYTK}｜>"
_IMAGE_START = f"<｜hy_image▁start{_HYTK}｜>"
_IMAGE_PAD = f"<｜hy_image▁pad{_HYTK}｜>"
_IMAGE_END = f"<｜hy_image▁end{_HYTK}｜>"
_VIDEO_START = f"<｜hy_video▁start{_HYTK}｜>"
_VIDEO_PAD = f"<｜hy_video▁pad{_HYTK}｜>"
_VIDEO_END = f"<｜hy_video▁end{_HYTK}｜>"
_THINK_BEGIN = f"<think{_HYTK}>"
_THINK_END = f"</think{_HYTK}>"
_TOOLCALLS_BEGIN = f"<tool_calls{_HYTK}>"
_TOOLCALLS_END = f"</tool_calls{_HYTK}>"
_TOOLCALL_BEGIN = f"<tool_call{_HYTK}>"
_TOOLCALL_END = f"</tool_call{_HYTK}>"
_ARGKEY_BEGIN = f"<arg_key{_HYTK}>"
_ARGKEY_END = f"</arg_key{_HYTK}>"
_ARGVALUE_BEGIN = f"<arg_value{_HYTK}>"
_ARGVALUE_END = f"</arg_value{_HYTK}>"
_TOOLRESPONSE_BEGIN = f"<tool_response{_HYTK}>"
_TOOLRESPONSE_END = f"</tool_response{_HYTK}>"
_REASONING_MODE = f"<｜reasoning_mode{_HYTK}｜>"

_IMAGE_PART_TYPES = ("image", "image_url")
_VIDEO_PART_TYPES = ("video", "video_url")

_TOOLS_HEADER = (
    "# Tools\n\n"
    "You may call one or more functions to assist with the user query.\n\n"
    "You are provided with function signatures within <tools></tools> XML tags:\n"
    "<tools>\n"
)
_TOOLS_FOOTER_SEGMENTS = (
    "\n</tools>\n\nFor function call returns, you should first print ",
    _TOOLCALLS_BEGIN,
    "\nFor each function call, you should return object like:\n",
    _TOOLCALL_BEGIN,
    "{function-name}",
    _ARGKEY_BEGIN,
    "{arg-key-1}",
    _ARGKEY_END,
    _ARGVALUE_BEGIN,
    "{arg-value-1}",
    _ARGVALUE_END,
    _ARGKEY_BEGIN,
    "{arg-key-2}",
    _ARGKEY_END,
    _ARGVALUE_BEGIN,
    "{arg-value-2}",
    _ARGVALUE_END,
    "...",
    _TOOLCALL_END,
    "\nAt the end of function call returns, you should print ",
    _TOOLCALLS_END,
)


def _get(obj: Any, key: str, default: Any = _UNDEFINED) -> Any:
    """``obj.key`` / ``obj['key']`` in Jinja: mapping item or attribute."""
    if isinstance(obj, Mapping):
        return obj[key] if key in obj else default
    return getattr(obj, key, default)


def _string(value: Any) -> str:
    """``{{ value }}`` / ``value | string`` in Jinja."""
    return "" if value is _UNDEFINED else str(value)


def _is_iterable(value: Any) -> bool:
    try:
        iter(value)
    except TypeError:
        return False
    return True


def _unwrap_tool(tool: Any) -> Any:
    if isinstance(tool, Mapping) and "function" in tool:
        return tool["function"]
    return tool


def _tool_to_json(tool: Any) -> str:
    if not isinstance(tool, Mapping):
        raise ValueError(f"Each tool must be a JSON object, got {type(tool).__name__}.")
    fields = [
        f'"{key!s}": {json.dumps(value, ensure_ascii=False)}'
        for key, value in tool.items()
        if key != "defer_loading" and key != "strict"
    ]
    return "{" + ", ".join(fields) + "}"


def _render_content_parts(
    content: Any,
    state: dict[str, Any],
    *,
    do_vision_count: bool = True,
    is_system_content: bool = False,
) -> list[str]:
    if isinstance(content, str):
        return [content] if content else []
    if content is None or content is _UNDEFINED:
        return []
    if _is_iterable(content) and not isinstance(content, Mapping):
        out: list[str] = []
        for item in content:
            if isinstance(item, Mapping):
                item_type = _get(item, "type")
                if item_type == "text":
                    text = _string(_get(item, "text"))
                    if text:
                        out.append(text)
                elif (
                    "image" in item
                    or "image_url" in item
                    or item_type in _IMAGE_PART_TYPES
                ):
                    if is_system_content:
                        raise ValueError("System message cannot contain images.")
                    if do_vision_count:
                        state["image_count"] += 1
                    if state["add_vision_id"]:
                        out.append(f"Picture {state['image_count']}: ")
                    out.extend((_IMAGE_START, _IMAGE_PAD, _IMAGE_END))
                elif (
                    "video" in item
                    or "video_url" in item
                    or item_type in _VIDEO_PART_TYPES
                ):
                    if is_system_content:
                        raise ValueError("System message cannot contain videos.")
                    if do_vision_count:
                        state["video_count"] += 1
                    if state["add_vision_id"]:
                        out.append(f"Video {state['video_count']}: ")
                    out.extend((_VIDEO_START, _VIDEO_PAD, _VIDEO_END))
                else:
                    out.append(_string(item))
            elif isinstance(item, str):
                if item:
                    out.append(item)
            else:
                out.append(_string(item))
        return out
    rendered = _string(content)
    return [rendered] if rendered else []


def _render_tools_prompt_parts(tools: list[Any]) -> list[str]:
    tool_jsons: list[str] = []
    for tool in tools:
        t = _unwrap_tool(tool)
        defer_loading = _get(t, "defer_loading")
        if defer_loading is _UNDEFINED or not defer_loading:
            tool_jsons.append(_tool_to_json(t))
    out: list[str] = [_TOOLS_HEADER]
    if tool_jsons:
        out.append("\n".join(tool_jsons))
    out.extend(_TOOLS_FOOTER_SEGMENTS)
    return out


def _render_tool_response_parts(message: Any, state: dict[str, Any]) -> list[str]:
    content = _get(message, "content")
    out: list[str] = [_TOOLRESPONSE_BEGIN]
    if isinstance(content, str):
        if content:
            out.append(content)
    elif (
        content is not _UNDEFINED
        and _is_iterable(content)
        and not isinstance(content, Mapping)
    ):
        tools_open = False
        for item in content:
            is_search_output = (
                isinstance(item, Mapping)
                and _get(item, "type") == "tool_search_output"
            )
            if is_search_output and not tools_open:
                out.append("<tools>\n")
                tools_open = True
            elif not is_search_output and tools_open:
                out.append("</tools>")
                tools_open = False
            if is_search_output:
                item_tools = _get(item, "tools")
                if item_tools is not _UNDEFINED and _is_iterable(item_tools):
                    for tool in item_tools:
                        out.append(_tool_to_json(_unwrap_tool(tool)) + "\n")
            elif isinstance(item, Mapping) and _get(item, "output") is not _UNDEFINED:
                out.extend(_render_content_parts(_get(item, "output"), state))
            else:
                out.extend(_render_content_parts([item], state))
        if tools_open:
            out.append("</tools>")
    else:
        out.extend(_render_content_parts(content, state))
    out.append(_TOOLRESPONSE_END)
    return out


def _merge_tool_responses(messages: list[Any]) -> list[Any]:
    merged: list[Any] = []
    cluster: list[Any] = []
    for message in messages:
        if _get(message, "role") == "tool":
            cluster.append(message)
        else:
            if cluster:
                merged.append({"role": "tool", "content": cluster})
                cluster = []
            merged.append(message)
    if cluster:
        merged.append({"role": "tool", "content": cluster})
    return merged


def _render_tool_responses_parts(
    tool_messages: list[Any],
    tool_call_ids: list[Any],
    state: dict[str, Any],
) -> list[str]:
    ordered: list[Any] = []
    matched = True
    if tool_call_ids and len(tool_call_ids) == len(tool_messages):
        for tool_call_id in tool_call_ids:
            count = 0
            hit_msg = None
            for tool_message in tool_messages:
                tid = _get(tool_message, "tool_call_id")
                message_id = tid if tid is not _UNDEFINED else _get(tool_message, "id")
                if message_id is not _UNDEFINED and message_id == tool_call_id:
                    count += 1
                    hit_msg = tool_message
            if count == 1:
                ordered.append(hit_msg)
            else:
                matched = False
    else:
        matched = False

    out: list[str] = []
    for tool_message in ordered if matched else tool_messages:
        out.extend(_render_tool_response_parts(tool_message, state))
    return out


def _render(
    messages: list[Any],
    *,
    tools: Optional[list[Any]],
    add_generation_prompt: Any,
    preserved_thinking: Any,
    reasoning_effort: Any,
    fallback_strategy: Any,
    raw_last_assistant: Any,
    add_vision_id: Any,
    allowed_efforts: tuple[str, ...],
    effort_label: str,
) -> list[str]:
    if add_generation_prompt is _UNDEFINED:
        add_generation_prompt = False
    if preserved_thinking is _UNDEFINED:
        preserved_thinking = bool(tools)
    if reasoning_effort is _UNDEFINED:
        reasoning_effort = "high"
    elif reasoning_effort not in allowed_efforts:
        if reasoning_effort is None:
            raise ValueError(f"reasoning_effort error : None, should be {effort_label}")
        raise ValueError(
            "reasoning_effort error : "
            + reasoning_effort
            + f", should be {effort_label}"
        )

    is_retry = fallback_strategy == "reasoning_toolcall_retry"
    if is_retry:
        reasoning_effort = "high"
        add_generation_prompt = False
    if raw_last_assistant is _UNDEFINED:
        raw_last_assistant = False
    if add_vision_id is _UNDEFINED:
        add_vision_id = False

    state = {"image_count": 0, "video_count": 0, "add_vision_id": bool(add_vision_id)}
    normed_messages = _merge_tool_responses(messages)

    has_leading_system = bool(
        normed_messages and _get(normed_messages[0], "role") == "system"
    )
    last_user_index = -1
    for idx, msg in enumerate(normed_messages):
        if _get(msg, "role") == "user":
            last_user_index = idx

    parts: list[str] = []
    if not has_leading_system:
        parts.extend((_HY_START, "system", _HY_MIDDLE))
        if tools:
            parts.extend(_render_tools_prompt_parts(tools))
        parts.extend((_REASONING_MODE, f"reasoning_effort:{reasoning_effort}", _HY_END))

    last_is_assistant = False
    prev_tool_call_ids: list[Any] = []
    n_messages = len(normed_messages)

    for idx, message in enumerate(normed_messages):
        is_last = idx == n_messages - 1
        role = _get(message, "role")
        has_tool_calls = False

        if role == "system":
            parts.extend((_HY_START, "system", _HY_MIDDLE))
            if idx == 0:
                if tools:
                    parts.extend(_render_tools_prompt_parts(tools))
                content_parts = _render_content_parts(_get(message, "content"), state)
                if tools and content_parts:
                    parts.append("\n\n")
                parts.extend(content_parts)
                parts.extend((_REASONING_MODE, f"reasoning_effort:{reasoning_effort}"))
            else:
                parts.extend(_render_content_parts(_get(message, "content"), state))
            parts.append(_HY_END)
        elif role == "user":
            parts.extend((_HY_START, "user", _HY_MIDDLE))
            parts.extend(_render_content_parts(_get(message, "content"), state))
            parts.append(_HY_END)
        elif role == "assistant":
            content_body_parts = _render_content_parts(_get(message, "content"), state)
            reasoning_val = _get(message, "reasoning")
            reasoning_content_val = _get(message, "reasoning_content")
            if isinstance(reasoning_val, str) and reasoning_val:
                reasoning_text = reasoning_val
            elif isinstance(reasoning_content_val, str) and reasoning_content_val:
                reasoning_text = reasoning_content_val
            else:
                reasoning_text = ""

            emit_reasoning = (
                reasoning_effort != "no_think"
                and (preserved_thinking or idx > last_user_index)
                and bool(reasoning_text)
            )

            parts.extend((_HY_START, "assistant", _HY_MIDDLE))
            tool_calls = _get(message, "tool_calls")
            has_tool_calls = tool_calls is not _UNDEFINED and bool(tool_calls)
            if has_tool_calls:
                ids: list[Any] = []
                complete = True
                for tool in tool_calls:
                    tid = _get(tool, "id")
                    if tid is _UNDEFINED or not tid:
                        tid = _get(tool, "tool_call_id")
                    if tid is not _UNDEFINED and tid:
                        ids.append(tid)
                    else:
                        complete = False
                prev_tool_call_ids = ids if complete else []

                parts.append(_THINK_BEGIN)
                if emit_reasoning:
                    parts.append(reasoning_text)
                parts.append(_THINK_END)
                parts.extend(content_body_parts)
                parts.append(_TOOLCALLS_BEGIN)
                for tool in tool_calls:
                    func = _unwrap_tool(tool)
                    arguments = _get(func, "arguments")
                    if not isinstance(arguments, Mapping):
                        raise ValueError(
                            "tool_call `arguments` must be a JSON object, got "
                            f"{type(arguments).__name__}."
                        )
                    parts.append(_TOOLCALL_BEGIN)
                    func_name = _string(_get(func, "name"))
                    if func_name:
                        parts.append(func_name)
                    for key, value in arguments.items():
                        parts.extend((_ARGKEY_BEGIN, str(key), _ARGKEY_END, _ARGVALUE_BEGIN))
                        if not isinstance(value, str):
                            value = json.dumps(value, ensure_ascii=False)
                        if value:
                            parts.append(value)
                        parts.append(_ARGVALUE_END)
                    parts.append(_TOOLCALL_END)
                parts.append(_TOOLCALLS_END)
            else:
                if is_last and raw_last_assistant:
                    parts.extend(content_body_parts)
                else:
                    parts.append(_THINK_BEGIN)
                    if emit_reasoning:
                        parts.append(reasoning_text)
                    parts.append(_THINK_END)
                    parts.extend(content_body_parts)

            if not (is_last and raw_last_assistant) and not (is_last and is_retry):
                parts.append(_HY_END)
        elif role == "tool":
            parts.extend((_HY_START, "tool", _HY_MIDDLE))
            parts.extend(
                _render_tool_responses_parts(
                    _get(message, "content"), prev_tool_call_ids, state
                )
            )
            parts.append(_HY_END)
        else:
            parts.extend((_HY_START, _string(role), _HY_MIDDLE))
            parts.extend(_render_content_parts(_get(message, "content"), state))
            parts.append(_HY_END)

        if role != "assistant" or not has_tool_calls:
            prev_tool_call_ids = []
        if is_last and role == "assistant":
            last_is_assistant = True

    if add_generation_prompt and not last_is_assistant:
        if reasoning_effort == "no_think":
            parts.extend((_HY_START, "assistant", _HY_MIDDLE, _THINK_BEGIN, _THINK_END))
        else:
            parts.extend((_HY_START, "assistant", _HY_MIDDLE, _THINK_BEGIN))

    return parts


def render_hy4_flash_segments(
    messages: list[Any],
    *,
    tools: Optional[list[Any]] = None,
    add_generation_prompt: Any = _UNDEFINED,
    preserved_thinking: Any = _UNDEFINED,
    reasoning_effort: Any = _UNDEFINED,
    fallback_strategy: Any = _UNDEFINED,
    raw_last_assistant: Any = _UNDEFINED,
    add_vision_id: Any = _UNDEFINED,
    **_unused: Any,
) -> list[str]:
    return _render(
        messages,
        tools=tools,
        add_generation_prompt=add_generation_prompt,
        preserved_thinking=preserved_thinking,
        reasoning_effort=reasoning_effort,
        fallback_strategy=fallback_strategy,
        raw_last_assistant=raw_last_assistant,
        add_vision_id=add_vision_id,
        allowed_efforts=("no_think", "high"),
        effort_label="no_think/high",
    )


def render_hy4_flash_max_segments(
    messages: list[Any],
    *,
    tools: Optional[list[Any]] = None,
    add_generation_prompt: Any = _UNDEFINED,
    preserved_thinking: Any = _UNDEFINED,
    reasoning_effort: Any = _UNDEFINED,
    fallback_strategy: Any = _UNDEFINED,
    raw_last_assistant: Any = _UNDEFINED,
    add_vision_id: Any = _UNDEFINED,
    **_unused: Any,
) -> list[str]:
    return _render(
        messages,
        tools=tools,
        add_generation_prompt=add_generation_prompt,
        preserved_thinking=preserved_thinking,
        reasoning_effort=reasoning_effort,
        fallback_strategy=fallback_strategy,
        raw_last_assistant=raw_last_assistant,
        add_vision_id=add_vision_id,
        allowed_efforts=("max", "high", "no_think"),
        effort_label="no_think/high/max",
    )


def render_hy4_flash(messages: list[Any], **kwargs: Any) -> str:
    return "".join(render_hy4_flash_segments(messages, **kwargs))


def render_hy4_flash_max(messages: list[Any], **kwargs: Any) -> str:
    return "".join(render_hy4_flash_max_segments(messages, **kwargs))
