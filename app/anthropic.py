from copy import deepcopy
import fnmatch
import json
import math
import re
import secrets
from typing import Any


_ANTHROPIC_FAMILY_ALIASES = ("opus", "sonnet", "haiku", "fable")
_ANTHROPIC_FAMILY_RE = {
    name: re.compile(rf"(?<![a-z0-9]){name}(?![a-z0-9])")
    for name in _ANTHROPIC_FAMILY_ALIASES
}


def match_anthropic_model(model: str, model_map: dict[str, str] | None = None) -> str | None:
    """Match an Anthropic model name against model_map using 4-level priority:
    1. Exact match (case-sensitive, then case-insensitive)
    2. Glob pattern match ('*'/'?', sorted by literal specificity descending)
    3. Claude family alias shorthand ('opus', 'sonnet', 'haiku', 'fable' word boundary)
    4. Catch-all '*'
    """
    if not isinstance(model, str):
        return None
    cleaned = model.strip()
    if not cleaned or not model_map:
        return None

    # 1. Exact match
    if cleaned in model_map:
        return model_map[cleaned]

    lowered = cleaned.lower()
    for key, target in model_map.items():
        if key.lower() == lowered:
            return target

    # 2. Glob pattern match (excluding catch-all '*')
    glob_matches: list[tuple[str, str]] = [
        (key, target)
        for key, target in model_map.items()
        if key != "*"
        and ("*" in key or "?" in key)
        and fnmatch.fnmatchcase(lowered, key.lower())
    ]
    if glob_matches:
        glob_matches.sort(
            key=lambda item: (
                -len(item[0].replace("*", "").replace("?", "")),
                -len(item[0]),
            )
        )
        return glob_matches[0][1]

    # 3. Claude family alias shorthand
    for key, target in model_map.items():
        family_re = _ANTHROPIC_FAMILY_RE.get(key.lower())
        if family_re is not None and family_re.search(lowered):
            return target

    # 4. Catch-all '*'
    if "*" in model_map:
        return model_map["*"]

    return None


def resolve_anthropic_model(model: str, model_map: dict[str, str] | None = None) -> str:
    """Resolve an Anthropic model name to an upstream model via optional model_map."""
    if not isinstance(model, str):
        return ""
    cleaned = model.strip()
    matched = match_anthropic_model(cleaned, model_map)
    return matched if matched is not None else cleaned


def _default_anthropic_error_type(status_code: int) -> str:
    if status_code == 400:
        return "invalid_request_error"
    if status_code == 401:
        return "authentication_error"
    if status_code == 403:
        return "permission_error"
    if status_code == 404:
        return "not_found_error"
    if status_code == 413:
        return "request_too_large"
    if status_code == 429:
        return "rate_limit_error"
    if status_code == 529:
        return "overloaded_error"
    if status_code >= 500:
        return "api_error"
    return "invalid_request_error"


def build_anthropic_error_payload(status_code: int, detail: Any) -> dict:
    """Normalize FastAPI/upstream error details into standard Anthropic error JSON."""
    message = None
    error_type = _default_anthropic_error_type(status_code)

    parsed = detail
    if isinstance(detail, str):
        try:
            parsed = json.loads(detail)
        except json.JSONDecodeError:
            parsed = detail

    err_obj = None
    if isinstance(parsed, list) and parsed and isinstance(parsed[0], dict):
        err_obj = parsed[0].get("error") if isinstance(parsed[0].get("error"), dict) else parsed[0]
    elif isinstance(parsed, dict):
        err_obj = parsed.get("error") if isinstance(parsed.get("error"), dict) else parsed

    if isinstance(err_obj, dict):
        if isinstance(err_obj.get("message"), str) and err_obj["message"]:
            message = err_obj["message"]
        raw_type = err_obj.get("type")
        if isinstance(raw_type, str) and raw_type in {
            "invalid_request_error",
            "authentication_error",
            "permission_error",
            "not_found_error",
            "request_too_large",
            "rate_limit_error",
            "api_error",
            "overloaded_error",
        }:
            error_type = raw_type

    if not message:
        if isinstance(detail, str):
            message = detail if detail.strip() else f"HTTP {status_code} error"
        else:
            message = json.dumps(detail, ensure_ascii=False)

    return {
        "type": "error",
        "error": {
            "type": error_type,
            "message": message,
        },
    }


def _extract_system_text(system: Any) -> str:
    if isinstance(system, str):
        return system
    if isinstance(system, list):
        parts: list[str] = []
        for item in system:
            if isinstance(item, str) and item:
                parts.append(item)
            elif isinstance(item, dict):
                if item.get("type") == "text" and isinstance(item.get("text"), str):
                    parts.append(item["text"])
                elif isinstance(item.get("text"), str):
                    parts.append(item["text"])
        return "\n\n".join(parts)
    return ""


def _flatten_tool_result_content(content: Any, is_error: bool = False) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict):
                btype = block.get("type")
                if btype == "text" and isinstance(block.get("text"), str):
                    parts.append(block["text"])
                elif btype == "image":
                    parts.append("[image]")
                elif btype == "document":
                    source = block.get("source")
                    if isinstance(source, dict) and source.get("type") == "text" and isinstance(source.get("data"), str):
                        parts.append(source["data"])
                    else:
                        parts.append("[document]")
                else:
                    parts.append(json.dumps(block, ensure_ascii=False))
        text = "\n".join(parts)
        if not text and is_error:
            return "[tool execution error]"
        return text
    if content is None:
        return "[tool execution error]" if is_error else ""
    return json.dumps(content, ensure_ascii=False)


def _convert_image_block(block: dict) -> dict | None:
    source = block.get("source")
    if not isinstance(source, dict):
        return None
    source_type = source.get("type")
    if source_type == "base64":
        media_type = source.get("media_type") or "image/png"
        data = source.get("data") or ""
        return {
            "type": "image_url",
            "image_url": {"url": f"data:{media_type};base64,{data}"},
        }
    if source_type == "url" and isinstance(source.get("url"), str):
        return {
            "type": "image_url",
            "image_url": {"url": source["url"]},
        }
    return None


def _clean_json_schema(schema: Any) -> Any:
    """Recursively strip non-standard JSON Schema keys (e.g. $schema) for broad upstream compatibility."""
    if isinstance(schema, dict):
        cleaned = {}
        for k, v in schema.items():
            if k == "$schema":
                continue
            cleaned[k] = _clean_json_schema(v)
        return cleaned
    if isinstance(schema, list):
        return [_clean_json_schema(item) for item in schema]
    return schema


def _convert_tools(anthropic_tools: Any) -> list[dict]:
    if not isinstance(anthropic_tools, list):
        return []
    openai_tools: list[dict] = []
    for tool in anthropic_tools:
        if not isinstance(tool, dict):
            continue
        name = tool.get("name")
        if not isinstance(name, str) or not name.strip():
            continue
        # Skip Anthropic server-side built-in tools without an input_schema
        tool_type = tool.get("type")
        if "input_schema" not in tool and tool_type not in (None, "custom"):
            continue
        raw_schema = tool.get("input_schema")
        if isinstance(raw_schema, dict):
            parameters = _clean_json_schema(deepcopy(raw_schema))
            if "type" not in parameters:
                parameters["type"] = "object"
        else:
            parameters = {"type": "object", "properties": {}}
        func_def: dict[str, Any] = {
            "name": name,
            "parameters": parameters,
        }
        description = tool.get("description")
        if isinstance(description, str) and description:
            func_def["description"] = description
        openai_tools.append({"type": "function", "function": func_def})
    return openai_tools


def _convert_tool_choice(tool_choice: Any) -> tuple[Any, bool | None]:
    """Return (openai_tool_choice, parallel_tool_calls_override)."""
    if not isinstance(tool_choice, dict):
        return None, None
    tc_type = tool_choice.get("type")
    disable_parallel = tool_choice.get("disable_parallel_tool_use")
    parallel_override = False if disable_parallel is True else None

    if tc_type == "auto":
        return "auto", parallel_override
    if tc_type == "any":
        return "required", parallel_override
    if tc_type == "none":
        return "none", parallel_override
    if tc_type == "tool" and isinstance(tool_choice.get("name"), str) and tool_choice["name"]:
        return {"type": "function", "function": {"name": tool_choice["name"]}}, parallel_override
    return None, parallel_override


def _convert_thinking_to_reasoning_effort(thinking: Any, output_config: Any = None) -> str | None:
    if not isinstance(thinking, dict):
        return None
    t_type = thinking.get("type")
    if t_type == "enabled":
        budget = thinking.get("budget_tokens")
        if isinstance(budget, int) and not isinstance(budget, bool):
            if budget <= 2048:
                return "low"
            if budget <= 10000:
                return "medium"
            return "high"
        return "medium"
    if t_type == "adaptive":
        if isinstance(output_config, dict):
            raw_effort = output_config.get("effort")
            if isinstance(raw_effort, str):
                effort = raw_effort.strip().lower()
                if effort in {"low", "medium", "high"}:
                    return effort
                if effort == "max":
                    return "high"
        return "medium"
    return None


def anthropic_to_openai_request(
    body: dict,
    model_map: dict[str, str] | None = None,
) -> tuple[dict, str]:
    """
    Convert an Anthropic `/v1/messages` request body into an OpenAI `/v1/chat/completions` body.

    Returns `(openai_body, requested_model)`.
    """
    requested_model = str(body.get("model") or "").strip()
    upstream_model = resolve_anthropic_model(requested_model, model_map)

    openai_messages: list[dict[str, Any]] = []

    system_text = _extract_system_text(body.get("system"))
    if system_text:
        openai_messages.append({"role": "system", "content": system_text})

    for msg in body.get("messages") or []:
        if not isinstance(msg, dict):
            continue
        role = msg.get("role")
        content = msg.get("content")

        if role == "user":
            if isinstance(content, str):
                openai_messages.append({"role": "user", "content": content})
                continue
            if not isinstance(content, list):
                openai_messages.append({"role": "user", "content": "" if content is None else str(content)})
                continue

            tool_messages: list[dict[str, Any]] = []
            user_parts: list[dict[str, Any]] = []
            has_non_text = False

            for block in content:
                if isinstance(block, str):
                    user_parts.append({"type": "text", "text": block})
                    continue
                if not isinstance(block, dict):
                    continue
                btype = block.get("type")
                if btype == "tool_result":
                    tool_use_id = block.get("tool_use_id") or ""
                    result_text = _flatten_tool_result_content(
                        block.get("content"),
                        is_error=bool(block.get("is_error")),
                    )
                    tool_messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": str(tool_use_id),
                            "content": result_text,
                        }
                    )
                elif btype == "text":
                    text_val = block.get("text")
                    if isinstance(text_val, str):
                        user_parts.append({"type": "text", "text": text_val})
                elif btype == "image":
                    img_part = _convert_image_block(block)
                    if img_part is not None:
                        has_non_text = True
                        user_parts.append(img_part)
                elif btype == "document":
                    source = block.get("source")
                    if isinstance(source, dict) and source.get("type") == "text" and isinstance(source.get("data"), str):
                        user_parts.append({"type": "text", "text": source["data"]})

            openai_messages.extend(tool_messages)

            if user_parts:
                if not has_non_text:
                    joined = "\n".join(p["text"] for p in user_parts if p.get("type") == "text")
                    openai_messages.append({"role": "user", "content": joined})
                else:
                    openai_messages.append({"role": "user", "content": user_parts})
            elif not tool_messages:
                openai_messages.append({"role": "user", "content": ""})

        elif role == "assistant":
            if isinstance(content, str):
                openai_messages.append({"role": "assistant", "content": content})
                continue
            if not isinstance(content, list):
                openai_messages.append({"role": "assistant", "content": "" if content is None else str(content)})
                continue

            text_chunks: list[str] = []
            tool_calls: list[dict[str, Any]] = []

            for block in content:
                if isinstance(block, str):
                    text_chunks.append(block)
                    continue
                if not isinstance(block, dict):
                    continue
                btype = block.get("type")
                if btype == "text":
                    text_val = block.get("text")
                    if isinstance(text_val, str):
                        text_chunks.append(text_val)
                elif btype == "tool_use":
                    tc_id = block.get("id")
                    if not isinstance(tc_id, str) or not tc_id:
                        tc_id = f"toolu_{secrets.token_hex(12)}"
                    tc_name = str(block.get("name") or "")
                    raw_input = block.get("input", {})
                    if isinstance(raw_input, str):
                        args_str = raw_input
                    else:
                        args_str = json.dumps(raw_input if raw_input is not None else {}, ensure_ascii=False)
                    tool_calls.append(
                        {
                            "id": tc_id,
                            "type": "function",
                            "function": {
                                "name": tc_name,
                                "arguments": args_str,
                            },
                        }
                    )
                # thinking / redacted_thinking blocks are intentionally omitted from outbound OpenAI messages

            joined_text = "".join(text_chunks)
            assistant_msg: dict[str, Any] = {"role": "assistant"}
            if tool_calls:
                assistant_msg["content"] = joined_text if joined_text else None
                assistant_msg["tool_calls"] = tool_calls
            else:
                assistant_msg["content"] = joined_text
            openai_messages.append(assistant_msg)

    openai_body: dict[str, Any] = {
        "model": upstream_model,
        "messages": openai_messages,
    }

    if isinstance(body.get("max_tokens"), int) and not isinstance(body.get("max_tokens"), bool):
        openai_body["max_tokens"] = body["max_tokens"]

    if body.get("temperature") is not None:
        openai_body["temperature"] = body["temperature"]

    if body.get("top_p") is not None:
        openai_body["top_p"] = body["top_p"]

    stop_sequences = body.get("stop_sequences")
    if isinstance(stop_sequences, list) and stop_sequences:
        openai_body["stop"] = stop_sequences

    is_stream = bool(body.get("stream", False))
    openai_body["stream"] = is_stream
    if is_stream:
        openai_body["stream_options"] = {"include_usage": True}

    openai_tools = _convert_tools(body.get("tools"))
    if openai_tools:
        openai_body["tools"] = openai_tools
        converted_tc, parallel_override = _convert_tool_choice(body.get("tool_choice"))
        if converted_tc is not None:
            openai_body["tool_choice"] = converted_tc
        if parallel_override is not None:
            openai_body["parallel_tool_calls"] = parallel_override

    reasoning_effort = _convert_thinking_to_reasoning_effort(
        body.get("thinking"),
        body.get("output_config"),
    )
    if reasoning_effort is not None:
        openai_body["reasoning_effort"] = reasoning_effort

    return openai_body, requested_model or upstream_model


def map_openai_finish_reason(finish_reason: str | None, has_tool_use: bool = False) -> str:
    if has_tool_use and finish_reason in (None, "", "stop", "tool_calls", "function_call"):
        return "tool_use"
    if finish_reason in ("tool_calls", "function_call"):
        return "tool_use"
    if finish_reason == "length":
        return "max_tokens"
    if finish_reason == "stop":
        return "end_turn"
    if finish_reason == "content_filter":
        return "end_turn"
    return "end_turn"


def _normalize_message_id(raw_id: Any) -> str:
    if isinstance(raw_id, str) and raw_id.strip():
        cleaned = raw_id.strip()
        if cleaned.startswith("msg_"):
            return cleaned
        if cleaned.startswith("chatcmpl-"):
            return f"msg_{cleaned[len('chatcmpl-'):]}"
        return f"msg_{cleaned}"
    return f"msg_{secrets.token_hex(12)}"


def _extract_anthropic_usage(usage: Any) -> dict[str, int]:
    if not isinstance(usage, dict):
        return {"input_tokens": 0, "output_tokens": 0}

    prompt_tokens = usage.get("prompt_tokens")
    completion_tokens = usage.get("completion_tokens")
    in_tokens = prompt_tokens if isinstance(prompt_tokens, int) and not isinstance(prompt_tokens, bool) else 0
    out_tokens = completion_tokens if isinstance(completion_tokens, int) and not isinstance(completion_tokens, bool) else 0

    result: dict[str, int] = {
        "input_tokens": max(0, in_tokens),
        "output_tokens": max(0, out_tokens),
    }

    prompt_details = usage.get("prompt_tokens_details")
    if isinstance(prompt_details, dict):
        cached = prompt_details.get("cached_tokens")
        if isinstance(cached, int) and not isinstance(cached, bool) and cached > 0:
            result["cache_read_input_tokens"] = cached
            result["input_tokens"] = max(0, result["input_tokens"] - cached)

    return result


def _parse_tool_arguments(raw_args: Any) -> dict:
    if isinstance(raw_args, dict):
        return raw_args
    if not isinstance(raw_args, str) or not raw_args.strip():
        return {}
    try:
        parsed = json.loads(raw_args)
        if isinstance(parsed, dict):
            return parsed
        return {"value": parsed}
    except json.JSONDecodeError:
        return {"raw_arguments": raw_args}


def openai_to_anthropic_response(openai_resp: dict, requested_model: str) -> dict:
    """Convert a non-streaming OpenAI Chat Completion JSON response into an Anthropic Message."""
    choices = openai_resp.get("choices") or []
    choice = choices[0] if choices and isinstance(choices[0], dict) else {}
    message = choice.get("message") if isinstance(choice.get("message"), dict) else {}

    content_blocks: list[dict[str, Any]] = []

    reasoning = message.get("reasoning_content")
    if not isinstance(reasoning, str) or not reasoning:
        reasoning = message.get("reasoning")
    if isinstance(reasoning, str) and reasoning:
        content_blocks.append(
            {
                "type": "thinking",
                "thinking": reasoning,
                "signature": "",
            }
        )

    raw_content = message.get("content")
    if isinstance(raw_content, str) and raw_content:
        content_blocks.append({"type": "text", "text": raw_content})
    elif isinstance(raw_content, list):
        text_parts: list[str] = []
        for part in raw_content:
            if isinstance(part, str):
                text_parts.append(part)
            elif isinstance(part, dict) and isinstance(part.get("text"), str):
                text_parts.append(part["text"])
        joined = "".join(text_parts)
        if joined:
            content_blocks.append({"type": "text", "text": joined})

    has_tool_use = False
    tool_calls = message.get("tool_calls") or []
    if isinstance(tool_calls, list):
        for tc in tool_calls:
            if not isinstance(tc, dict):
                continue
            func = tc.get("function") if isinstance(tc.get("function"), dict) else {}
            tc_id = tc.get("id")
            if not isinstance(tc_id, str) or not tc_id:
                tc_id = f"toolu_{secrets.token_hex(12)}"
            tc_name = str(func.get("name") or "")
            parsed_input = _parse_tool_arguments(func.get("arguments"))
            content_blocks.append(
                {
                    "type": "tool_use",
                    "id": tc_id,
                    "name": tc_name,
                    "input": parsed_input,
                }
            )
            has_tool_use = True

    stop_reason = map_openai_finish_reason(choice.get("finish_reason"), has_tool_use=has_tool_use)
    usage = _extract_anthropic_usage(openai_resp.get("usage"))
    model_name = requested_model or str(openai_resp.get("model") or "")

    return {
        "id": _normalize_message_id(openai_resp.get("id")),
        "type": "message",
        "role": "assistant",
        "model": model_name,
        "content": content_blocks,
        "stop_reason": stop_reason,
        "stop_sequence": None,
        "usage": usage,
    }


def format_anthropic_sse(event: str, data: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


def build_anthropic_ping_frame() -> str:
    return format_anthropic_sse("ping", {"type": "ping"})


class AnthropicStreamConverter:
    """Stateful converter from OpenAI Chat Completions SSE lines to Anthropic Messages SSE frames."""

    def __init__(self, requested_model: str):
        self.requested_model = requested_model
        self.message_id = f"msg_{secrets.token_hex(12)}"
        self.started = False
        self.finished = False
        self.next_block_index = 0
        self.active_block_type: str | None = None
        self.active_block_index: int | None = None
        self.active_tool_openai_index: int | None = None
        self.tool_blocks: dict[int, dict[str, Any]] = {}
        self.next_tc_index = 0
        self.tc_id_to_index: dict[str, int] = {}
        self.saw_tool_use = False
        self.finish_reason: str | None = None
        self.usage: dict[str, int] = {"input_tokens": 0, "output_tokens": 0}

    def _ensure_started(self, events: list[str]) -> None:
        if self.started:
            return
        self.started = True
        start_usage: dict[str, int] = {
            "input_tokens": self.usage.get("input_tokens", 0),
            "output_tokens": 0,
        }
        if "cache_read_input_tokens" in self.usage:
            start_usage["cache_read_input_tokens"] = self.usage["cache_read_input_tokens"]
        events.append(
            format_anthropic_sse(
                "message_start",
                {
                    "type": "message_start",
                    "message": {
                        "id": self.message_id,
                        "type": "message",
                        "role": "assistant",
                        "model": self.requested_model,
                        "content": [],
                        "stop_reason": None,
                        "stop_sequence": None,
                        "usage": start_usage,
                    },
                },
            )
        )

    def _close_active_block(self, events: list[str]) -> None:
        if self.active_block_index is None:
            return
        events.append(
            format_anthropic_sse(
                "content_block_stop",
                {
                    "type": "content_block_stop",
                    "index": self.active_block_index,
                },
            )
        )
        if self.active_block_type == "tool_use" and self.active_tool_openai_index is not None:
            entry = self.tool_blocks.get(self.active_tool_openai_index)
            if entry is not None:
                entry["closed"] = True
        self.active_block_index = None
        self.active_block_type = None
        self.active_tool_openai_index = None

    def process_openai_line(self, line: str) -> list[str]:
        if self.finished or not line.startswith("data:"):
            return []
        payload = line[5:].strip()
        if not payload:
            return []
        if payload == "[DONE]":
            return self.finish()

        try:
            chunk = json.loads(payload)
        except json.JSONDecodeError:
            return []

        if not isinstance(chunk, dict):
            return []

        events: list[str] = []

        if not self.started and chunk.get("id"):
            self.message_id = _normalize_message_id(chunk.get("id"))
        if not self.requested_model and isinstance(chunk.get("model"), str) and chunk["model"]:
            self.requested_model = chunk["model"]

        if isinstance(chunk.get("usage"), dict):
            extracted = _extract_anthropic_usage(chunk["usage"])
            if extracted.get("input_tokens", 0) > 0 or "cache_read_input_tokens" in extracted:
                self.usage["input_tokens"] = extracted["input_tokens"]
                if "cache_read_input_tokens" in extracted:
                    self.usage["cache_read_input_tokens"] = extracted["cache_read_input_tokens"]
            if extracted.get("output_tokens", 0) > 0:
                self.usage["output_tokens"] = extracted["output_tokens"]

        choices = chunk.get("choices") or []
        if not choices or not isinstance(choices[0], dict):
            if isinstance(chunk.get("error"), dict):
                err_code = chunk["error"].get("code")
                err_status = (
                    err_code
                    if isinstance(err_code, int)
                    and not isinstance(err_code, bool)
                    and 400 <= err_code < 600
                    else 502
                )
                self.finished = True
                return [
                    format_anthropic_sse(
                        "error",
                        build_anthropic_error_payload(err_status, chunk),
                    )
                ]
            return events

        choice = choices[0]
        delta = choice.get("delta")
        if isinstance(delta, dict):
            reasoning = delta.get("reasoning_content")
            if not isinstance(reasoning, str) or not reasoning:
                reasoning = delta.get("reasoning")
            if isinstance(reasoning, str) and reasoning:
                self._ensure_started(events)
                if self.active_block_type != "thinking":
                    self._close_active_block(events)
                    block_idx = self.next_block_index
                    self.next_block_index += 1
                    self.active_block_type = "thinking"
                    self.active_block_index = block_idx
                    events.append(
                        format_anthropic_sse(
                            "content_block_start",
                            {
                                "type": "content_block_start",
                                "index": block_idx,
                                "content_block": {"type": "thinking", "thinking": ""},
                            },
                        )
                    )
                events.append(
                    format_anthropic_sse(
                        "content_block_delta",
                        {
                            "type": "content_block_delta",
                            "index": self.active_block_index,
                            "delta": {"type": "thinking_delta", "thinking": reasoning},
                        },
                    )
                )

            text = delta.get("content")
            if isinstance(text, str) and text:
                self._ensure_started(events)
                if self.active_block_type != "text":
                    self._close_active_block(events)
                    block_idx = self.next_block_index
                    self.next_block_index += 1
                    self.active_block_type = "text"
                    self.active_block_index = block_idx
                    events.append(
                        format_anthropic_sse(
                            "content_block_start",
                            {
                                "type": "content_block_start",
                                "index": block_idx,
                                "content_block": {"type": "text", "text": ""},
                            },
                        )
                    )
                events.append(
                    format_anthropic_sse(
                        "content_block_delta",
                        {
                            "type": "content_block_delta",
                            "index": self.active_block_index,
                            "delta": {"type": "text_delta", "text": text},
                        },
                    )
                )

            tool_calls = delta.get("tool_calls")
            if isinstance(tool_calls, list) and tool_calls:
                self._ensure_started(events)
                self.saw_tool_use = True
                for pos, tc in enumerate(tool_calls):
                    if not isinstance(tc, dict):
                        continue
                    raw_idx = tc.get("index")
                    func = tc.get("function") if isinstance(tc.get("function"), dict) else {}
                    tc_id = tc.get("id") if isinstance(tc.get("id"), str) and tc["id"] else None
                    tc_name = func.get("name") if isinstance(func.get("name"), str) and func["name"] else None
                    tc_args = func.get("arguments")

                    if isinstance(raw_idx, int) and not isinstance(raw_idx, bool):
                        tc_idx = raw_idx
                        self.next_tc_index = max(self.next_tc_index, tc_idx + 1)
                        if tc_id:
                            self.tc_id_to_index[tc_id] = tc_idx
                    elif tc_id and tc_id in self.tc_id_to_index:
                        tc_idx = self.tc_id_to_index[tc_id]
                    elif tc_id:
                        tc_idx = self.next_tc_index
                        self.next_tc_index += 1
                        self.tc_id_to_index[tc_id] = tc_idx
                    elif self.active_tool_openai_index is not None:
                        tc_idx = self.active_tool_openai_index
                    else:
                        tc_idx = pos

                    if tc_idx not in self.tool_blocks:
                        self._close_active_block(events)
                        block_idx = self.next_block_index
                        self.next_block_index += 1
                        resolved_id = tc_id or f"toolu_{secrets.token_hex(12)}"
                        resolved_name = tc_name or ""
                        self.tool_blocks[tc_idx] = {
                            "block_index": block_idx,
                            "id": resolved_id,
                            "name": resolved_name,
                            "closed": False,
                        }
                        self.active_block_type = "tool_use"
                        self.active_block_index = block_idx
                        self.active_tool_openai_index = tc_idx
                        events.append(
                            format_anthropic_sse(
                                "content_block_start",
                                {
                                    "type": "content_block_start",
                                    "index": block_idx,
                                    "content_block": {
                                        "type": "tool_use",
                                        "id": resolved_id,
                                        "name": resolved_name,
                                        "input": {},
                                    },
                                },
                            )
                        )

                    target_entry = self.tool_blocks[tc_idx]
                    if target_entry.get("closed"):
                        continue
                    target_block_idx = target_entry["block_index"]
                    if isinstance(tc_args, str) and tc_args:
                        events.append(
                            format_anthropic_sse(
                                "content_block_delta",
                                {
                                    "type": "content_block_delta",
                                    "index": target_block_idx,
                                    "delta": {
                                        "type": "input_json_delta",
                                        "partial_json": tc_args,
                                    },
                                },
                            )
                        )

        finish_reason = choice.get("finish_reason")
        if isinstance(finish_reason, str) and finish_reason:
            self.finish_reason = finish_reason

        return events

    def finish(self) -> list[str]:
        if self.finished:
            return []
        self.finished = True
        events: list[str] = []
        self._ensure_started(events)
        self._close_active_block(events)

        for entry in self.tool_blocks.values():
            if not entry.get("closed"):
                entry["closed"] = True
                events.append(
                    format_anthropic_sse(
                        "content_block_stop",
                        {
                            "type": "content_block_stop",
                            "index": entry["block_index"],
                        },
                    )
                )

        stop_reason = map_openai_finish_reason(
            self.finish_reason,
            has_tool_use=self.saw_tool_use,
        )
        delta_usage: dict[str, int] = {
            "input_tokens": self.usage.get("input_tokens", 0),
            "output_tokens": self.usage.get("output_tokens", 0),
        }
        if "cache_read_input_tokens" in self.usage:
            delta_usage["cache_read_input_tokens"] = self.usage["cache_read_input_tokens"]

        events.append(
            format_anthropic_sse(
                "message_delta",
                {
                    "type": "message_delta",
                    "delta": {
                        "stop_reason": stop_reason,
                        "stop_sequence": None,
                    },
                    "usage": delta_usage,
                },
            )
        )
        events.append(format_anthropic_sse("message_stop", {"type": "message_stop"}))
        return events


def _estimate_text_tokens(text: str) -> int:
    if not text:
        return 0
    ascii_chars = sum(1 for ch in text if ord(ch) < 128)
    non_ascii_chars = len(text) - ascii_chars
    return math.ceil(ascii_chars / 4.0 + non_ascii_chars / 1.5)


def estimate_anthropic_input_tokens(body: dict) -> int:
    """Estimate input token count locally for `/v1/messages/count_tokens`."""
    total = 0

    system_text = _extract_system_text(body.get("system"))
    if system_text:
        total += _estimate_text_tokens(system_text) + 4

    for msg in body.get("messages") or []:
        if not isinstance(msg, dict):
            continue
        total += 4
        content = msg.get("content")
        if isinstance(content, str):
            total += _estimate_text_tokens(content)
        elif isinstance(content, list):
            for block in content:
                if isinstance(block, str):
                    total += _estimate_text_tokens(block)
                elif isinstance(block, dict):
                    btype = block.get("type")
                    if btype == "text" and isinstance(block.get("text"), str):
                        total += _estimate_text_tokens(block["text"])
                    elif btype == "thinking" and isinstance(block.get("thinking"), str):
                        total += _estimate_text_tokens(block["thinking"])
                    elif btype == "tool_use":
                        total += _estimate_text_tokens(str(block.get("name") or ""))
                        total += _estimate_text_tokens(json.dumps(block.get("input", {}), ensure_ascii=False)) + 8
                    elif btype == "tool_result":
                        total += _estimate_text_tokens(_flatten_tool_result_content(block.get("content"))) + 4
                    elif btype == "image":
                        total += 1024
                    else:
                        total += _estimate_text_tokens(json.dumps(block, ensure_ascii=False))

    tools = body.get("tools")
    if isinstance(tools, list) and tools:
        total += _estimate_text_tokens(json.dumps(tools, ensure_ascii=False))

    return max(1, total)
