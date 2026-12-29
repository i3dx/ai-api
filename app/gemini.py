from collections import OrderedDict
from copy import deepcopy
import json
import logging

logger = logging.getLogger(__name__)

SKIP_THOUGHT_SIGNATURE_VALIDATOR = "skip_thought_signature_validator"
MAX_THOUGHT_SIGNATURE_CACHE = 4096
thought_signature_cache: OrderedDict[str, dict] = OrderedDict()

GEMINI_25_THINKING_BUDGET_MAP = {
    "minimal": 1024,
    "low": 1024,
    "medium": 8192,
    "high": 24576,
    "xhigh": 24576,
}
GEMINI_SUPPORTED_THINKING_LEVELS = {"minimal", "low", "medium", "high", "xhigh"}


def detect_backend_mode(body: dict, backend_mode: str | None = None) -> str:
    """Resolve backend mode from explicit config first, then request model."""
    if backend_mode in {"generic", "gemini"}:
        return backend_mode

    model = str(body.get("model") or "").strip().lower()
    if model.startswith("gemini") or model.startswith("models/gemini"):
        return "gemini"

    return "generic"


def _is_gemini_25_model(model: str) -> bool:
    model_lower = model.strip().lower()
    return "gemini-2.5" in model_lower or "gemini-2-5" in model_lower


def _is_gemini_4_model(model: str) -> bool:
    model_lower = model.strip().lower()
    return "gemini-4" in model_lower


def convert_reasoning_effort_to_gemini_thinking_config(body: dict) -> bool:
    """
    Convert OpenAI `reasoning_effort` into Gemini `extra_body.google.thinking_config`
    with `include_thoughts: True`.

    Gemini's OpenAI compatibility layer does not allow combining `reasoning_effort`
    with `thinking_level` / `thinking_budget`, so `reasoning_effort` is removed once
    converted. When `reasoning_effort` is `"none"` (explicitly disabling thinking),
    it is left untouched.
    """
    if "reasoning_effort" not in body or body.get("reasoning_effort") is None:
        return False

    effort = str(body.get("reasoning_effort")).strip().lower()
    if not effort or effort == "none":
        return False
    if effort not in GEMINI_SUPPORTED_THINKING_LEVELS:
        return False

    extra_body = body.get("extra_body")
    if not isinstance(extra_body, dict):
        extra_body = {}
        body["extra_body"] = extra_body

    google_cfg = extra_body.get("google")
    if not isinstance(google_cfg, dict):
        google_cfg = {}
        extra_body["google"] = google_cfg

    thinking_cfg = google_cfg.get("thinking_config")
    if not isinstance(thinking_cfg, dict):
        thinking_cfg = {}
        google_cfg["thinking_config"] = thinking_cfg

    has_explicit_thinking = (
        "thinking_level" in thinking_cfg or "thinking_budget" in thinking_cfg
    )
    if not has_explicit_thinking:
        model = str(body.get("model") or "")
        if _is_gemini_25_model(model):
            thinking_cfg["thinking_budget"] = GEMINI_25_THINKING_BUDGET_MAP[effort]
        else:
            thinking_cfg["thinking_level"] = (
                "low" if effort == "minimal" and _is_gemini_4_model(model) else effort
            )

    if "include_thoughts" not in thinking_cfg:
        thinking_cfg["include_thoughts"] = True

    body.pop("reasoning_effort", None)
    return True


def normalize_and_extract_gemini_usage(usage: dict | None) -> dict | None:
    """
    Extract thinking/reasoning tokens from Gemini OpenAI-compatible usage payloads.

    Gemini Developer API's `/v1beta/openai` layer often omits
    `completion_tokens_details.reasoning_tokens` even though `total_tokens` includes
    thinking tokens. When absent, infer it from `total_tokens - prompt_tokens - completion_tokens`
    and backfill `completion_tokens_details.reasoning_tokens` for downstream clients.
    """
    if not isinstance(usage, dict):
        return None

    prompt_tokens = usage.get("prompt_tokens")
    completion_tokens = usage.get("completion_tokens")
    total_tokens = usage.get("total_tokens")
    details = usage.get("completion_tokens_details")
    explicit_reasoning = (
        details.get("reasoning_tokens")
        if isinstance(details, dict)
        else None
    )

    changed = False
    inferred = False
    reasoning_tokens: int | None = None

    if isinstance(explicit_reasoning, int) and not isinstance(explicit_reasoning, bool) and explicit_reasoning >= 0:
        reasoning_tokens = explicit_reasoning
    elif (
        isinstance(prompt_tokens, int)
        and not isinstance(prompt_tokens, bool)
        and isinstance(completion_tokens, int)
        and not isinstance(completion_tokens, bool)
        and isinstance(total_tokens, int)
        and not isinstance(total_tokens, bool)
    ):
        reasoning_tokens = max(0, total_tokens - prompt_tokens - completion_tokens)
        inferred = True
        if not isinstance(details, dict):
            details = {}
            usage["completion_tokens_details"] = details
        details["reasoning_tokens"] = reasoning_tokens
        changed = True

    if reasoning_tokens is None and prompt_tokens is None and completion_tokens is None and total_tokens is None:
        return None

    return {
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "reasoning_tokens": reasoning_tokens,
        "total_tokens": total_tokens,
        "inferred": inferred,
        "changed": changed,
    }


def _get_thought_signature(tool_call: dict) -> str | None:
    extra_content = tool_call.get("extra_content")
    if not isinstance(extra_content, dict):
        return None
    google_meta = extra_content.get("google")
    if not isinstance(google_meta, dict):
        return None
    signature = google_meta.get("thought_signature")
    if isinstance(signature, str) and signature:
        return signature
    return None


def _merge_dicts(base: dict, incoming: dict) -> dict:
    merged = deepcopy(base)
    for key, value in incoming.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _merge_dicts(merged[key], value)
        else:
            merged[key] = deepcopy(value)
    return merged


def _set_thought_signature(
    tool_call: dict, signature: str, cached_extra: dict | None = None
) -> None:
    if isinstance(cached_extra, dict):
        existing_extra = tool_call.get("extra_content")
        if isinstance(existing_extra, dict):
            tool_call["extra_content"] = _merge_dicts(cached_extra, existing_extra)
        else:
            tool_call["extra_content"] = deepcopy(cached_extra)

    extra_content = tool_call.get("extra_content")
    if not isinstance(extra_content, dict):
        extra_content = {}
        tool_call["extra_content"] = extra_content

    google_meta = extra_content.get("google")
    if not isinstance(google_meta, dict):
        google_meta = {}
        extra_content["google"] = google_meta

    if not (isinstance(google_meta.get("thought_signature"), str) and google_meta["thought_signature"]):
        google_meta["thought_signature"] = signature


def cache_thought_signature(tool_call_id: str | None, extra_content: dict | None) -> None:
    if not isinstance(tool_call_id, str) or not tool_call_id:
        return
    if not isinstance(extra_content, dict):
        return
    if not _get_thought_signature({"extra_content": extra_content}):
        return

    thought_signature_cache[tool_call_id] = deepcopy(extra_content)
    thought_signature_cache.move_to_end(tool_call_id)
    while len(thought_signature_cache) > MAX_THOUGHT_SIGNATURE_CACHE:
        thought_signature_cache.popitem(last=False)


def normalize_and_cache_gemini_response(response_data: dict) -> None:
    saw_content = False
    saw_tool_calls = False
    finish_reasons: list[str] = []

    for choice in response_data.get("choices") or []:
        if not isinstance(choice, dict):
            continue
        message = choice.get("message")
        if not isinstance(message, dict):
            continue

        if message.get("content") or message.get("reasoning_content") or message.get("reasoning"):
            saw_content = True

        tool_calls = message.get("tool_calls") or []
        if isinstance(tool_calls, list) and tool_calls:
            saw_tool_calls = True
            for tool_call in tool_calls:
                if isinstance(tool_call, dict):
                    cache_thought_signature(tool_call.get("id"), tool_call.get("extra_content"))
            if choice.get("finish_reason") == "stop":
                choice["finish_reason"] = "tool_calls"

        finish_reason = choice.get("finish_reason")
        if isinstance(finish_reason, str) and finish_reason:
            finish_reasons.append(finish_reason)

    usage_summary = normalize_and_extract_gemini_usage(response_data.get("usage"))
    if usage_summary:
        logger.info(
            "Gemini usage "
            f"(prompt={usage_summary['prompt_tokens']}, "
            f"completion={usage_summary['completion_tokens']}, "
            f"reasoning={usage_summary['reasoning_tokens']}, "
            f"total={usage_summary['total_tokens']}, "
            f"inferred={usage_summary['inferred']})"
        )

    if not saw_content and not saw_tool_calls:
        logger.warning(
            "Gemini response returned empty content and no tool_calls "
            f"(finish_reasons={finish_reasons})"
        )


def process_stream_line_for_gemini(
    line: str,
    pending_tool_calls: dict[tuple[int, int], dict],
    stream_state: dict | None = None,
) -> str:
    """
    Extract thought_signatures, backfill reasoning_tokens usage, and normalize Gemini SSE quirks
    for OpenAI clients.

    Google's /v1beta/openai stream may omit `delta.tool_calls[].index` (causing
    strict OpenAI clients such as Open WebUI to silently drop tool calls and
    render empty messages) or emit `finish_reason: "stop"` after tool_calls.
    """
    if not line.startswith("data:"):
        return line
    payload = line[5:].strip()
    if not payload:
        return line

    if stream_state is None:
        stream_state = {}
    next_idx_map = stream_state.setdefault("next_tc_index", {})
    id_to_index = stream_state.setdefault("id_to_index", {})
    saw_tool_calls = stream_state.setdefault("saw_tool_calls", set())
    finish_reasons = stream_state.setdefault("finish_reasons", [])

    if payload == "[DONE]":
        stream_state["saw_done"] = True
        return line

    try:
        chunk = json.loads(payload)
    except json.JSONDecodeError:
        return line

    if not isinstance(chunk, dict):
        return line

    changed = False

    usage_summary = normalize_and_extract_gemini_usage(chunk.get("usage"))
    if usage_summary:
        stream_state["usage_summary"] = usage_summary
        if usage_summary["changed"]:
            changed = True

    for choice in chunk.get("choices") or []:
        if not isinstance(choice, dict):
            continue
        raw_choice_idx = choice.get("index")
        choice_idx = (
            raw_choice_idx
            if isinstance(raw_choice_idx, int) and not isinstance(raw_choice_idx, bool)
            else 0
        )
        delta = choice.get("delta")
        if isinstance(delta, dict):
            if delta.get("content") or delta.get("reasoning_content") or delta.get("reasoning"):
                stream_state["saw_content"] = True

            tool_calls = delta.get("tool_calls")
            if isinstance(tool_calls, list) and tool_calls:
                saw_tool_calls.add(choice_idx)
                for pos, tc in enumerate(tool_calls):
                    if not isinstance(tc, dict):
                        continue
                    tc_id = tc.get("id") if isinstance(tc.get("id"), str) and tc["id"] else None
                    raw_tc_idx = tc.get("index")

                    if isinstance(raw_tc_idx, int) and not isinstance(raw_tc_idx, bool):
                        tc_idx = raw_tc_idx
                        next_idx_map[choice_idx] = max(next_idx_map.get(choice_idx, 0), tc_idx + 1)
                        if tc_id:
                            id_to_index[(choice_idx, tc_id)] = tc_idx
                    else:
                        if tc_id and (choice_idx, tc_id) in id_to_index:
                            tc_idx = id_to_index[(choice_idx, tc_id)]
                        elif tc_id:
                            tc_idx = next_idx_map.get(choice_idx, 0)
                            next_idx_map[choice_idx] = tc_idx + 1
                            id_to_index[(choice_idx, tc_id)] = tc_idx
                        else:
                            active_idx = next_idx_map.get(choice_idx, 0) - 1
                            tc_idx = active_idx if active_idx >= 0 else pos
                        tc["index"] = tc_idx
                        changed = True
                        stream_state["normalized_index"] = True

                    func_data = tc.get("function")
                    has_name = isinstance(func_data, dict) and bool(func_data.get("name"))
                    if "type" not in tc and (tc_id or has_name):
                        tc["type"] = "function"
                        changed = True

                    entry = pending_tool_calls.setdefault((choice_idx, tc_idx), {})
                    if tc_id:
                        entry["id"] = tc_id
                    if isinstance(tc.get("extra_content"), dict) and tc["extra_content"]:
                        existing = entry.get("extra_content")
                        if isinstance(existing, dict):
                            entry["extra_content"] = _merge_dicts(existing, tc["extra_content"])
                        else:
                            entry["extra_content"] = deepcopy(tc["extra_content"])
                    if entry.get("id") and entry.get("extra_content"):
                        cache_thought_signature(entry["id"], entry["extra_content"])

        finish_reason = choice.get("finish_reason")
        if isinstance(finish_reason, str) and finish_reason:
            if finish_reason == "stop" and choice_idx in saw_tool_calls:
                choice["finish_reason"] = "tool_calls"
                finish_reason = "tool_calls"
                changed = True
                stream_state["normalized_finish_reason"] = True
            finish_reasons.append(finish_reason)

    if changed:
        return f"data: {json.dumps(chunk, ensure_ascii=False)}"
    return line


def restore_gemini_thought_signatures(messages: list) -> tuple[list, int, int]:
    """
    Preserve OpenAI tool_calls history and restore Gemini thought_signature.

    OpenAI-compatible clients often drop provider-specific `extra_content` when
    replaying assistant tool_calls. We restore cached signatures by tool_call id
    and fall back to Google's documented `skip_thought_signature_validator`
    sentinel on the turn's first tool call when no signature is available.
    """
    restored_from_cache = 0
    fallback_injected = 0

    for message in messages:
        if not isinstance(message, dict) or message.get("role") != "assistant":
            continue
        tool_calls = message.get("tool_calls")
        if not isinstance(tool_calls, list) or not tool_calls:
            continue

        for tool_call in tool_calls:
            if not isinstance(tool_call, dict) or _get_thought_signature(tool_call):
                continue
            tool_call_id = tool_call.get("id")
            if isinstance(tool_call_id, str) and tool_call_id in thought_signature_cache:
                cached_extra = thought_signature_cache[tool_call_id]
                thought_signature_cache.move_to_end(tool_call_id)
                cached_sig = _get_thought_signature({"extra_content": cached_extra})
                if cached_sig:
                    _set_thought_signature(tool_call, cached_sig, cached_extra)
                    restored_from_cache += 1

        first_tool_call = tool_calls[0]
        if isinstance(first_tool_call, dict) and not _get_thought_signature(first_tool_call):
            _set_thought_signature(first_tool_call, SKIP_THOUGHT_SIGNATURE_VALIDATOR)
            fallback_injected += 1

    return messages, restored_from_cache, fallback_injected


def _extract_tool_image_parts(
    content: list,
) -> tuple[str | None, list[dict]]:
    """Split OpenAI multimodal tool content into plain text and `image_url` parts.

    Returns ``(None, [])`` when the list contains no `image_url` parts so callers
    leave unrelated list content untouched.
    """
    text_parts: list[str] = []
    image_parts: list[dict] = []
    dropped_part_types: list[str] = []

    for part in content:
        if isinstance(part, dict) and part.get("type") == "image_url":
            image_parts.append(part)
        elif isinstance(part, dict) and part.get("type") == "text":
            text = part.get("text")
            if isinstance(text, str) and text:
                text_parts.append(text)
        elif isinstance(part, str):
            if part:
                text_parts.append(part)
        else:
            part_type = (
                str(part.get("type") or "unknown")
                if isinstance(part, dict)
                else type(part).__name__
            )
            dropped_part_types.append(part_type)
            text_parts.append(f"[Unsupported tool content part omitted: {part_type}]")

    if not image_parts:
        return None, []

    if dropped_part_types:
        logger.warning(
            "Dropped non-text/non-image_url part(s) when relocating Gemini tool image "
            f"(types={dropped_part_types})"
        )

    noun = "Image" if len(image_parts) == 1 else "Images"
    tool_text = (
        "\n".join(text_parts)
        if text_parts
        else f"[{noun} returned in the following user message.]"
    )
    return tool_text, image_parts


def _tool_image_label(message: dict, count: int) -> str:
    tool_ref = message.get("name") or message.get("tool_call_id")
    noun = "Image" if count == 1 else "Images"
    if isinstance(tool_ref, str) and tool_ref.strip():
        return f"[{noun} returned by tool {tool_ref.strip()}]"
    return f"[{noun} returned by tool]"


def relocate_gemini_tool_images(messages: list) -> tuple[list, int]:
    """Move `image_url` parts out of `role: "tool"` messages for Gemini compatibility.

    Gemini's OpenAI-compatible layer accepts `image_url` parts in `user` messages
    but rejects them inside `tool` messages with
    `HTTP 400: Invalid content part type: image_url`.

    For each contiguous run of `tool` messages, image parts are stripped from the
    tool content (leaving plain text) and placed right after the run: merged into
    the start of an immediately following `user` message to preserve role
    alternation, or inserted as a new `user` message otherwise.
    """
    if not messages:
        return messages, 0

    relocated_count = 0
    result: list = []
    pending_parts: list[dict] = []

    def _flush_into_user(next_msg: dict | None = None) -> dict:
        if next_msg is None:
            return {"role": "user", "content": list(pending_parts)}
        merged = dict(next_msg)
        existing = merged.get("content")
        if isinstance(existing, list):
            merged["content"] = [*pending_parts, *existing]
        elif isinstance(existing, str) and existing:
            merged["content"] = [*pending_parts, {"type": "text", "text": existing}]
        else:
            merged["content"] = list(pending_parts)
        return merged

    for message in messages:
        is_tool = isinstance(message, dict) and message.get("role") == "tool"
        if is_tool:
            content = message.get("content")
            if isinstance(content, list):
                tool_text, image_parts = _extract_tool_image_parts(content)
                if image_parts:
                    updated_tool = dict(message)
                    updated_tool["content"] = tool_text
                    result.append(updated_tool)
                    pending_parts.append(
                        {"type": "text", "text": _tool_image_label(message, len(image_parts))}
                    )
                    pending_parts.extend(image_parts)
                    relocated_count += len(image_parts)
                    continue
            result.append(message)
            continue

        if pending_parts:
            if isinstance(message, dict) and message.get("role") == "user":
                result.append(_flush_into_user(message))
                pending_parts = []
                continue
            result.append(_flush_into_user())
            pending_parts = []

        result.append(message)

    if pending_parts:
        result.append(_flush_into_user())

    return result, relocated_count


def prepare_chat_body(
    body: dict,
    backend_mode: str | None = None,
    include_thoughts: bool = False,
) -> dict:
    if detect_backend_mode(body, backend_mode=backend_mode) != "gemini":
        return body

    prepared = deepcopy(body)

    if prepared.get("stream"):
        stream_options = prepared.get("stream_options")
        if stream_options is None:
            prepared["stream_options"] = {"include_usage": True}
        elif isinstance(stream_options, dict) and "include_usage" not in stream_options:
            stream_options["include_usage"] = True

    if include_thoughts:
        raw_effort = prepared.get("reasoning_effort")
        if convert_reasoning_effort_to_gemini_thinking_config(prepared):
            thinking_cfg = (
                prepared.get("extra_body", {})
                .get("google", {})
                .get("thinking_config", {})
            )
            logger.info(
                "Converted Gemini reasoning_effort to thinking_config "
                f"(model={prepared.get('model')}, reasoning_effort={raw_effort}, "
                f"thinking_config={thinking_cfg})"
            )

    if isinstance(prepared.get("messages"), list):
        prepared["messages"], restored_count, fallback_count = restore_gemini_thought_signatures(
            prepared["messages"]
        )
        if restored_count or fallback_count:
            logger.info(
                "Prepared Gemini thought signatures "
                f"(restored={restored_count}, fallback={fallback_count})"
            )
        prepared["messages"], relocated_count = relocate_gemini_tool_images(
            prepared["messages"]
        )
        if relocated_count:
            logger.info(
                f"Relocated Gemini tool message image parts to user message (count={relocated_count})"
            )

    return prepared
