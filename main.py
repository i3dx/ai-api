from fastapi import FastAPI, HTTPException, Header, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse
import logging
import json
import time
from collections import OrderedDict
from copy import deepcopy
from itertools import cycle
import asyncio
import httpx
import uvicorn
from app import config

# ===== 日志配置 =====
logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)

# ===== FastAPI 应用初始化 =====
app = FastAPI()

# ===== 跨域配置 =====
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ===== API Key 配置 =====
API_KEYS = config.settings.API_KEYS
key_cycle = cycle(API_KEYS)
key_lock = asyncio.Lock()
GLOBAL_THROTTLE_INTERVAL = config.settings.GLOBAL_THROTTLE_INTERVAL
KEY_THROTTLE_INTERVAL = config.settings.KEY_THROTTLE_INTERVAL
RPM_COOLDOWN_SECONDS = config.settings.RPM_COOLDOWN_SECONDS
BASE_URL = getattr(config.settings, "BASE_URL", None)
BACKEND_MODE = getattr(config.settings, "BACKEND_MODE", None)
GEMINI_INCLUDE_THOUGHTS = bool(getattr(config.settings, "GEMINI_INCLUDE_THOUGHTS", False))

if not BASE_URL:
    raise RuntimeError("BASE_URL is required")

# ===== 错误分组 =====
RETRY_WITH_NEXT_KEY = {429}   # 仅对明确可识别的限频场景继续轮询 Key
RETRY_TRANSIENT = {500, 502, 503, 504}  # 上游临时性故障，有限次重试
MAX_TRANSIENT_RETRIES = 2
TRANSIENT_RETRY_DELAY = 1.0
UPSTREAM_TIMEOUT = httpx.Timeout(connect=15.0, read=180.0, write=30.0, pool=15.0)


def _default_error_type(status_code: int) -> str:
    if status_code == 401:
        return "authentication_error"
    if status_code == 403:
        return "permission_error"
    if status_code == 429:
        return "rate_limit_error"
    if status_code >= 500:
        return "upstream_error"
    return "invalid_request_error"


def build_openai_error_payload(status_code: int, detail) -> dict:
    """Normalize FastAPI/upstream error details into standard OpenAI error JSON."""
    message = None
    error_type = _default_error_type(status_code)
    code = status_code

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
        if isinstance(err_obj.get("status"), str) and err_obj["status"]:
            error_type = err_obj["status"]
        elif isinstance(err_obj.get("type"), str) and err_obj["type"]:
            error_type = err_obj["type"]
        if err_obj.get("code") is not None:
            code = err_obj["code"]

    if not message:
        message = detail if isinstance(detail, str) else json.dumps(detail, ensure_ascii=False)

    return {
        "error": {
            "message": message,
            "type": error_type,
            "param": None,
            "code": code,
        }
    }


@app.exception_handler(HTTPException)
async def openai_http_exception_handler(request: Request, exc: HTTPException):
    return JSONResponse(
        status_code=exc.status_code,
        content=build_openai_error_payload(exc.status_code, exc.detail),
        headers=exc.headers,
    )

# ===== 节流状态（基于发送时间） =====
global_last_send_time = 0       # 全局上次发送时间
key_last_send_time = {}         # 每个 Key 的上次发送时间
throttle_lock = asyncio.Lock()  # 节流锁，保证判断+等待+记录的原子性

# ===== RPM 冷却状态 =====
key_rpm_cooldown_until: dict[str, float] = {}  # {api_key: cooldown_expire_timestamp}


def classify_429(response_text: str) -> str:
    """
    解析 429 响应体，区分限流类型：
      'tpm'     - Token 用量超限（换 key 无意义，应立即失败）
      'rpm'     - 请求频率超限（换 key 可能有效）
      'unknown' - 无法判断，不继续轮询，直接将结果返回下游
    """
    text_lower = response_text.lower()
    # TPM / Quota 关键词优先判断
    if any(k in text_lower for k in ["token", "quota", "tokens per", "tpm"]):
        return "tpm"
    # RPM 关键词
    if any(k in text_lower for k in [
        "rate limit", "rpm", "requests per minute",
        "rate_limit_exceeded", "too many requests",
    ]):
        return "rpm"
    return "unknown"


def mark_rpm_cooldown(api_key: str):
    """将 key 标记为 RPM 冷却状态，冷却期间尽量避免再次选用"""
    expire = time.monotonic() + RPM_COOLDOWN_SECONDS
    key_rpm_cooldown_until[api_key] = expire
    logger.info(
        f"Key **********{api_key[-6:]} marked RPM cooldown for {RPM_COOLDOWN_SECONDS}s"
    )

# ===== 授权验证 =====
async def verify_authorization(authorization: str = Header(None)):
    if not authorization:
        logger.error("Missing Authorization header")
        raise HTTPException(status_code=401, detail="Missing Authorization header")
    if not authorization.startswith("Bearer "):
        logger.error("Invalid Authorization header format")
        raise HTTPException(status_code=401, detail="Invalid Authorization header format")
    token = authorization.replace("Bearer ", "")
    if token not in config.settings.ALLOWED_TOKENS:
        logger.error("Invalid token")
        raise HTTPException(status_code=401, detail="Invalid token")
    return token

# ===== 统一节流（基于发送时间，锁内原子完成） =====
async def enforce_throttle(api_key: str):
    """在请求发送前执行节流：检查间隔、等待、记录发送时间，全部在锁内原子完成"""
    global global_last_send_time

    async with throttle_lock:
        now = asyncio.get_event_loop().time()

        # 1. 全局间隔：距离上次任意请求发送的间隔
        global_wait = GLOBAL_THROTTLE_INTERVAL - (now - global_last_send_time)
        if global_wait > 0:
            logger.info(f"Global throttle: waiting {global_wait:.2f}s before request with key **********{api_key[-6:]}")
            await asyncio.sleep(global_wait)
            now = asyncio.get_event_loop().time()

        # 2. 单 Key 间隔：距离该 Key 上次使用的间隔
        if api_key in key_last_send_time:
            key_wait = KEY_THROTTLE_INTERVAL - (now - key_last_send_time[api_key])
            if key_wait > 0:
                logger.info(f"Key throttle: waiting {key_wait:.2f}s for key **********{api_key[-6:]}")
                await asyncio.sleep(key_wait)
                now = asyncio.get_event_loop().time()

        # 3. 记录本次发送时间（在锁内，发送前记录）
        global_last_send_time = now
        key_last_send_time[api_key] = now

# ===== 错误分类判断 =====
def should_retry(status_code: int) -> bool:
    """判断该状态码是否应该进入重试逻辑"""
    return status_code in RETRY_WITH_NEXT_KEY or status_code in RETRY_TRANSIENT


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


def detect_backend_mode(body: dict) -> str:
    """Resolve backend mode from explicit config first, then request model."""
    if BACKEND_MODE in {"generic", "gemini"}:
        return BACKEND_MODE

    model = str(body.get("model") or "").strip().lower()
    if model.startswith("gemini"):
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

        if message.get("content") or message.get("reasoning_content"):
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
        choice_idx = raw_choice_idx if isinstance(raw_choice_idx, int) else 0
        delta = choice.get("delta")
        if isinstance(delta, dict):
            if delta.get("content") or delta.get("reasoning_content"):
                stream_state["saw_content"] = True

            tool_calls = delta.get("tool_calls")
            if isinstance(tool_calls, list) and tool_calls:
                saw_tool_calls.add(choice_idx)
                for pos, tc in enumerate(tool_calls):
                    if not isinstance(tc, dict):
                        continue
                    tc_id = tc.get("id") if isinstance(tc.get("id"), str) and tc["id"] else None
                    raw_tc_idx = tc.get("index")

                    if isinstance(raw_tc_idx, int):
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


def prepare_chat_body(body: dict) -> dict:
    if detect_backend_mode(body) != "gemini":
        return body

    prepared = deepcopy(body)

    if prepared.get("stream"):
        stream_options = prepared.get("stream_options")
        if stream_options is None:
            prepared["stream_options"] = {"include_usage": True}
        elif isinstance(stream_options, dict) and "include_usage" not in stream_options:
            stream_options["include_usage"] = True

    if GEMINI_INCLUDE_THOUGHTS:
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

    return prepared

async def _pick_next_key(excluded_keys: set[str]) -> str | None:
    if len(excluded_keys) >= len(API_KEYS):
        return None
    async with key_lock:
        for _ in range(len(API_KEYS)):
            candidate = next(key_cycle)
            if candidate not in excluded_keys:
                return candidate
    return None


def _handle_upstream_error_response(
    status_code: int,
    response_text: str,
    headers,
    api_key: str,
    key_issue_tried: set[str],
    transient_attempts: int,
    is_stream: bool,
) -> tuple[int, float]:
    """Decide whether to retry (returning updated transient_attempts and delay) or raise."""
    prefix = "[Stream] " if is_stream else ""

    if status_code == 429:
        kind = classify_429(response_text)
        retry_after = headers.get("retry-after", str(RPM_COOLDOWN_SECONDS))
        if kind == "tpm":
            logger.warning(
                f"{prefix}TPM quota exceeded with key **********{api_key[-6:]}. "
                f"Retry-After: {retry_after}s. Stopping key rotation."
            )
            raise HTTPException(
                status_code=429,
                detail=f"Token quota exceeded. Please retry after {retry_after}s.",
                headers={"Retry-After": retry_after},
            )
        if kind == "rpm":
            mark_rpm_cooldown(api_key)
            key_issue_tried.add(api_key)
            logger.warning(
                f"{prefix}RPM rate limited (type={kind}) with key **********{api_key[-6:]} "
                f"({len(key_issue_tried)}/{len(API_KEYS)} keys tried)."
            )
            return transient_attempts, 0.0

        logger.warning(
            f"{prefix}Unclassified 429 with key **********{api_key[-6:]}; "
            "returning upstream response without retrying."
        )
        raise HTTPException(
            status_code=429,
            detail=response_text,
            headers={"Retry-After": retry_after} if "retry-after" in headers else None,
        )

    if status_code in RETRY_TRANSIENT:
        next_transient = transient_attempts + 1
        if next_transient <= MAX_TRANSIENT_RETRIES:
            delay = TRANSIENT_RETRY_DELAY * next_transient
            logger.warning(
                f"{prefix}HTTP {status_code} (transient, retry {next_transient}/{MAX_TRANSIENT_RETRIES}) "
                f"with key **********{api_key[-6:]}: {response_text[:200]}"
            )
            return next_transient, delay

        logger.error(
            f"{prefix}HTTP {status_code} persisted after {MAX_TRANSIENT_RETRIES} retries "
            f"with key **********{api_key[-6:]}: {response_text[:200]}"
        )
        raise HTTPException(status_code=status_code, detail=response_text)

    logger.error(
        f"{prefix}Non-recoverable HTTP {status_code} with key **********{api_key[-6:]}: "
        f"{response_text[:200]}"
    )
    raise HTTPException(status_code=status_code, detail=response_text)


# ===== 非流式请求的重试处理 =====
async def call_with_retry(path: str, body: dict = None, method: str = "POST"):
    """非流式请求：透传 body 到上游 API，自动轮询 Key 并重试"""
    key_issue_tried: set[str] = set()
    transient_attempts = 0
    attempt = 0

    while (api_key := await _pick_next_key(key_issue_tried)) is not None:
        attempt += 1
        logger.info(f"Using API key (attempt {attempt}): **********{api_key[-6:]}")

        try:
            await enforce_throttle(api_key)

            url = f"{BASE_URL}{path}"
            async with httpx.AsyncClient(timeout=UPSTREAM_TIMEOUT) as client:
                headers = {
                    "Authorization": f"Bearer {api_key}",
                    "Content-Type": "application/json",
                }
                if method.upper() == "GET":
                    response = await client.get(url, headers=headers)
                else:
                    response = await client.post(url, json=body, headers=headers)

            if response.status_code == 200:
                logger.info(f"Request successful with key **********{api_key[-6:]}")
                return response.json()

            transient_attempts, delay = _handle_upstream_error_response(
                response.status_code,
                response.text,
                response.headers,
                api_key,
                key_issue_tried,
                transient_attempts,
                is_stream=False,
            )
            if delay > 0:
                await asyncio.sleep(delay)

        except HTTPException:
            raise

        except httpx.ReadTimeout as e:
            logger.error(f"Upstream read timeout with key **********{api_key[-6:]}: {str(e)}")
            raise HTTPException(status_code=504, detail=f"Upstream request timed out: {str(e)}")

        except Exception as e:
            transient_attempts += 1
            logger.error(f"Unexpected error with key **********{api_key[-6:]}: {str(e)}")
            if transient_attempts > MAX_TRANSIENT_RETRIES:
                raise HTTPException(status_code=502, detail=f"Upstream request failed: {str(e)}")
            await asyncio.sleep(TRANSIENT_RETRY_DELAY * transient_attempts)

    logger.error(f"All {len(API_KEYS)} API keys exhausted. Tried: {len(key_issue_tried)}")
    raise HTTPException(
        status_code=429,
        detail=f"All {len(API_KEYS)} API keys are rate limited. Please try again later.",
    )


# ===== 流式请求的重试处理 =====
async def call_streaming_with_retry(path: str, body: dict):
    """流式请求：透传 body 到上游 API，返回 httpx 流式响应和使用的 API key"""
    key_issue_tried: set[str] = set()
    transient_attempts = 0
    attempt = 0

    while (api_key := await _pick_next_key(key_issue_tried)) is not None:
        attempt += 1
        logger.info(f"Using API key (stream, attempt {attempt}): **********{api_key[-6:]}")
        client = None

        try:
            await enforce_throttle(api_key)

            url = f"{BASE_URL}{path}"
            client = httpx.AsyncClient(timeout=UPSTREAM_TIMEOUT)
            request = client.build_request(
                "POST",
                url,
                json=body,
                headers={
                    "Authorization": f"Bearer {api_key}",
                    "Content-Type": "application/json",
                },
            )
            response = await client.send(request, stream=True)

            if response.status_code == 200:
                logger.info(f"Streaming request successful with key **********{api_key[-6:]}")
                return response, client, api_key

            error_body = await response.aread()
            await response.aclose()
            await client.aclose()
            client = None

            transient_attempts, delay = _handle_upstream_error_response(
                response.status_code,
                error_body.decode(errors="replace"),
                response.headers,
                api_key,
                key_issue_tried,
                transient_attempts,
                is_stream=True,
            )
            if delay > 0:
                await asyncio.sleep(delay)

        except HTTPException:
            if client is not None:
                await client.aclose()
            raise

        except httpx.ReadTimeout as e:
            if client is not None:
                await client.aclose()
            logger.error(f"[Stream] Upstream read timeout with key **********{api_key[-6:]}: {str(e)}")
            raise HTTPException(status_code=504, detail=f"Upstream streaming request timed out: {str(e)}")

        except Exception as e:
            if client is not None:
                await client.aclose()
            transient_attempts += 1
            logger.error(f"Unexpected streaming error with key **********{api_key[-6:]}: {str(e)}")
            if transient_attempts > MAX_TRANSIENT_RETRIES:
                raise HTTPException(status_code=502, detail=f"Upstream streaming request failed: {str(e)}")
            await asyncio.sleep(TRANSIENT_RETRY_DELAY * transient_attempts)

    logger.error(f"All {len(API_KEYS)} API keys exhausted for streaming. Tried: {len(key_issue_tried)}")
    raise HTTPException(
        status_code=429,
        detail=f"All {len(API_KEYS)} API keys are rate limited. Please try again later.",
    )

# ===== 模型列表 =====
@app.get("/v1/models")
async def list_models(authorization: str = Header(None)):
    await verify_authorization(authorization)
    return await call_with_retry("/models", method="GET")

# ===== Chat Completions（透传模式） =====
@app.post("/v1/chat/completions")
async def chat_completion(request: Request, authorization: str = Header(None)):
    await verify_authorization(authorization)
    body = await request.json()
    is_gemini = detect_backend_mode(body) == "gemini"
    body = prepare_chat_body(body)
    is_stream = body.get("stream", False)

    if is_stream:
        try:
            response, client, used_api_key = await call_streaming_with_retry("/chat/completions", body)
        except HTTPException:
            raise
        except Exception as e:
            logger.error(f"Streaming setup error: {str(e)}")
            raise HTTPException(status_code=500, detail="Unexpected streaming error.")

        async def generate():
            pending_tool_calls: dict[tuple[int, int], dict] = {}
            stream_state: dict = {}
            try:
                async for line in response.aiter_lines():
                    if line:
                        if is_gemini:
                            line = process_stream_line_for_gemini(
                                line, pending_tool_calls, stream_state
                            )
                        elif line.startswith("data:") and line[5:].strip() == "[DONE]":
                            stream_state["saw_done"] = True
                        yield f"{line}\n\n"
            except Exception as e:
                logger.error(f"Error during streaming: {str(e)}")
                yield f"data: {json.dumps({'error': f'Streaming interrupted: {str(e)}'})}\n\n"
            finally:
                if not stream_state.get("saw_done"):
                    yield "data: [DONE]\n\n"
                if is_gemini:
                    if stream_state.get("normalized_index") or stream_state.get("normalized_finish_reason"):
                        logger.info(
                            "Normalized Gemini stream tool_calls "
                            f"(index={bool(stream_state.get('normalized_index'))}, "
                            f"finish_reason={bool(stream_state.get('normalized_finish_reason'))})"
                        )
                    usage_summary = stream_state.get("usage_summary")
                    if usage_summary:
                        logger.info(
                            "Gemini stream usage "
                            f"(prompt={usage_summary['prompt_tokens']}, "
                            f"completion={usage_summary['completion_tokens']}, "
                            f"reasoning={usage_summary['reasoning_tokens']}, "
                            f"total={usage_summary['total_tokens']}, "
                            f"inferred={usage_summary['inferred']})"
                        )
                    if not stream_state.get("saw_content") and not stream_state.get("saw_tool_calls"):
                        logger.warning(
                            "Gemini stream finished with empty content and no tool_calls "
                            f"(finish_reasons={stream_state.get('finish_reasons', [])})"
                        )
                logger.info(f"Streaming completely finished with key **********{used_api_key[-6:]}")
                await response.aclose()
                await client.aclose()

        return StreamingResponse(content=generate(), media_type="text/event-stream")

    else:
        result = await call_with_retry("/chat/completions", body)
        if is_gemini and isinstance(result, dict):
            normalize_and_cache_gemini_response(result)
        return result

# ===== Embeddings（透传模式） =====
@app.post("/v1/embeddings")
async def embedding(request: Request, authorization: str = Header(None)):
    await verify_authorization(authorization)
    body = await request.json()
    return await call_with_retry("/embeddings", body)

# ===== 健康检查（无需鉴权） =====
@app.get("/health")
async def health_check():
    logger.info("Health check endpoint called")
    return {"status": "healthy"}

# ===== 启动入口 =====
if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)