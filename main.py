import asyncio
from collections import OrderedDict
from collections.abc import Iterator
from contextlib import asynccontextmanager
from contextvars import ContextVar
from datetime import timezone
from email.utils import parsedate_to_datetime
from itertools import cycle
import json
import logging
import math
import random
import re
import secrets
import time
from typing import NoReturn

import anyio
from fastapi import Depends, FastAPI, Header, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, Response, StreamingResponse
import httpx
import uvicorn

from app import config
from app.anthropic import (
    AnthropicStreamConverter,
    anthropic_to_openai_request,
    build_anthropic_error_payload,
    build_anthropic_ping_frame,
    estimate_anthropic_input_tokens,
    format_anthropic_sse,
    openai_to_anthropic_response,
)
from app.gemini import (
    GEMINI_25_THINKING_BUDGET_MAP,
    GEMINI_SUPPORTED_THINKING_LEVELS,
    MAX_THOUGHT_SIGNATURE_CACHE,
    SKIP_THOUGHT_SIGNATURE_VALIDATOR,
    cache_thought_signature,
    convert_reasoning_effort_to_gemini_thinking_config,
    detect_backend_mode as _detect_backend_mode,
    normalize_and_cache_gemini_response,
    normalize_and_extract_gemini_usage,
    prepare_chat_body as _prepare_chat_body,
    process_stream_line_for_gemini,
    restore_gemini_thought_signatures,
    thought_signature_cache,
)

# ===== 日志配置 =====
logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)

# ===== API Key 与全局配置 =====
def _shuffle_api_keys(keys: list[str]) -> list[str]:
    """Copy and randomly shuffle API keys once at startup."""
    shuffled = list(keys)
    random.shuffle(shuffled)
    return shuffled


API_KEYS = _shuffle_api_keys(config.settings.API_KEYS)
ALLOWED_TOKENS = config.settings.ALLOWED_TOKENS
DEFAULT_MODEL_SCOPE = "__default__"
MAX_MODEL_SCOPES = 1024
model_key_cycles: OrderedDict[str, tuple[tuple[str, ...], Iterator[str]]] = OrderedDict()
key_lock = asyncio.Lock()
GLOBAL_THROTTLE_INTERVAL = config.settings.GLOBAL_THROTTLE_INTERVAL
KEY_THROTTLE_INTERVAL = config.settings.KEY_THROTTLE_INTERVAL
RPM_COOLDOWN_SECONDS = config.settings.RPM_COOLDOWN_SECONDS
RPD_COOLDOWN_SECONDS = config.settings.RPD_COOLDOWN_SECONDS
MAX_RPM_KEY_RETRIES = int(getattr(config.settings, "MAX_RPM_KEY_RETRIES", 2))
MAX_TPM_KEY_RETRIES = config.settings.MAX_TPM_KEY_RETRIES
RATE_LIMIT_PER_MODEL = bool(getattr(config.settings, "RATE_LIMIT_PER_MODEL", False))
BASE_URL = config.settings.BASE_URL.rstrip("/")
BACKEND_MODE = getattr(config.settings, "BACKEND_MODE", None)
GEMINI_INCLUDE_THOUGHTS = bool(getattr(config.settings, "GEMINI_INCLUDE_THOUGHTS", False))
ANTHROPIC_MODEL_MAP = dict(getattr(config.settings, "ANTHROPIC_MODEL_MAP", {}) or {})
UPSTREAM_READ_TIMEOUT = float(getattr(config.settings, "UPSTREAM_READ_TIMEOUT", 600.0))
SSE_HEARTBEAT_INTERVAL = float(getattr(config.settings, "SSE_HEARTBEAT_INTERVAL", 0.0))
SSE_HEARTBEAT_MODE = str(getattr(config.settings, "SSE_HEARTBEAT_MODE", "comment"))
STREAM_PRE_RESPONSE_WAIT = float(getattr(config.settings, "STREAM_PRE_RESPONSE_WAIT", 2.0))
CLIENT_DISCONNECT_CHECK_INTERVAL = 0.5

if not BASE_URL:
    raise RuntimeError("BASE_URL is required")
if not API_KEYS:
    raise RuntimeError("API_KEYS must not be empty")

# ===== 错误与超时配置 =====
MAX_TRANSIENT_RETRIES = int(getattr(config.settings, "MAX_TRANSIENT_RETRIES", 1))
TRANSIENT_RETRY_BASE_DELAY = 2.0
TRANSIENT_RETRY_MAX_DELAY = 15.0
_stream_retry_state: ContextVar[dict | None] = ContextVar("_stream_retry_state", default=None)


def _is_server_error_status(status_code: int) -> bool:
    return 500 <= status_code < 600


def _build_upstream_timeout() -> httpx.Timeout:
    return httpx.Timeout(
        connect=15.0,
        read=UPSTREAM_READ_TIMEOUT,
        write=60.0,
        pool=30.0,
    )


UPSTREAM_TIMEOUT = _build_upstream_timeout()
UPSTREAM_LIMITS = httpx.Limits(
    max_connections=100,
    max_keepalive_connections=20,
    keepalive_expiry=30.0,
)


def mask_key(api_key: str) -> str:
    if len(api_key) <= 4:
        return "***"
    if len(api_key) <= 8:
        return f"***{api_key[-2:]}"
    return f"**********{api_key[-6:]}"


def _sanitize_log_snippet(text: str | None, max_len: int = 240) -> str:
    collapsed = " ".join((text or "").split())
    if not collapsed:
        return "<empty>"
    if len(collapsed) <= max_len:
        return collapsed
    return f"{collapsed[:max_len]}..."


def _compute_transient_retry_delay(retry_num: int) -> float:
    exponent = max(0, retry_num - 1)
    base = min(TRANSIENT_RETRY_MAX_DELAY, TRANSIENT_RETRY_BASE_DELAY * (2 ** exponent))
    return round(base * random.uniform(0.8, 1.2), 2)


@asynccontextmanager
async def lifespan(app: FastAPI):
    hb_interval = max(0.0, float(SSE_HEARTBEAT_INTERVAL))
    hb_mode = str(SSE_HEARTBEAT_MODE or "comment").strip().lower()
    pre_wait = max(0.0, float(STREAM_PRE_RESPONSE_WAIT))
    logger.info(
        f"Starting up with {len(API_KEYS)} API keys (order: {[mask_key(k) for k in API_KEYS]}), "
        f"sse_heartbeat_interval={hb_interval:g}s, sse_heartbeat_mode={hb_mode}, "
        f"stream_pre_response_wait={pre_wait:g}s, upstream_read_timeout={UPSTREAM_READ_TIMEOUT:g}s"
    )
    app.state.http_client = httpx.AsyncClient(
        timeout=_build_upstream_timeout(),
        limits=UPSTREAM_LIMITS,
    )
    try:
        yield
    finally:
        await app.state.http_client.aclose()


# ===== FastAPI 应用初始化 =====
app = FastAPI(lifespan=lifespan)

# ===== 跨域配置 =====
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def get_http_client() -> tuple[httpx.AsyncClient, bool]:
    client = getattr(app.state, "http_client", None)
    if client is not None and not client.is_closed:
        return client, False
    return httpx.AsyncClient(timeout=_build_upstream_timeout(), limits=UPSTREAM_LIMITS), True


def detect_backend_mode(body: dict) -> str:
    return _detect_backend_mode(body, backend_mode=BACKEND_MODE)


def prepare_chat_body(body: dict) -> dict:
    return _prepare_chat_body(
        body,
        backend_mode=BACKEND_MODE,
        include_thoughts=GEMINI_INCLUDE_THOUGHTS,
    )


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


def _is_anthropic_request(request: Request) -> bool:
    return request.url.path.startswith("/v1/messages")


@app.exception_handler(HTTPException)
async def openai_http_exception_handler(request: Request, exc: HTTPException):
    if _is_anthropic_request(request):
        return JSONResponse(
            status_code=exc.status_code,
            content=build_anthropic_error_payload(exc.status_code, exc.detail),
            headers=exc.headers,
        )
    return JSONResponse(
        status_code=exc.status_code,
        content=build_openai_error_payload(exc.status_code, exc.detail),
        headers=exc.headers,
    )


# ===== 节流状态（基于单调时钟，按 (api_key, model) 独立统计） =====
global_last_send_time: float | None = None
key_last_send_time: dict[tuple[str, str], float] = {}
global_throttle_lock = asyncio.Lock()
key_throttle_locks: OrderedDict[tuple[str, str], asyncio.Lock] = OrderedDict()

# ===== RPM / RPD / TPM 冷却状态（按 (api_key, model) 独立统计） =====
key_rpm_cooldown_until: dict[tuple[str, str], float] = {}  # {(api_key, model): cooldown_expire_timestamp}
key_cooldown_kinds: dict[tuple[str, str], str] = {}       # {(api_key, model): "rpm" | "rpd" | "tpm" | "tpd"}
key_consecutive_429: dict[tuple[str, str], int] = {}      # {(api_key, model): consecutive 429 count}
LONG_COOLDOWN_KINDS = {"rpd", "tpd"}
MAX_SHORT_COOLDOWN_BACKOFF_EXP = 4  # 短冷却连续 429 最多翻倍至 2^4 = 16x (且不超过 RPD_COOLDOWN_SECONDS)


def _normalize_model_label(model: str | None) -> str:
    if not isinstance(model, str):
        return DEFAULT_MODEL_SCOPE
    cleaned = model.strip().lower()
    return cleaned or DEFAULT_MODEL_SCOPE


def _normalize_scope_model(model: str | None) -> str:
    if not RATE_LIMIT_PER_MODEL:
        return DEFAULT_MODEL_SCOPE
    return _normalize_model_label(model)


def normalize_model_name(body: dict | None) -> str:
    if not isinstance(body, dict):
        return DEFAULT_MODEL_SCOPE
    return _normalize_model_label(body.get("model"))


def _format_scope_log(raw_model: str | None, scope_model: str) -> str:
    req_model = _normalize_model_label(raw_model)
    if RATE_LIMIT_PER_MODEL:
        return f"model={scope_model}"
    if req_model != DEFAULT_MODEL_SCOPE:
        return f"scope=account, model={req_model}"
    return "scope=account"


def _get_model_key_cycle(model: str) -> Iterator[str]:
    keys_snapshot = tuple(API_KEYS)
    entry = model_key_cycles.get(model)
    if entry is not None and entry[0] == keys_snapshot:
        model_key_cycles.move_to_end(model)
        return entry[1]
    it = cycle(keys_snapshot)
    model_key_cycles[model] = (keys_snapshot, it)
    model_key_cycles.move_to_end(model)
    while len(model_key_cycles) > MAX_MODEL_SCOPES:
        model_key_cycles.popitem(last=False)
    return it


def _get_throttle_lock(scope: tuple[str, str]) -> asyncio.Lock:
    lock = key_throttle_locks.get(scope)
    if lock is not None:
        key_throttle_locks.move_to_end(scope)
        return lock
    lock = asyncio.Lock()
    key_throttle_locks[scope] = lock
    max_entries = max(MAX_MODEL_SCOPES, len(API_KEYS) * MAX_MODEL_SCOPES)
    if len(key_throttle_locks) > max_entries:
        for oldest_scope in list(key_throttle_locks.keys()):
            if oldest_scope == scope:
                continue
            oldest_lock = key_throttle_locks[oldest_scope]
            if not oldest_lock.locked():
                key_throttle_locks.pop(oldest_scope, None)
                key_last_send_time.pop(oldest_scope, None)
                if len(key_throttle_locks) <= max_entries:
                    break
    return lock

_TPD_WORD_RE = re.compile(r"(?<![a-z0-9])tpd(?![a-z0-9])")
_TPM_WORD_RE = re.compile(r"(?<![a-z0-9])tpm(?![a-z0-9])")
_RPD_WORD_RE = re.compile(r"(?<![a-z0-9])rpd(?![a-z0-9])")
_RPM_WORD_RE = re.compile(r"(?<![a-z0-9])(rpm|rps|qps)(?![a-z0-9])")
_LIMIT_VALUE_RE = re.compile(r"(?<![a-z0-9])limit[:\s=]+(\d[\d,]*)")
_REQUESTED_VALUE_RE = re.compile(r"(?<![a-z0-9])requested[:\s=]+(\d[\d,]*)")


def _is_single_request_oversize(text_lower: str) -> bool:
    if any(k in text_lower for k in [
        "request too large",
        "tokens must be reduced",
        "reduce your prompt",
        "maximum context length",
        "context_length_exceeded",
        "prompt is too long",
        "input is too long",
        "exceeds the maximum number of tokens",
        "token count exceeds",
    ]):
        return True

    limit_match = _LIMIT_VALUE_RE.search(text_lower)
    req_match = _REQUESTED_VALUE_RE.search(text_lower)
    if limit_match and req_match:
        try:
            limit_val = int(limit_match.group(1).replace(",", ""))
            req_val = int(req_match.group(1).replace(",", ""))
            if limit_val > 0 and req_val > limit_val:
                return True
        except ValueError:
            pass
    return False


def classify_429(response_text: str) -> str:
    """
    解析 429 响应体，区分限流类型：
      'request_too_large' - 单次请求超过模型/速率上限（换 key 无效，立即失败）
      'quota_exhausted'   - 账单/硬配额耗尽（换 key 无意义，立即失败）
      'tpd'               - 每日 Token 用量超限（跨项目 key 可能有效，长冷却 + 有限次换 key）
      'tpm'               - 每分钟 Token 用量超限（跨项目 key 可能有效，短冷却 + 有限次换 key）
      'rpd'               - 每日请求数超限（换 key 有效，长冷却）
      'rpm'               - 每分钟/每秒请求频率超限或通用资源限流（换 key 有效，短冷却）
      'unknown'           - 无法判断，不继续轮询，直接将结果返回下游
    """
    text_lower = response_text.lower()

    # 1. 单次请求体本身过大（无论换哪个 Key 都会超限，必须立即终止）
    if _is_single_request_oversize(text_lower):
        return "request_too_large"

    # 2. 每日 Token 限流 (TPD) 优先于 TPM，确保给予长冷却
    if _TPD_WORD_RE.search(text_lower) or any(k in text_lower for k in [
        "tokens per day",
        "tokens_per_day",
        "tokensperday",
        "daily token",
    ]):
        return "tpd"

    # 3. 分钟级 Token 限流 (TPM)，优先于泛化 billing/quota 模板（兼容 Gemini 带计费提示的 TPM 报错）
    if _TPM_WORD_RE.search(text_lower) or any(k in text_lower for k in [
        "tokens per",
        "tokens_per",
        "tokensper",
        "token limit",
        "token quota",
        "input_token",
        "output_token",
        "input token",
        "output token",
    ]):
        return "tpm"

    # 4. 每日请求数限制 (RPD) 优先于 RPM 判断
    if _RPD_WORD_RE.search(text_lower) or any(k in text_lower for k in [
        "requests per day",
        "requests_per_day",
        "requestsperday",
        "requests per 24",
        "daily request",
        "daily limit",
        "requests today",
        "per day",
        "per_day",
    ]):
        return "rpd"

    # 5. 明确的 RPM / 请求频率关键词（兼容 Gemini 的 RPM quota 报错）
    if _RPM_WORD_RE.search(text_lower) or any(k in text_lower for k in [
        "requests per minute",
        "requests_per_minute",
        "requestsperminute",
        "requests per second",
        "requests_per_second",
        "requestspersecond",
        "rate limit",
        "rate_limit_exceeded",
        "too many requests",
        "free_tier_requests",
    ]):
        return "rpm"

    # 6. 明确的账单 / 硬配额耗尽关键词（置于通用 resource_exhausted 之前，避免 Gemini JSON status 覆盖账单报错）
    if any(k in text_lower for k in [
        "insufficient_quota",
        "exceeded your current quota",
        "billing",
        "credit",
        "spending limit",
        "spending_limit",
        "hard limit",
        "hard_limit",
    ]):
        return "quota_exhausted"

    # 7. Gemini 等上游通用的资源耗尽/并发限流文案（如 "Resource has been exhausted (e.g. check quota)."）
    #    此类报错通常为单项目/单 Key 瞬时或配额受限，允许短冷却并切换到下一个 Key
    if any(k in text_lower for k in [
        "resource has been exhausted",
        "resource exhausted",
        "resource_exhausted",
    ]):
        return "rpm"

    return "unknown"


def parse_retry_after_seconds(headers) -> float | None:
    raw = headers.get("retry-after") if headers else None
    if not raw:
        return None
    val = str(raw).strip()
    try:
        seconds = float(val)
        if math.isfinite(seconds) and seconds > 0:
            return seconds
        return None
    except ValueError:
        pass
    try:
        dt = parsedate_to_datetime(val)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        delta = dt.timestamp() - time.time()
        if math.isfinite(delta) and delta > 0:
            return delta
    except (TypeError, ValueError, OverflowError):
        pass
    return None


def _reset_key_429_streak(api_key: str, model: str = DEFAULT_MODEL_SCOPE) -> None:
    norm_model = _normalize_scope_model(model)
    key_consecutive_429.pop((api_key, norm_model), None)


def mark_key_cooldown(
    api_key: str,
    kind: str = "rpm",
    retry_after_seconds: float | None = None,
    model: str = DEFAULT_MODEL_SCOPE,
) -> float:
    """将 (api_key, model) 标记为 RPM/RPD/TPM/TPD 冷却状态，冷却期间尽量避免再次选用"""
    norm_model = _normalize_scope_model(model)
    scope = (api_key, norm_model)
    scope_label = _format_scope_log(model, norm_model)
    default_cooldown = RPD_COOLDOWN_SECONDS if kind in LONG_COOLDOWN_KINDS else RPM_COOLDOWN_SECONDS
    streak = key_consecutive_429.get(scope, 0) + 1

    if retry_after_seconds is not None and retry_after_seconds > 0:
        cooldown = retry_after_seconds
    elif kind not in LONG_COOLDOWN_KINDS and default_cooldown > 0:
        multiplier = 2 ** min(streak - 1, MAX_SHORT_COOLDOWN_BACKOFF_EXP)
        cooldown = default_cooldown * multiplier
        if RPD_COOLDOWN_SECONDS > 0:
            cooldown = min(cooldown, max(default_cooldown, RPD_COOLDOWN_SECONDS))
    else:
        cooldown = default_cooldown

    if cooldown <= 0:
        key_rpm_cooldown_until.pop(scope, None)
        key_cooldown_kinds.pop(scope, None)
        key_consecutive_429.pop(scope, None)
        return 0.0

    now = time.monotonic()
    new_expire = now + cooldown
    existing_expire = key_rpm_cooldown_until.get(scope)
    existing_kind = key_cooldown_kinds.get(scope)

    # 若 (Key, Model) 正处于更长的日级冷却(RPD/TPD)中，不被较短的分钟级冷却覆盖缩短
    if (
        existing_expire is not None
        and existing_expire > now
        and existing_expire > new_expire
        and kind not in LONG_COOLDOWN_KINDS
    ):
        return existing_expire - now

    key_consecutive_429[scope] = streak
    key_rpm_cooldown_until[scope] = new_expire
    if existing_expire is not None and existing_expire > now and existing_kind in LONG_COOLDOWN_KINDS and kind not in LONG_COOLDOWN_KINDS:
        key_cooldown_kinds[scope] = existing_kind
    else:
        key_cooldown_kinds[scope] = kind

    max_entries = max(MAX_MODEL_SCOPES, len(API_KEYS) * MAX_MODEL_SCOPES)
    if len(key_rpm_cooldown_until) > max_entries:
        expired_scopes = [s for s, exp in key_rpm_cooldown_until.items() if exp <= now]
        for s in expired_scopes:
            key_rpm_cooldown_until.pop(s, None)
            key_cooldown_kinds.pop(s, None)
            key_consecutive_429.pop(s, None)
        while len(key_rpm_cooldown_until) > max_entries:
            oldest_scope = min(key_rpm_cooldown_until, key=lambda s: key_rpm_cooldown_until[s])
            key_rpm_cooldown_until.pop(oldest_scope, None)
            key_cooldown_kinds.pop(oldest_scope, None)
            key_consecutive_429.pop(oldest_scope, None)

    streak_info = f", streak={streak}" if streak > 1 else ""
    logger.info(
        f"Key {mask_key(api_key)} ({scope_label}) marked {kind.upper()} cooldown for {cooldown:.1f}s{streak_info}"
    )
    return cooldown


def mark_rpm_cooldown(
    api_key: str,
    retry_after_seconds: float | None = None,
    model: str = DEFAULT_MODEL_SCOPE,
):
    mark_key_cooldown(api_key, kind="rpm", retry_after_seconds=retry_after_seconds, model=model)


def _min_remaining_cooldown_seconds(model: str = DEFAULT_MODEL_SCOPE) -> float:
    if not API_KEYS:
        return 0.0
    norm_model = _normalize_scope_model(model)
    now = time.monotonic()
    return min(
        max(0.0, key_rpm_cooldown_until.get((key, norm_model), 0.0) - now)
        for key in API_KEYS
    )


def _all_keys_in_cooldown(model: str = DEFAULT_MODEL_SCOPE) -> bool:
    if not API_KEYS:
        return False
    norm_model = _normalize_scope_model(model)
    now = time.monotonic()
    return all(
        (expire := key_rpm_cooldown_until.get((key, norm_model))) is not None and now < expire
        for key in API_KEYS
    )


def _has_available_key(excluded_keys: set[str], model: str = DEFAULT_MODEL_SCOPE) -> bool:
    if len(excluded_keys) >= len(API_KEYS):
        return False
    norm_model = _normalize_scope_model(model)
    now = time.monotonic()
    for candidate in API_KEYS:
        if candidate in excluded_keys:
            continue
        expire = key_rpm_cooldown_until.get((candidate, norm_model))
        if expire is None or now >= expire:
            return True
    return False


# ===== 授权验证 =====
async def verify_authorization(authorization: str | None = Header(default=None)) -> str:
    if not authorization:
        logger.error("Missing Authorization header")
        raise HTTPException(status_code=401, detail="Missing Authorization header")
    scheme, sep, token = authorization.strip().partition(" ")
    candidate = token.strip()
    if not sep or scheme.lower() != "bearer" or not candidate:
        logger.error("Invalid Authorization header format")
        raise HTTPException(status_code=401, detail="Invalid Authorization header format")
    if not any(secrets.compare_digest(candidate, allowed) for allowed in ALLOWED_TOKENS):
        logger.error("Invalid token")
        raise HTTPException(status_code=401, detail="Invalid token")
    return candidate


async def verify_anthropic_authorization(
    x_api_key: str | None = Header(default=None, alias="x-api-key"),
    authorization: str | None = Header(default=None),
) -> str:
    candidate: str | None = None
    if x_api_key and x_api_key.strip():
        candidate = x_api_key.strip()
    elif authorization:
        scheme, sep, token = authorization.strip().partition(" ")
        if not sep or scheme.lower() != "bearer" or not token.strip():
            logger.error("Invalid Authorization header format")
            raise HTTPException(status_code=401, detail="Invalid Authorization header format")
        candidate = token.strip()
    else:
        logger.error("Missing x-api-key or Authorization header")
        raise HTTPException(status_code=401, detail="Missing x-api-key or Authorization header")

    if not any(secrets.compare_digest(candidate, allowed) for allowed in ALLOWED_TOKENS):
        logger.error("Invalid Anthropic API token")
        raise HTTPException(status_code=401, detail="Invalid token")
    return candidate


async def parse_json_object_body(request: Request) -> dict:
    try:
        body = await request.json()
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Invalid JSON request body: {exc}")
    if not isinstance(body, dict):
        raise HTTPException(status_code=400, detail="Request body must be a JSON object.")
    return body


def _is_scope_in_cooldown(api_key: str, norm_model: str) -> bool:
    scope = (api_key, norm_model)
    expire = key_rpm_cooldown_until.get(scope)
    if expire is None:
        return False
    if time.monotonic() >= expire:
        key_rpm_cooldown_until.pop(scope, None)
        key_cooldown_kinds.pop(scope, None)
        return False
    return True


# ===== 统一节流（单 (Key, Model) 独立等待 + 全局锁内预约发送槽位） =====
async def enforce_throttle(api_key: str, model: str = DEFAULT_MODEL_SCOPE) -> bool:
    """在请求发送前执行节流；若等待期间该 Key 已进入冷却则返回 False 以跳过发送。"""
    global global_last_send_time

    norm_model = _normalize_scope_model(model)
    scope = (api_key, norm_model)
    scope_label = _format_scope_log(model, norm_model)
    key_lock_item = _get_throttle_lock(scope)
    async with key_lock_item:
        if _is_scope_in_cooldown(api_key, norm_model):
            return False

        if KEY_THROTTLE_INTERVAL > 0 and scope in key_last_send_time:
            now = time.monotonic()
            key_wait = (key_last_send_time[scope] + KEY_THROTTLE_INTERVAL) - now
            if key_wait > 0:
                logger.info(
                    f"Key throttle: waiting {key_wait:.2f}s for key {mask_key(api_key)} ({scope_label})"
                )
                await asyncio.sleep(key_wait)
                if _is_scope_in_cooldown(api_key, norm_model):
                    return False

        async with global_throttle_lock:
            now = time.monotonic()
            send_at = now
            if global_last_send_time is not None and GLOBAL_THROTTLE_INTERVAL > 0:
                send_at = max(send_at, global_last_send_time + GLOBAL_THROTTLE_INTERVAL)
            global_last_send_time = send_at
            global_wait = send_at - now

        if global_wait > 0:
            logger.info(
                f"Global throttle: waiting {global_wait:.2f}s before request with key {mask_key(api_key)} ({scope_label})"
            )
            await asyncio.sleep(global_wait)
            if _is_scope_in_cooldown(api_key, norm_model):
                return False

        key_last_send_time[scope] = time.monotonic()
        return True


async def _pick_next_key(
    excluded_keys: set[str],
    model: str = DEFAULT_MODEL_SCOPE,
) -> str | None:
    if len(excluded_keys) >= len(API_KEYS):
        return None
    norm_model = _normalize_scope_model(model)
    now = time.monotonic()
    async with key_lock:
        cycle_iter = _get_model_key_cycle(norm_model)
        for _ in range(len(API_KEYS)):
            candidate = next(cycle_iter)
            if candidate in excluded_keys:
                continue
            scope = (candidate, norm_model)
            expire = key_rpm_cooldown_until.get(scope)
            if expire is None or now >= expire:
                if expire is not None:
                    key_rpm_cooldown_until.pop(scope, None)
                    key_cooldown_kinds.pop(scope, None)
                return candidate
    return None


def _handle_upstream_error_response(
    status_code: int,
    response_text: str,
    headers,
    api_key: str,
    key_issue_tried: set[str],
    transient_attempts: int,
    tpm_attempts: int,
    rpm_attempts: int,
    is_stream: bool,
    model: str = DEFAULT_MODEL_SCOPE,
) -> tuple[int, int, int, float]:
    """Decide whether to retry (returning updated transient_attempts, tpm_attempts, rpm_attempts, and delay) or raise."""
    prefix = "[Stream] " if is_stream else ""
    norm_model = _normalize_scope_model(model)
    scope_label = _format_scope_log(model, norm_model)

    if status_code == 429:
        kind = classify_429(response_text)
        retry_after_header = headers.get("retry-after") if headers else None
        snippet = _sanitize_log_snippet(response_text)

        if kind == "request_too_large":
            logger.warning(
                f"{prefix}Single request exceeds token/size limit with key {mask_key(api_key)} "
                f"({scope_label}); stopping key rotation: {snippet}"
            )
            raise HTTPException(
                status_code=429,
                detail=response_text or "Request exceeds token limit.",
                headers={"Retry-After": str(retry_after_header)} if retry_after_header else None,
            )

        if kind == "quota_exhausted":
            retry_after_log = f" Retry-After: {retry_after_header}s." if retry_after_header else ""
            logger.warning(
                f"{prefix}Quota/billing exhausted with key {mask_key(api_key)} ({scope_label})."
                f"{retry_after_log} Stopping key rotation: {snippet}"
            )
            raise HTTPException(
                status_code=429,
                detail=response_text or "Quota/billing exhausted.",
                headers={"Retry-After": str(retry_after_header)} if retry_after_header else None,
            )

        if kind in {"tpm", "tpd"}:
            applied_cooldown = mark_key_cooldown(
                api_key,
                kind=kind,
                retry_after_seconds=parse_retry_after_seconds(headers),
                model=model,
            )
            key_issue_tried.add(api_key)
            next_tpm = tpm_attempts + 1
            if next_tpm <= MAX_TPM_KEY_RETRIES and _has_available_key(key_issue_tried, model=model):
                logger.warning(
                    f"{prefix}{kind.upper()} limit reached with key {mask_key(api_key)} "
                    f"({scope_label}, key-switch {next_tpm}/{MAX_TPM_KEY_RETRIES}, "
                    f"{len(key_issue_tried)}/{len(API_KEYS)} keys tried); rotating to next key: {snippet}"
                )
                return transient_attempts, next_tpm, rpm_attempts, 0.0

            logger.warning(
                f"{prefix}{kind.upper()} limit persisted with key {mask_key(api_key)} "
                f"({scope_label}, {len(key_issue_tried)}/{len(API_KEYS)} keys tried, "
                f"max TPM switches={MAX_TPM_KEY_RETRIES}); stopping key rotation: {snippet}"
            )
            fallback_retry_after = (
                str(retry_after_header)
                if retry_after_header
                else (str(math.ceil(applied_cooldown)) if applied_cooldown > 0 else None)
            )
            raise HTTPException(
                status_code=429,
                detail=response_text or (
                    f"Token quota exceeded. Please retry after {fallback_retry_after}s."
                    if fallback_retry_after
                    else "Token quota exceeded."
                ),
                headers={"Retry-After": fallback_retry_after} if fallback_retry_after else None,
            )

        if kind in {"rpm", "rpd"}:
            applied_cooldown = mark_key_cooldown(
                api_key,
                kind=kind,
                retry_after_seconds=parse_retry_after_seconds(headers),
                model=model,
            )
            key_issue_tried.add(api_key)
            next_rpm = rpm_attempts + 1
            if next_rpm <= MAX_RPM_KEY_RETRIES and _has_available_key(key_issue_tried, model=model):
                logger.warning(
                    f"{prefix}{kind.upper()} rate limited with key {mask_key(api_key)} "
                    f"({scope_label}, key-switch {next_rpm}/{MAX_RPM_KEY_RETRIES}, "
                    f"{len(key_issue_tried)}/{len(API_KEYS)} keys tried); rotating to next key: {snippet}"
                )
                return transient_attempts, tpm_attempts, next_rpm, 0.0

            if _all_keys_in_cooldown(model=model):
                logger.warning(
                    f"{prefix}{kind.upper()} rate limited with key {mask_key(api_key)} "
                    f"({scope_label}, {len(key_issue_tried)}/{len(API_KEYS)} keys tried): {snippet}"
                )
                _raise_all_keys_exhausted(is_stream=is_stream, model=model)

            logger.warning(
                f"{prefix}{kind.upper()} rate limit persisted with key {mask_key(api_key)} "
                f"({scope_label}, {len(key_issue_tried)}/{len(API_KEYS)} keys tried, "
                f"max RPM switches={MAX_RPM_KEY_RETRIES}); stopping key rotation: {snippet}"
            )
            fallback_retry_after = (
                str(retry_after_header)
                if retry_after_header
                else (str(math.ceil(applied_cooldown)) if applied_cooldown > 0 else None)
            )
            raise HTTPException(
                status_code=429,
                detail=response_text or (
                    f"Rate limit exceeded. Please retry after {fallback_retry_after}s."
                    if fallback_retry_after
                    else "Rate limit exceeded."
                ),
                headers={"Retry-After": fallback_retry_after} if fallback_retry_after else None,
            )

        logger.warning(
            f"{prefix}Unclassified 429 with key {mask_key(api_key)} ({scope_label}); "
            f"returning upstream response without retrying: {snippet}"
        )
        raise HTTPException(
            status_code=429,
            detail=response_text,
            headers={"Retry-After": str(retry_after_header)} if retry_after_header else None,
        )

    if _is_server_error_status(status_code):
        key_issue_tried.add(api_key)
        next_transient = transient_attempts + 1
        if next_transient <= MAX_TRANSIENT_RETRIES and _has_available_key(key_issue_tried, model=model):
            delay = _compute_transient_retry_delay(next_transient)
            logger.warning(
                f"{prefix}HTTP {status_code} (server error, key-switch {next_transient}/{MAX_TRANSIENT_RETRIES}, "
                f"{len(key_issue_tried)}/{len(API_KEYS)} keys tried, wait {delay:.2f}s) with key {mask_key(api_key)}: "
                f"{_sanitize_log_snippet(response_text)}"
            )
            return next_transient, tpm_attempts, rpm_attempts, delay

        logger.error(
            f"{prefix}HTTP {status_code} persisted with key {mask_key(api_key)} "
            f"({len(key_issue_tried)}/{len(API_KEYS)} keys tried, max retries={MAX_TRANSIENT_RETRIES}): "
            f"{_sanitize_log_snippet(response_text)}"
        )
        raise HTTPException(status_code=status_code, detail=response_text)

    logger.error(
        f"{prefix}Non-recoverable HTTP {status_code} with key {mask_key(api_key)}: "
        f"{response_text[:200]}"
    )
    raise HTTPException(status_code=status_code, detail=response_text)


def _build_rate_limit_http_exception(
    response_text: str,
    headers,
    model: str = DEFAULT_MODEL_SCOPE,
    api_key: str | None = None,
) -> HTTPException:
    retry_after_header = headers.get("retry-after") if headers else None
    fallback_retry_after = str(retry_after_header) if retry_after_header else None
    if not fallback_retry_after and api_key is not None:
        norm_model = _normalize_scope_model(model)
        expire = key_rpm_cooldown_until.get((api_key, norm_model))
        if expire is not None:
            rem = expire - time.monotonic()
            if rem > 0:
                fallback_retry_after = str(math.ceil(rem))
    return HTTPException(
        status_code=429,
        detail=response_text or (
            f"Rate limit exceeded. Please retry after {fallback_retry_after}s."
            if fallback_retry_after
            else "Rate limit exceeded."
        ),
        headers={"Retry-After": fallback_retry_after} if fallback_retry_after else None,
    )


def _raise_all_keys_exhausted(is_stream: bool, model: str = DEFAULT_MODEL_SCOPE) -> NoReturn:
    norm_model = _normalize_scope_model(model)
    min_remaining = _min_remaining_cooldown_seconds(model=norm_model)
    headers = {"Retry-After": str(math.ceil(min_remaining))} if min_remaining > 0 else None
    suffix = " for streaming" if is_stream else ""
    model_info = f" for model '{norm_model}'" if norm_model != DEFAULT_MODEL_SCOPE else ""
    logger.error(f"All {len(API_KEYS)} API keys exhausted{suffix}{model_info}.")
    raise HTTPException(
        status_code=429,
        detail=f"All {len(API_KEYS)} API keys are rate limited{model_info}. Please try again later.",
        headers=headers,
    )


async def _close_stream_resources(
    response,
    client: httpx.AsyncClient | None,
    owns_client: bool,
) -> None:
    with anyio.CancelScope(shield=True):
        try:
            if response is not None:
                await response.aclose()
        finally:
            if owns_client and client is not None:
                await client.aclose()


async def _is_request_disconnected(request: Request | None) -> bool:
    if request is None:
        return False
    checker = getattr(request, "is_disconnected", None)
    if not callable(checker):
        return False
    try:
        return bool(await checker())
    except Exception:
        return False


def _format_stream_error_payload(exc: object) -> dict:
    if isinstance(exc, HTTPException):
        return build_openai_error_payload(exc.status_code, exc.detail)
    err_detail = str(exc) or (
        f"read timeout after {UPSTREAM_READ_TIMEOUT:g}s"
        if isinstance(exc, httpx.ReadTimeout)
        else type(exc).__name__
    )
    status_code = 504 if isinstance(exc, httpx.ReadTimeout) else 502
    return build_openai_error_payload(status_code, f"Streaming interrupted: {err_detail}")


def _format_anthropic_stream_error_payload(exc: object) -> dict:
    if isinstance(exc, HTTPException):
        return build_anthropic_error_payload(exc.status_code, exc.detail)
    err_detail = str(exc) or (
        f"read timeout after {UPSTREAM_READ_TIMEOUT:g}s"
        if isinstance(exc, httpx.ReadTimeout)
        else type(exc).__name__
    )
    status_code = 504 if isinstance(exc, httpx.ReadTimeout) else 502
    return build_anthropic_error_payload(status_code, f"Streaming interrupted: {err_detail}")


def _build_sse_heartbeat_frame(model: str, stream_id: str) -> str:
    mode = str(SSE_HEARTBEAT_MODE or "comment").strip().lower()
    if mode == "empty_delta":
        payload = {
            "id": stream_id,
            "object": "chat.completion.chunk",
            "created": int(time.time()),
            "model": model,
            "choices": [
                {
                    "index": 0,
                    "delta": {},
                    "finish_reason": None,
                }
            ],
        }
        return f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"
    return ": keep-alive\n\n"


async def _run_with_disconnect_cancel(request: Request | None, coro):
    checker = getattr(request, "is_disconnected", None) if request is not None else None
    if not callable(checker):
        return await coro

    task = asyncio.create_task(coro)
    cancelled_for_disconnect = False

    async def watch() -> None:
        nonlocal cancelled_for_disconnect
        while not task.done():
            if await _is_request_disconnected(request):
                cancelled_for_disconnect = True
                if not task.done():
                    task.cancel()
                return
            await asyncio.sleep(CLIENT_DISCONNECT_CHECK_INTERVAL)

    watcher = asyncio.create_task(watch())
    try:
        return await task
    except asyncio.CancelledError:
        if not task.done():
            task.cancel()
        with anyio.CancelScope(shield=True):
            await asyncio.gather(task, return_exceptions=True)
        if cancelled_for_disconnect:
            logger.info("Client disconnected early, aborted upstream request")
            return Response(status_code=499)
        raise
    finally:
        if not watcher.done():
            watcher.cancel()
        with anyio.CancelScope(shield=True):
            await asyncio.gather(watcher, return_exceptions=True)


# ===== 非流式请求的重试处理 =====
async def call_with_retry(path: str, body: dict | None = None, method: str = "POST"):
    """非流式请求：透传 body 到上游 API，自动轮询 Key 并重试"""
    model = normalize_model_name(body)
    scope_label = _format_scope_log(model, _normalize_scope_model(model))
    key_issue_tried: set[str] = set()
    transient_attempts = 0
    tpm_attempts = 0
    rpm_attempts = 0
    attempt = 0
    pending_delay = 0.0
    last_transient_exc: HTTPException | None = None
    last_rate_limit_exc: HTTPException | None = None

    while True:
        api_key = await _pick_next_key(key_issue_tried, model=model)
        if api_key is None:
            break

        if pending_delay > 0:
            await asyncio.sleep(pending_delay)
            pending_delay = 0.0

        attempt += 1
        logger.info(f"Using API key (attempt {attempt}, {scope_label}): {mask_key(api_key)}")
        client, owns_client = get_http_client()

        try:
            if not await enforce_throttle(api_key, model=model):
                logger.info(
                    f"Key {mask_key(api_key)} ({scope_label}) entered cooldown while waiting; skipping request."
                )
                key_issue_tried.add(api_key)
                continue

            url = f"{BASE_URL}{path}"
            headers = {
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
            }
            req_timeout = _build_upstream_timeout()
            if method.upper() == "GET":
                response = await client.get(url, headers=headers, timeout=req_timeout)
            else:
                response = await client.post(url, json=body, headers=headers, timeout=req_timeout)

            if response.status_code == 200:
                _reset_key_429_streak(api_key, model=model)
                logger.info(f"Request successful with key {mask_key(api_key)} ({scope_label})")
                try:
                    return response.json()
                except ValueError as exc:
                    logger.error(f"Upstream returned invalid JSON with key {mask_key(api_key)}: {exc}")
                    raise HTTPException(
                        status_code=502,
                        detail="Invalid JSON response received from upstream.",
                    )

            transient_attempts, tpm_attempts, rpm_attempts, delay = _handle_upstream_error_response(
                response.status_code,
                response.text,
                response.headers,
                api_key,
                key_issue_tried,
                transient_attempts,
                tpm_attempts,
                rpm_attempts,
                is_stream=False,
                model=model,
            )
            if _is_server_error_status(response.status_code):
                last_transient_exc = HTTPException(
                    status_code=response.status_code,
                    detail=response.text,
                )
                last_rate_limit_exc = None
            elif response.status_code == 429:
                last_transient_exc = None
                last_rate_limit_exc = _build_rate_limit_http_exception(
                    response.text,
                    response.headers,
                    model=model,
                    api_key=api_key,
                )
            else:
                last_transient_exc = None
                last_rate_limit_exc = None
            pending_delay = delay

        except HTTPException:
            raise

        except asyncio.CancelledError:
            raise

        except httpx.ReadTimeout as e:
            timeout_detail = str(e) or f"read timeout after {UPSTREAM_READ_TIMEOUT:g}s"
            logger.error(
                f"Upstream read timeout ({UPSTREAM_READ_TIMEOUT:g}s) with key {mask_key(api_key)}: {timeout_detail}"
            )
            raise HTTPException(status_code=504, detail=f"Upstream request timed out: {timeout_detail}")

        except Exception as e:
            key_issue_tried.add(api_key)
            transient_attempts += 1
            err_detail = str(e) or type(e).__name__
            err_exc = HTTPException(status_code=502, detail=f"Upstream request failed: {err_detail}")
            logger.error(f"Unexpected error with key {mask_key(api_key)}: {err_detail}")
            if transient_attempts > MAX_TRANSIENT_RETRIES or not _has_available_key(key_issue_tried, model=model):
                raise err_exc
            last_transient_exc = err_exc
            last_rate_limit_exc = None
            pending_delay = _compute_transient_retry_delay(transient_attempts)

        finally:
            if owns_client:
                with anyio.CancelScope(shield=True):
                    await client.aclose()

    if last_transient_exc is not None:
        raise last_transient_exc
    if last_rate_limit_exc is not None and not _all_keys_in_cooldown(model=model):
        raise last_rate_limit_exc
    _raise_all_keys_exhausted(is_stream=False, model=model)


# ===== 流式请求的重试处理 =====
async def call_streaming_with_retry(path: str, body: dict):
    """流式请求：透传 body 到上游 API，返回 (response, client, owns_client, api_key)"""
    model = normalize_model_name(body)
    scope_label = _format_scope_log(model, _normalize_scope_model(model))
    shared_state = _stream_retry_state.get()
    if shared_state is not None:
        key_issue_tried: set[str] = shared_state["key_issue_tried"]
        transient_attempts: int = shared_state["transient_attempts"]
        tpm_attempts: int = shared_state["tpm_attempts"]
        rpm_attempts: int = shared_state["rpm_attempts"]
        attempt: int = shared_state["attempt"]
        pending_delay: float = shared_state["pending_delay"]
        last_transient_exc: HTTPException | None = shared_state["last_transient_exc"]
        last_rate_limit_exc: HTTPException | None = shared_state["last_rate_limit_exc"]
    else:
        key_issue_tried = set()
        transient_attempts = 0
        tpm_attempts = 0
        rpm_attempts = 0
        attempt = 0
        pending_delay = 0.0
        last_transient_exc = None
        last_rate_limit_exc = None

    def _sync_shared_state() -> None:
        if shared_state is not None:
            shared_state["transient_attempts"] = transient_attempts
            shared_state["tpm_attempts"] = tpm_attempts
            shared_state["rpm_attempts"] = rpm_attempts
            shared_state["attempt"] = attempt
            shared_state["pending_delay"] = pending_delay
            shared_state["last_transient_exc"] = last_transient_exc
            shared_state["last_rate_limit_exc"] = last_rate_limit_exc

    while True:
        api_key = await _pick_next_key(key_issue_tried, model=model)
        if api_key is None:
            break

        if pending_delay > 0:
            await asyncio.sleep(pending_delay)
            pending_delay = 0.0
            _sync_shared_state()

        attempt += 1
        _sync_shared_state()
        logger.info(f"Using API key (stream, attempt {attempt}, {scope_label}): {mask_key(api_key)}")
        client, owns_client = get_http_client()
        response = None

        try:
            if not await enforce_throttle(api_key, model=model):
                await _close_stream_resources(response, client, owns_client)
                logger.info(
                    f"Key {mask_key(api_key)} ({scope_label}) entered cooldown while waiting; skipping streaming request."
                )
                key_issue_tried.add(api_key)
                continue

            url = f"{BASE_URL}{path}"
            request = client.build_request(
                "POST",
                url,
                json=body,
                headers={
                    "Authorization": f"Bearer {api_key}",
                    "Content-Type": "application/json",
                },
                timeout=_build_upstream_timeout(),
            )
            response = await client.send(request, stream=True)

            if response.status_code == 200:
                _reset_key_429_streak(api_key, model=model)
                logger.info(f"Streaming request successful with key {mask_key(api_key)} ({scope_label})")
                pending_delay = 0.0
                last_transient_exc = None
                last_rate_limit_exc = None
                _sync_shared_state()
                return response, client, owns_client, api_key

            status_code = response.status_code
            resp_headers = response.headers
            error_body = await response.aread()
            await _close_stream_resources(response, client, owns_client)
            response = None
            owns_client = False
            error_text = error_body.decode(errors="replace")

            transient_attempts, tpm_attempts, rpm_attempts, delay = _handle_upstream_error_response(
                status_code,
                error_text,
                resp_headers,
                api_key,
                key_issue_tried,
                transient_attempts,
                tpm_attempts,
                rpm_attempts,
                is_stream=True,
                model=model,
            )
            if _is_server_error_status(status_code):
                last_transient_exc = HTTPException(status_code=status_code, detail=error_text)
                last_rate_limit_exc = None
            elif status_code == 429:
                last_transient_exc = None
                last_rate_limit_exc = _build_rate_limit_http_exception(
                    error_text,
                    resp_headers,
                    model=model,
                    api_key=api_key,
                )
            else:
                last_transient_exc = None
                last_rate_limit_exc = None
            pending_delay = delay
            _sync_shared_state()

        except HTTPException:
            _sync_shared_state()
            await _close_stream_resources(response, client, owns_client)
            raise

        except httpx.ReadTimeout as e:
            _sync_shared_state()
            await _close_stream_resources(response, client, owns_client)
            timeout_detail = str(e) or f"read timeout after {UPSTREAM_READ_TIMEOUT:g}s"
            logger.error(
                f"[Stream] Upstream read timeout ({UPSTREAM_READ_TIMEOUT:g}s) with key {mask_key(api_key)}: {timeout_detail}"
            )
            raise HTTPException(status_code=504, detail=f"Upstream streaming request timed out: {timeout_detail}")

        except asyncio.CancelledError:
            _sync_shared_state()
            await _close_stream_resources(response, client, owns_client)
            raise

        except Exception as e:
            await _close_stream_resources(response, client, owns_client)
            key_issue_tried.add(api_key)
            transient_attempts += 1
            err_detail = str(e) or type(e).__name__
            err_exc = HTTPException(status_code=502, detail=f"Upstream streaming request failed: {err_detail}")
            logger.error(f"Unexpected streaming error with key {mask_key(api_key)}: {err_detail}")
            if transient_attempts > MAX_TRANSIENT_RETRIES or not _has_available_key(key_issue_tried, model=model):
                _sync_shared_state()
                raise err_exc
            last_transient_exc = err_exc
            last_rate_limit_exc = None
            pending_delay = _compute_transient_retry_delay(transient_attempts)
            _sync_shared_state()

    _sync_shared_state()
    if last_transient_exc is not None:
        raise last_transient_exc
    if last_rate_limit_exc is not None and not _all_keys_in_cooldown(model=model):
        raise last_rate_limit_exc
    _raise_all_keys_exhausted(is_stream=True, model=model)


async def _stream_chat_completion_response(
    request: Request,
    body: dict,
    is_gemini: bool,
    anthropic_model: str | None = None,
) -> Response:
    is_anthropic = anthropic_model is not None
    queue: asyncio.Queue[tuple[str, object]] = asyncio.Queue()
    stream_started_at = time.monotonic()
    stream_model = normalize_model_name(body)
    heartbeat_model = body.get("model") if isinstance(body.get("model"), str) else ""
    stream_id = f"chatcmpl-hb-{secrets.token_hex(8)}"
    heartbeat_interval = max(0.0, float(SSE_HEARTBEAT_INTERVAL))
    heartbeat_mode = str(SSE_HEARTBEAT_MODE or "comment").strip().lower()
    pre_wait = max(0.0, float(STREAM_PRE_RESPONSE_WAIT))
    if heartbeat_interval > 0:
        pre_wait = min(pre_wait, heartbeat_interval)
    heartbeats_sent = 0
    disconnect_reason: str | None = None

    async def upstream_runner() -> None:
        retry_state = {
            "key_issue_tried": set(),
            "transient_attempts": 0,
            "tpm_attempts": 0,
            "rpm_attempts": 0,
            "attempt": 0,
            "pending_delay": 0.0,
            "last_transient_exc": None,
            "last_rate_limit_exc": None,
        }
        has_emitted_data = False
        state_token = _stream_retry_state.set(retry_state)

        try:
            while True:
                response = None
                client = None
                owns_client = False
                used_api_key: str | None = None
                pending_tool_calls: dict[tuple[int, int], dict] = {}
                stream_state: dict = {}
                event_lines: list[str] = []
                anthropic_converter = (
                    AnthropicStreamConverter(anthropic_model) if is_anthropic else None
                )

                try:
                    response, client, owns_client, used_api_key = await call_streaming_with_retry(
                        "/chat/completions", body
                    )

                    async for line in response.aiter_lines():
                        if line:
                            if is_gemini:
                                line = process_stream_line_for_gemini(
                                    line, pending_tool_calls, stream_state
                                )
                            elif line.startswith("data:") and line[5:].strip() == "[DONE]":
                                stream_state["saw_done"] = True

                            if anthropic_converter is not None:
                                if line.startswith("data:"):
                                    for frame in anthropic_converter.process_openai_line(line):
                                        has_emitted_data = True
                                        await queue.put(("chunk", frame))
                                continue

                            event_lines.append(line)
                        elif event_lines:
                            if any(not item.startswith(":") for item in event_lines):
                                has_emitted_data = True
                                await queue.put(("chunk", "\n".join(event_lines) + "\n\n"))
                            else:
                                await queue.put(("comment", "\n".join(event_lines) + "\n\n"))
                            event_lines.clear()

                    if anthropic_converter is not None:
                        for frame in anthropic_converter.finish():
                            has_emitted_data = True
                            await queue.put(("chunk", frame))
                        stream_state["saw_done"] = True
                    elif event_lines:
                        if any(not item.startswith(":") for item in event_lines):
                            has_emitted_data = True
                            await queue.put(("chunk", "\n".join(event_lines) + "\n\n"))
                        else:
                            await queue.put(("comment", "\n".join(event_lines) + "\n\n"))
                        event_lines.clear()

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
                        if (
                            not stream_state.get("saw_content")
                            and not stream_state.get("saw_tool_calls")
                        ):
                            logger.warning(
                                "Gemini stream finished with empty content and no tool_calls "
                                f"(finish_reasons={stream_state.get('finish_reasons', [])})"
                            )

                    logger.info(f"Streaming completely finished with key {mask_key(used_api_key)}")
                    await queue.put(("eof", bool(stream_state.get("saw_done"))))
                    return

                except asyncio.CancelledError:
                    if is_gemini and used_api_key is not None:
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
                    elapsed = time.monotonic() - stream_started_at
                    diag_parts = [
                        f"elapsed={elapsed:.2f}s",
                        f"heartbeats={heartbeats_sent}",
                        f"hb_interval={heartbeat_interval:g}s",
                        f"hb_mode={heartbeat_mode}",
                    ]
                    if disconnect_reason:
                        diag_parts.insert(0, f"reason={disconnect_reason}")
                    if used_api_key is not None:
                        diag_parts.append(f"key={mask_key(used_api_key)}")
                    logger.info(
                        f"Client disconnected early, aborted upstream request ({', '.join(diag_parts)})"
                    )
                    raise

                except HTTPException as exc:
                    await queue.put(("error", exc))
                    return

                except httpx.ReadTimeout as exc:
                    timeout_detail = str(exc) or f"read timeout after {UPSTREAM_READ_TIMEOUT:g}s"
                    key_info = f" with key {mask_key(used_api_key)}" if used_api_key else ""
                    logger.error(
                        f"[Stream] Upstream read timeout ({UPSTREAM_READ_TIMEOUT:g}s){key_info}: {timeout_detail}"
                    )
                    if event_lines:
                        if any(not item.startswith(":") for item in event_lines):
                            has_emitted_data = True
                            await queue.put(("chunk", "\n".join(event_lines) + "\n\n"))
                        else:
                            await queue.put(("comment", "\n".join(event_lines) + "\n\n"))
                        event_lines.clear()
                    if has_emitted_data:
                        await queue.put(("error", exc))
                    else:
                        await queue.put(
                            (
                                "error",
                                HTTPException(
                                    status_code=504,
                                    detail=f"Upstream streaming request timed out: {timeout_detail}",
                                ),
                            )
                        )
                    return

                except httpx.TransportError as exc:
                    if used_api_key is not None:
                        retry_state["key_issue_tried"].add(used_api_key)
                    next_transient = retry_state["transient_attempts"] + 1
                    if (
                        not has_emitted_data
                        and next_transient <= MAX_TRANSIENT_RETRIES
                        and _has_available_key(retry_state["key_issue_tried"], model=stream_model)
                    ):
                        retry_state["transient_attempts"] = next_transient
                        delay = _compute_transient_retry_delay(next_transient)
                        err_detail = str(exc) or type(exc).__name__
                        retry_state["last_transient_exc"] = HTTPException(
                            status_code=502,
                            detail=f"Upstream streaming request failed: {err_detail}",
                        )
                        retry_state["last_rate_limit_exc"] = None
                        retry_state["pending_delay"] = delay
                        key_info = f" with key {mask_key(used_api_key)}" if used_api_key else ""
                        logger.warning(
                            f"[Stream] Pre-chunk transport error "
                            f"(key-switch {next_transient}/{MAX_TRANSIENT_RETRIES}, "
                            f"{len(retry_state['key_issue_tried'])}/{len(API_KEYS)} keys tried, wait {delay:.2f}s)"
                            f"{key_info}: {exc}"
                        )
                        await _close_stream_resources(response, client, owns_client)
                        response = None
                        client = None
                        owns_client = False
                        continue

                    err_detail = str(exc) or type(exc).__name__
                    logger.error(f"Error during streaming: {err_detail}")
                    if event_lines:
                        if any(not item.startswith(":") for item in event_lines):
                            has_emitted_data = True
                            await queue.put(("chunk", "\n".join(event_lines) + "\n\n"))
                        else:
                            await queue.put(("comment", "\n".join(event_lines) + "\n\n"))
                        event_lines.clear()
                    if has_emitted_data:
                        await queue.put(("error", exc))
                    else:
                        await queue.put(
                            (
                                "error",
                                HTTPException(
                                    status_code=502,
                                    detail=f"Upstream streaming request failed: {err_detail}",
                                ),
                            )
                        )
                    return

                except Exception as exc:
                    err_detail = str(exc) or type(exc).__name__
                    logger.error(f"Error during streaming: {err_detail}")
                    if event_lines:
                        if any(not item.startswith(":") for item in event_lines):
                            has_emitted_data = True
                            await queue.put(("chunk", "\n".join(event_lines) + "\n\n"))
                        else:
                            await queue.put(("comment", "\n".join(event_lines) + "\n\n"))
                        event_lines.clear()
                    await queue.put(("error", exc))
                    return

                finally:
                    await _close_stream_resources(response, client, owns_client)
        finally:
            _stream_retry_state.reset(state_token)

    upstream_task = asyncio.create_task(upstream_runner())
    upstream_cancel_requested = False
    disconnected_by_watch = False

    def cancel_upstream() -> None:
        nonlocal upstream_cancel_requested
        if not upstream_cancel_requested and not upstream_task.done():
            upstream_cancel_requested = True
            upstream_task.cancel()

    has_disconnect_checker = callable(getattr(request, "is_disconnected", None))

    async def watch_client_disconnect() -> None:
        nonlocal disconnected_by_watch, disconnect_reason
        while not upstream_task.done():
            if await _is_request_disconnected(request):
                disconnected_by_watch = True
                if disconnect_reason is None:
                    disconnect_reason = "watch_poll"
                cancel_upstream()
                return
            await asyncio.sleep(CLIENT_DISCONNECT_CHECK_INTERVAL)

    disconnect_task = (
        asyncio.create_task(watch_client_disconnect()) if has_disconnect_checker else None
    )

    get_task: asyncio.Task[tuple[str, object]] | None = None
    initial_item: tuple[str, object] | None = None
    send_initial_keepalive = False

    if pre_wait > 0:
        get_task = asyncio.create_task(queue.get())
        deadline = time.monotonic() + pre_wait
        done: set[asyncio.Task] = set()
        try:
            while True:
                wait_tasks: set[asyncio.Task] = {get_task}
                if disconnect_task is not None and not disconnect_task.done():
                    wait_tasks.add(disconnect_task)
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    done = set()
                    break
                done, _ = await asyncio.wait(
                    wait_tasks,
                    timeout=remaining,
                    return_when=asyncio.FIRST_COMPLETED,
                )
                if disconnect_task is not None and disconnect_task in done and disconnected_by_watch:
                    break
                if get_task in done:
                    break
                if disconnect_task is not None and disconnect_task in done:
                    continue
                break
        except BaseException:
            if disconnect_reason is None:
                disconnect_reason = "pre_wait_cancelled"
            cancel_upstream()
            if disconnect_task is not None and not disconnect_task.done():
                disconnect_task.cancel()
            if not get_task.done():
                get_task.cancel()
            with anyio.CancelScope(shield=True):
                abort_tasks: list[asyncio.Task] = [upstream_task, get_task]
                if disconnect_task is not None:
                    abort_tasks.append(disconnect_task)
                await asyncio.gather(*abort_tasks, return_exceptions=True)
            raise

        if disconnect_task is not None and disconnect_task in done and disconnected_by_watch:
            cancel_upstream()
            if not get_task.done():
                get_task.cancel()
            with anyio.CancelScope(shield=True):
                await asyncio.gather(upstream_task, get_task, disconnect_task, return_exceptions=True)
            return Response(status_code=499)

        if get_task in done:
            initial_item = get_task.result()
            get_task = None
            if initial_item[0] == "error":
                err = initial_item[1]
                if disconnect_task is not None and not disconnect_task.done():
                    disconnect_task.cancel()
                with anyio.CancelScope(shield=True):
                    err_tasks: list[asyncio.Task] = [upstream_task]
                    if disconnect_task is not None:
                        err_tasks.append(disconnect_task)
                    await asyncio.gather(*err_tasks, return_exceptions=True)
                if isinstance(err, HTTPException):
                    raise err
                logger.error(f"Streaming setup error: {err}")
                raise HTTPException(status_code=500, detail="Unexpected streaming error.")
            if initial_item[0] == "comment" and heartbeat_interval > 0 and heartbeat_mode == "empty_delta":
                send_initial_keepalive = True
        else:
            send_initial_keepalive = heartbeat_interval > 0
    else:
        send_initial_keepalive = heartbeat_interval > 0

    async def generate():
        nonlocal get_task, heartbeats_sent, disconnect_reason
        client_disconnected = False
        saw_done_sent = False
        try:
            if send_initial_keepalive:
                if await _is_request_disconnected(request):
                    client_disconnected = True
                    if disconnect_reason is None:
                        disconnect_reason = "initial_heartbeat_check"
                    cancel_upstream()
                    return
                heartbeats_sent += 1
                yield (
                    build_anthropic_ping_frame()
                    if is_anthropic
                    else _build_sse_heartbeat_frame(heartbeat_model, stream_id)
                )

            if initial_item is not None:
                kind, payload = initial_item
                if kind == "eof":
                    saw_done_sent = bool(payload)
                    return
                if kind == "error":
                    if is_anthropic:
                        err_payload = _format_anthropic_stream_error_payload(payload)
                        yield format_anthropic_sse("error", err_payload)
                    else:
                        err_payload = _format_stream_error_payload(payload)
                        yield f"data: {json.dumps(err_payload, ensure_ascii=False)}\n\n"
                    return
                yield payload

            next_heartbeat_at = (
                time.monotonic() + heartbeat_interval if heartbeat_interval > 0 else None
            )
            while True:
                if disconnected_by_watch:
                    client_disconnected = True
                    cancel_upstream()
                    break

                if get_task is None:
                    get_task = asyncio.create_task(queue.get())

                wait_tasks_inner: set[asyncio.Task] = {get_task}
                if disconnect_task is not None and not disconnect_task.done():
                    wait_tasks_inner.add(disconnect_task)

                timeout = (
                    max(0.0, next_heartbeat_at - time.monotonic())
                    if next_heartbeat_at is not None
                    else None
                )
                done, _ = await asyncio.wait(
                    wait_tasks_inner,
                    timeout=timeout,
                    return_when=asyncio.FIRST_COMPLETED,
                )

                if disconnect_task is not None and disconnect_task in done and disconnected_by_watch:
                    client_disconnected = True
                    cancel_upstream()
                    break

                if get_task in done:
                    kind, payload = get_task.result()
                    get_task = None

                    if kind == "eof":
                        saw_done_sent = bool(payload)
                        break
                    if kind == "error":
                        if is_anthropic:
                            err_payload = _format_anthropic_stream_error_payload(payload)
                            yield format_anthropic_sse("error", err_payload)
                        else:
                            err_payload = _format_stream_error_payload(payload)
                            yield f"data: {json.dumps(err_payload, ensure_ascii=False)}\n\n"
                        break
                    yield payload
                    if heartbeat_interval > 0 and (kind != "comment" or heartbeat_mode != "empty_delta"):
                        next_heartbeat_at = time.monotonic() + heartbeat_interval
                    continue

                if disconnect_task is not None and disconnect_task in done:
                    continue

                if await _is_request_disconnected(request):
                    client_disconnected = True
                    if disconnect_reason is None:
                        disconnect_reason = "heartbeat_check"
                    cancel_upstream()
                    break
                if heartbeat_interval > 0:
                    heartbeats_sent += 1
                    yield (
                        build_anthropic_ping_frame()
                        if is_anthropic
                        else _build_sse_heartbeat_frame(heartbeat_model, stream_id)
                    )
                    next_heartbeat_at = time.monotonic() + heartbeat_interval

        except (GeneratorExit, asyncio.CancelledError):
            client_disconnected = True
            if disconnect_reason is None:
                disconnect_reason = "stream_cancelled"
            cancel_upstream()
            raise
        finally:
            if disconnect_task is not None and not disconnect_task.done():
                disconnect_task.cancel()
            if get_task is not None and not get_task.done():
                get_task.cancel()
            if disconnect_reason is None and not upstream_task.done():
                disconnect_reason = "stream_closed"
            cancel_upstream()
            with anyio.CancelScope(shield=True):
                cleanup_tasks: list[asyncio.Task] = [upstream_task]
                if get_task is not None:
                    cleanup_tasks.append(get_task)
                if disconnect_task is not None:
                    cleanup_tasks.append(disconnect_task)
                await asyncio.gather(*cleanup_tasks, return_exceptions=True)

            if not is_anthropic and not client_disconnected and not saw_done_sent:
                try:
                    yield "data: [DONE]\n\n"
                except (GeneratorExit, asyncio.CancelledError):
                    client_disconnected = True

    return StreamingResponse(
        content=generate(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )


# ===== 模型列表 =====
@app.get("/v1/models")
async def list_models(request: Request, _: str = Depends(verify_authorization)):
    return await _run_with_disconnect_cancel(request, call_with_retry("/models", method="GET"))


# ===== Chat Completions（透传模式） =====
@app.post("/v1/chat/completions")
async def chat_completion(request: Request, _: str = Depends(verify_authorization)):
    body = await parse_json_object_body(request)
    raw_stream = body.get("stream", False)
    if raw_stream is None:
        is_stream = False
    elif isinstance(raw_stream, bool):
        is_stream = raw_stream
    else:
        raise HTTPException(status_code=400, detail="'stream' must be a boolean.")

    is_gemini = detect_backend_mode(body) == "gemini"
    body = prepare_chat_body(body)

    if is_stream:
        return await _stream_chat_completion_response(request, body, is_gemini)

    result = await _run_with_disconnect_cancel(
        request, call_with_retry("/chat/completions", body)
    )
    if isinstance(result, Response):
        return result
    if is_gemini and isinstance(result, dict):
        normalize_and_cache_gemini_response(result)
    return result


# ===== Anthropic Messages API（兼容 Claude Code） =====
@app.post("/v1/messages")
async def anthropic_messages(
    request: Request,
    _: str = Depends(verify_anthropic_authorization),
):
    body = await parse_json_object_body(request)
    if not isinstance(body.get("messages"), list) or not body["messages"]:
        raise HTTPException(status_code=400, detail="'messages' must be a non-empty list.")

    raw_stream = body.get("stream", False)
    if raw_stream is None:
        is_stream = False
    elif isinstance(raw_stream, bool):
        is_stream = raw_stream
    else:
        raise HTTPException(status_code=400, detail="'stream' must be a boolean.")

    openai_body, requested_model = anthropic_to_openai_request(
        body,
        model_map=ANTHROPIC_MODEL_MAP,
    )
    is_gemini = detect_backend_mode(openai_body) == "gemini"
    openai_body = prepare_chat_body(openai_body)

    if is_stream:
        return await _stream_chat_completion_response(
            request,
            openai_body,
            is_gemini,
            anthropic_model=requested_model,
        )

    result = await _run_with_disconnect_cancel(
        request, call_with_retry("/chat/completions", openai_body)
    )
    if isinstance(result, Response):
        return result
    if is_gemini and isinstance(result, dict):
        normalize_and_cache_gemini_response(result)
    if isinstance(result, dict):
        return openai_to_anthropic_response(result, requested_model)
    return result


@app.post("/v1/messages/count_tokens")
async def anthropic_count_tokens(
    request: Request,
    _: str = Depends(verify_anthropic_authorization),
):
    body = await parse_json_object_body(request)
    return {"input_tokens": estimate_anthropic_input_tokens(body)}


# ===== Embeddings（透传模式） =====
@app.post("/v1/embeddings")
async def embedding(request: Request, _: str = Depends(verify_authorization)):
    body = await parse_json_object_body(request)
    return await _run_with_disconnect_cancel(request, call_with_retry("/embeddings", body))


# ===== 健康检查（无需鉴权） =====
@app.get("/health")
async def health_check():
    logger.debug("Health check endpoint called")
    return {"status": "healthy"}


# ===== 启动入口 =====
if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
