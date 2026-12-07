import asyncio
from collections import OrderedDict
from collections.abc import Iterator
from contextlib import asynccontextmanager
from datetime import timezone
from email.utils import parsedate_to_datetime
from itertools import cycle
import json
import logging
import math
import re
import secrets
import time
from typing import NoReturn

from fastapi import Depends, FastAPI, Header, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse
import httpx
import uvicorn

from app import config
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
API_KEYS = config.settings.API_KEYS
ALLOWED_TOKENS = config.settings.ALLOWED_TOKENS
DEFAULT_MODEL_SCOPE = "__default__"
MAX_MODEL_SCOPES = 1024
model_key_cycles: OrderedDict[str, tuple[tuple[str, ...], Iterator[str]]] = OrderedDict()
key_lock = asyncio.Lock()
GLOBAL_THROTTLE_INTERVAL = config.settings.GLOBAL_THROTTLE_INTERVAL
KEY_THROTTLE_INTERVAL = config.settings.KEY_THROTTLE_INTERVAL
RPM_COOLDOWN_SECONDS = config.settings.RPM_COOLDOWN_SECONDS
RPD_COOLDOWN_SECONDS = config.settings.RPD_COOLDOWN_SECONDS
MAX_TPM_KEY_RETRIES = config.settings.MAX_TPM_KEY_RETRIES
RATE_LIMIT_PER_MODEL = bool(getattr(config.settings, "RATE_LIMIT_PER_MODEL", True))
BASE_URL = config.settings.BASE_URL.rstrip("/")
BACKEND_MODE = getattr(config.settings, "BACKEND_MODE", None)
GEMINI_INCLUDE_THOUGHTS = bool(getattr(config.settings, "GEMINI_INCLUDE_THOUGHTS", False))
UPSTREAM_READ_TIMEOUT = float(getattr(config.settings, "UPSTREAM_READ_TIMEOUT", 300.0))

if not BASE_URL:
    raise RuntimeError("BASE_URL is required")
if not API_KEYS:
    raise RuntimeError("API_KEYS must not be empty")

# ===== 错误与超时配置 =====
RETRY_TRANSIENT = {500, 502, 503, 504}  # 上游临时性故障，有限次重试
MAX_TRANSIENT_RETRIES = 2
TRANSIENT_RETRY_DELAY = 1.0
UPSTREAM_TIMEOUT = httpx.Timeout(
    connect=15.0,
    read=UPSTREAM_READ_TIMEOUT,
    write=30.0,
    pool=15.0,
)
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


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.http_client = httpx.AsyncClient(
        timeout=UPSTREAM_TIMEOUT,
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
    return httpx.AsyncClient(timeout=UPSTREAM_TIMEOUT, limits=UPSTREAM_LIMITS), True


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


@app.exception_handler(HTTPException)
async def openai_http_exception_handler(request: Request, exc: HTTPException):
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
LONG_COOLDOWN_KINDS = {"rpd", "tpd"}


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


def mark_key_cooldown(
    api_key: str,
    kind: str = "rpm",
    retry_after_seconds: float | None = None,
    model: str = DEFAULT_MODEL_SCOPE,
):
    """将 (api_key, model) 标记为 RPM/RPD/TPM/TPD 冷却状态，冷却期间尽量避免再次选用"""
    norm_model = _normalize_scope_model(model)
    scope = (api_key, norm_model)
    scope_label = _format_scope_log(model, norm_model)
    default_cooldown = RPD_COOLDOWN_SECONDS if kind in LONG_COOLDOWN_KINDS else RPM_COOLDOWN_SECONDS
    cooldown = (
        retry_after_seconds
        if retry_after_seconds is not None and retry_after_seconds > 0
        else default_cooldown
    )
    if cooldown <= 0:
        key_rpm_cooldown_until.pop(scope, None)
        key_cooldown_kinds.pop(scope, None)
        return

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
        return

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
        while len(key_rpm_cooldown_until) > max_entries:
            oldest_scope = min(key_rpm_cooldown_until, key=lambda s: key_rpm_cooldown_until[s])
            key_rpm_cooldown_until.pop(oldest_scope, None)
            key_cooldown_kinds.pop(oldest_scope, None)

    logger.info(
        f"Key {mask_key(api_key)} ({scope_label}) marked {kind.upper()} cooldown for {cooldown:.1f}s"
    )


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


async def parse_json_object_body(request: Request) -> dict:
    try:
        body = await request.json()
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Invalid JSON request body: {exc}")
    if not isinstance(body, dict):
        raise HTTPException(status_code=400, detail="Request body must be a JSON object.")
    return body


# ===== 统一节流（单 (Key, Model) 独立等待 + 全局锁内预约发送槽位） =====
async def enforce_throttle(api_key: str, model: str = DEFAULT_MODEL_SCOPE):
    """在请求发送前执行节流：单 (Key, Model) 冷却不阻塞其他 Key 或其他模型，全局仅在锁内预约槽位"""
    global global_last_send_time

    norm_model = _normalize_scope_model(model)
    scope = (api_key, norm_model)
    scope_label = _format_scope_log(model, norm_model)
    key_lock_item = _get_throttle_lock(scope)
    async with key_lock_item:
        if KEY_THROTTLE_INTERVAL > 0 and scope in key_last_send_time:
            now = time.monotonic()
            key_wait = (key_last_send_time[scope] + KEY_THROTTLE_INTERVAL) - now
            if key_wait > 0:
                logger.info(
                    f"Key throttle: waiting {key_wait:.2f}s for key {mask_key(api_key)} ({scope_label})"
                )
                await asyncio.sleep(key_wait)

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

        key_last_send_time[scope] = time.monotonic()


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
        cooled_candidates: list[tuple[str, str, float]] = []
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
            cooled_candidates.append((candidate, key_cooldown_kinds.get(scope, "rpm"), expire))

        if cooled_candidates:
            # 仅对处于短冷却(RPM/TPM)的候选做最快恢复兜底；若所有剩余 Key 均为长冷却(RPD/TPD)，则快速失败
            short_candidates = [
                item for item in cooled_candidates if item[1] not in LONG_COOLDOWN_KINDS
            ]
            if short_candidates:
                return min(short_candidates, key=lambda item: item[2])[0]
    return None


def _handle_upstream_error_response(
    status_code: int,
    response_text: str,
    headers,
    api_key: str,
    key_issue_tried: set[str],
    transient_attempts: int,
    tpm_attempts: int,
    is_stream: bool,
    model: str = DEFAULT_MODEL_SCOPE,
) -> tuple[int, int, float]:
    """Decide whether to retry (returning updated transient_attempts, tpm_attempts, and delay) or raise."""
    prefix = "[Stream] " if is_stream else ""
    norm_model = _normalize_scope_model(model)
    scope_label = _format_scope_log(model, norm_model)

    if status_code == 429:
        kind = classify_429(response_text)
        retry_after_header = headers.get("retry-after") if headers else None

        if kind == "request_too_large":
            logger.warning(
                f"{prefix}Single request exceeds token/size limit with key {mask_key(api_key)} "
                f"({scope_label}); stopping key rotation."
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
                f"{retry_after_log} Stopping key rotation."
            )
            raise HTTPException(
                status_code=429,
                detail=response_text or "Quota/billing exhausted.",
                headers={"Retry-After": str(retry_after_header)} if retry_after_header else None,
            )

        if kind in {"tpm", "tpd"}:
            mark_key_cooldown(
                api_key,
                kind=kind,
                retry_after_seconds=parse_retry_after_seconds(headers),
                model=model,
            )
            key_issue_tried.add(api_key)
            next_tpm = tpm_attempts + 1
            if next_tpm <= MAX_TPM_KEY_RETRIES and len(key_issue_tried) < len(API_KEYS):
                logger.warning(
                    f"{prefix}{kind.upper()} limit reached with key {mask_key(api_key)} "
                    f"({scope_label}, key-switch {next_tpm}/{MAX_TPM_KEY_RETRIES}, "
                    f"{len(key_issue_tried)}/{len(API_KEYS)} keys tried); rotating to next key."
                )
                return transient_attempts, next_tpm, 0.0

            logger.warning(
                f"{prefix}{kind.upper()} limit persisted with key {mask_key(api_key)} "
                f"({scope_label}, {len(key_issue_tried)}/{len(API_KEYS)} keys tried, "
                f"max TPM switches={MAX_TPM_KEY_RETRIES}); stopping key rotation."
            )
            default_cooldown = RPD_COOLDOWN_SECONDS if kind in LONG_COOLDOWN_KINDS else RPM_COOLDOWN_SECONDS
            fallback_retry_after = (
                str(retry_after_header)
                if retry_after_header
                else (str(math.ceil(default_cooldown)) if default_cooldown > 0 else None)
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
            mark_key_cooldown(
                api_key,
                kind=kind,
                retry_after_seconds=parse_retry_after_seconds(headers),
                model=model,
            )
            key_issue_tried.add(api_key)
            logger.warning(
                f"{prefix}{kind.upper()} rate limited with key {mask_key(api_key)} "
                f"({scope_label}, {len(key_issue_tried)}/{len(API_KEYS)} keys tried)."
            )
            return transient_attempts, tpm_attempts, 0.0

        logger.warning(
            f"{prefix}Unclassified 429 with key {mask_key(api_key)} ({scope_label}); "
            "returning upstream response without retrying."
        )
        raise HTTPException(
            status_code=429,
            detail=response_text,
            headers={"Retry-After": str(retry_after_header)} if retry_after_header else None,
        )

    if status_code in RETRY_TRANSIENT:
        next_transient = transient_attempts + 1
        if next_transient <= MAX_TRANSIENT_RETRIES:
            delay = TRANSIENT_RETRY_DELAY * next_transient
            logger.warning(
                f"{prefix}HTTP {status_code} (transient, retry {next_transient}/{MAX_TRANSIENT_RETRIES}) "
                f"with key {mask_key(api_key)}: {response_text[:200]}"
            )
            return next_transient, tpm_attempts, delay

        logger.error(
            f"{prefix}HTTP {status_code} persisted after {MAX_TRANSIENT_RETRIES} retries "
            f"with key {mask_key(api_key)}: {response_text[:200]}"
        )
        raise HTTPException(status_code=status_code, detail=response_text)

    logger.error(
        f"{prefix}Non-recoverable HTTP {status_code} with key {mask_key(api_key)}: "
        f"{response_text[:200]}"
    )
    raise HTTPException(status_code=status_code, detail=response_text)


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


# ===== 非流式请求的重试处理 =====
async def call_with_retry(path: str, body: dict | None = None, method: str = "POST"):
    """非流式请求：透传 body 到上游 API，自动轮询 Key 并重试"""
    model = normalize_model_name(body)
    scope_label = _format_scope_log(model, _normalize_scope_model(model))
    key_issue_tried: set[str] = set()
    transient_attempts = 0
    tpm_attempts = 0
    attempt = 0

    while (api_key := await _pick_next_key(key_issue_tried, model=model)) is not None:
        attempt += 1
        logger.info(f"Using API key (attempt {attempt}, {scope_label}): {mask_key(api_key)}")
        client, owns_client = get_http_client()

        try:
            await enforce_throttle(api_key, model=model)

            url = f"{BASE_URL}{path}"
            headers = {
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
            }
            if method.upper() == "GET":
                response = await client.get(url, headers=headers)
            else:
                response = await client.post(url, json=body, headers=headers)

            if response.status_code == 200:
                logger.info(f"Request successful with key {mask_key(api_key)} ({scope_label})")
                try:
                    return response.json()
                except ValueError as exc:
                    logger.error(f"Upstream returned invalid JSON with key {mask_key(api_key)}: {exc}")
                    raise HTTPException(
                        status_code=502,
                        detail="Invalid JSON response received from upstream.",
                    )

            transient_attempts, tpm_attempts, delay = _handle_upstream_error_response(
                response.status_code,
                response.text,
                response.headers,
                api_key,
                key_issue_tried,
                transient_attempts,
                tpm_attempts,
                is_stream=False,
                model=model,
            )
            if delay > 0:
                await asyncio.sleep(delay)

        except HTTPException:
            raise

        except httpx.ReadTimeout as e:
            timeout_detail = str(e) or f"read timeout after {UPSTREAM_READ_TIMEOUT:g}s"
            logger.error(
                f"Upstream read timeout ({UPSTREAM_READ_TIMEOUT:g}s) with key {mask_key(api_key)}: {timeout_detail}"
            )
            raise HTTPException(status_code=504, detail=f"Upstream request timed out: {timeout_detail}")

        except Exception as e:
            transient_attempts += 1
            logger.error(f"Unexpected error with key {mask_key(api_key)}: {str(e)}")
            if transient_attempts > MAX_TRANSIENT_RETRIES:
                raise HTTPException(status_code=502, detail=f"Upstream request failed: {str(e)}")
            await asyncio.sleep(TRANSIENT_RETRY_DELAY * transient_attempts)

        finally:
            if owns_client:
                await client.aclose()

    _raise_all_keys_exhausted(is_stream=False, model=model)


# ===== 流式请求的重试处理 =====
async def call_streaming_with_retry(path: str, body: dict):
    """流式请求：透传 body 到上游 API，返回 (response, client, owns_client, api_key)"""
    model = normalize_model_name(body)
    scope_label = _format_scope_log(model, _normalize_scope_model(model))
    key_issue_tried: set[str] = set()
    transient_attempts = 0
    tpm_attempts = 0
    attempt = 0

    while (api_key := await _pick_next_key(key_issue_tried, model=model)) is not None:
        attempt += 1
        logger.info(f"Using API key (stream, attempt {attempt}, {scope_label}): {mask_key(api_key)}")
        client, owns_client = get_http_client()
        response = None

        try:
            await enforce_throttle(api_key, model=model)

            url = f"{BASE_URL}{path}"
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
                logger.info(f"Streaming request successful with key {mask_key(api_key)} ({scope_label})")
                return response, client, owns_client, api_key

            status_code = response.status_code
            resp_headers = response.headers
            error_body = await response.aread()
            await response.aclose()
            response = None
            if owns_client:
                await client.aclose()
                owns_client = False

            transient_attempts, tpm_attempts, delay = _handle_upstream_error_response(
                status_code,
                error_body.decode(errors="replace"),
                resp_headers,
                api_key,
                key_issue_tried,
                transient_attempts,
                tpm_attempts,
                is_stream=True,
                model=model,
            )
            if delay > 0:
                await asyncio.sleep(delay)

        except HTTPException:
            if response is not None:
                await response.aclose()
            if owns_client:
                await client.aclose()
            raise

        except httpx.ReadTimeout as e:
            if response is not None:
                await response.aclose()
            if owns_client:
                await client.aclose()
            timeout_detail = str(e) or f"read timeout after {UPSTREAM_READ_TIMEOUT:g}s"
            logger.error(
                f"[Stream] Upstream read timeout ({UPSTREAM_READ_TIMEOUT:g}s) with key {mask_key(api_key)}: {timeout_detail}"
            )
            raise HTTPException(status_code=504, detail=f"Upstream streaming request timed out: {timeout_detail}")

        except asyncio.CancelledError:
            if response is not None:
                await response.aclose()
            if owns_client:
                await client.aclose()
            raise

        except Exception as e:
            if response is not None:
                await response.aclose()
            if owns_client:
                await client.aclose()
            transient_attempts += 1
            logger.error(f"Unexpected streaming error with key {mask_key(api_key)}: {str(e)}")
            if transient_attempts > MAX_TRANSIENT_RETRIES:
                raise HTTPException(status_code=502, detail=f"Upstream streaming request failed: {str(e)}")
            await asyncio.sleep(TRANSIENT_RETRY_DELAY * transient_attempts)

    _raise_all_keys_exhausted(is_stream=True, model=model)


# ===== 模型列表 =====
@app.get("/v1/models")
async def list_models(_: str = Depends(verify_authorization)):
    return await call_with_retry("/models", method="GET")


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
        try:
            response, client, owns_client, used_api_key = await call_streaming_with_retry(
                "/chat/completions", body
            )
        except HTTPException:
            raise
        except Exception as e:
            logger.error(f"Streaming setup error: {str(e)}")
            raise HTTPException(status_code=500, detail="Unexpected streaming error.")

        async def generate():
            pending_tool_calls: dict[tuple[int, int], dict] = {}
            stream_state: dict = {}
            event_lines: list[str] = []
            client_disconnected = False
            try:
                async for line in response.aiter_lines():
                    if line:
                        if is_gemini:
                            line = process_stream_line_for_gemini(
                                line, pending_tool_calls, stream_state
                            )
                        elif line.startswith("data:") and line[5:].strip() == "[DONE]":
                            stream_state["saw_done"] = True
                        event_lines.append(line)
                    elif event_lines:
                        yield "\n".join(event_lines) + "\n\n"
                        event_lines.clear()

                if event_lines:
                    yield "\n".join(event_lines) + "\n\n"
                    event_lines.clear()
            except (GeneratorExit, asyncio.CancelledError):
                client_disconnected = True
                logger.info(f"Streaming client disconnected with key {mask_key(used_api_key)}")
                raise
            except Exception as e:
                err_detail = str(e) or (
                    f"read timeout after {UPSTREAM_READ_TIMEOUT:g}s"
                    if isinstance(e, httpx.ReadTimeout)
                    else type(e).__name__
                )
                logger.error(f"Error during streaming: {err_detail}")
                if event_lines:
                    yield "\n".join(event_lines) + "\n\n"
                    event_lines.clear()
                err_payload = build_openai_error_payload(502, f"Streaming interrupted: {err_detail}")
                yield f"data: {json.dumps(err_payload, ensure_ascii=False)}\n\n"
            finally:
                try:
                    if not client_disconnected and not stream_state.get("saw_done"):
                        yield "data: [DONE]\n\n"
                except (GeneratorExit, asyncio.CancelledError):
                    client_disconnected = True
                finally:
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
                            not client_disconnected
                            and not stream_state.get("saw_content")
                            and not stream_state.get("saw_tool_calls")
                        ):
                            logger.warning(
                                "Gemini stream finished with empty content and no tool_calls "
                                f"(finish_reasons={stream_state.get('finish_reasons', [])})"
                            )
                    logger.info(f"Streaming completely finished with key {mask_key(used_api_key)}")
                    try:
                        await response.aclose()
                    finally:
                        if owns_client:
                            await client.aclose()

        return StreamingResponse(
            content=generate(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "X-Accel-Buffering": "no",
            },
        )

    result = await call_with_retry("/chat/completions", body)
    if is_gemini and isinstance(result, dict):
        normalize_and_cache_gemini_response(result)
    return result


# ===== Embeddings（透传模式） =====
@app.post("/v1/embeddings")
async def embedding(request: Request, _: str = Depends(verify_authorization)):
    body = await parse_json_object_body(request)
    return await call_with_retry("/embeddings", body)


# ===== 健康检查（无需鉴权） =====
@app.get("/health")
async def health_check():
    logger.debug("Health check endpoint called")
    return {"status": "healthy"}


# ===== 启动入口 =====
if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
