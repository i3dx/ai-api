import asyncio
from collections import OrderedDict
from collections.abc import Callable, Iterator
from contextvars import ContextVar
import copy
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta, timezone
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
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import anyio
from fastapi import HTTPException, Request
from fastapi.responses import Response, StreamingResponse
import httpx

from app.anthropic import (
    AnthropicStreamConverter,
    build_anthropic_error_payload,
    build_anthropic_ping_frame,
    format_anthropic_sse,
)
from app.config import UpstreamConfig
from app.gemini import (
    detect_backend_mode as _detect_backend_mode,
    prepare_chat_body as _prepare_chat_body,
    process_stream_line_for_gemini,
)

logger = logging.getLogger(__name__)

DEFAULT_MODEL_SCOPE = "__default__"
MAX_MODEL_SCOPES = 1024
CLIENT_DISCONNECT_CHECK_INTERVAL = 0.5
LONG_COOLDOWN_KINDS = {"rpd", "tpd"}
SERVER_ERROR_COOLDOWN_KIND = "5xx"
MAX_SHORT_COOLDOWN_BACKOFF_EXP = 4  # 连续冷却最多翻倍至 2^4 = 16x
DEFAULT_MAX_COOLDOWN_CAP_SECONDS = 1800.0
AVAILABILITY_ERROR_STATUSES = {502, 503, 504}
SCOPE_5XX_BREAKER_THRESHOLD = 2
HALF_OPEN_PROBE_WAIT_SECONDS = 5.0
DEFAULT_MODELS_CACHE_TTL_SECONDS = 86400.0
EMPTY_MODELS_CACHE_TTL_SECONDS = 60.0
MODELS_REFRESH_ERROR_BACKOFF_SECONDS = 60.0


@dataclass
class _RetrySession:
    tried_keys: set[str] = field(default_factory=set)
    attempts: int = 0
    rate_limit_switches: int = 0
    transient_switches: int = 0
    total_switches: int = 0
    last_error: HTTPException | None = None
    last_error_kind: str | None = None  # "rate_limit" | "server_error"
    half_open_probe_token: object | None = None
    half_open_scope_model: str | None = None


_stream_retry_state: ContextVar[_RetrySession | None] = ContextVar("_stream_retry_state", default=None)

_TPD_WORD_RE = re.compile(r"(?<![a-z0-9])tpd(?![a-z0-9])")
_TPM_WORD_RE = re.compile(r"(?<![a-z0-9])tpm(?![a-z0-9])")
_RPD_WORD_RE = re.compile(r"(?<![a-z0-9])rpd(?![a-z0-9])")
_RPM_WORD_RE = re.compile(r"(?<![a-z0-9])(rpm|rps|qps)(?![a-z0-9])")
_LIMIT_VALUE_RE = re.compile(r"(?<![a-z0-9])limit[:\s=]+(\d[\d,]*)")
_REQUESTED_VALUE_RE = re.compile(r"(?<![a-z0-9])requested[:\s=]+(\d[\d,]*)")


def shuffle_api_keys(keys: list[str]) -> list[str]:
    """Copy and randomly shuffle API keys once at startup."""
    shuffled = list(keys)
    random.shuffle(shuffled)
    return shuffled


def mask_key(api_key: str) -> str:
    if len(api_key) <= 4:
        return "***"
    if len(api_key) <= 8:
        return f"***{api_key[-2:]}"
    return f"**********{api_key[-6:]}"


def sanitize_log_snippet(text: str | None, max_len: int = 240) -> str:
    collapsed = " ".join((text or "").split())
    if not collapsed:
        return "<empty>"
    if len(collapsed) <= max_len:
        return collapsed
    return f"{collapsed[:max_len]}..."


def is_server_error_status(status_code: int) -> bool:
    return 500 <= status_code < 600


def is_availability_error_status(status_code: int) -> bool:
    return status_code in AVAILABILITY_ERROR_STATUSES or (520 <= status_code < 600)


def default_openai_error_type(status_code: int) -> str:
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
    error_type = default_openai_error_type(status_code)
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
        if isinstance(detail, str):
            message = detail if detail.strip() else f"HTTP {status_code} error"
        else:
            message = json.dumps(detail, ensure_ascii=False)

    return {
        "error": {
            "message": message,
            "type": error_type,
            "param": None,
            "code": code,
        }
    }


def _is_single_request_oversize(text_lower: str) -> bool:
    if any(
        k in text_lower
        for k in [
            "request too large",
            "tokens must be reduced",
            "reduce your prompt",
            "maximum context length",
            "context_length_exceeded",
            "prompt is too long",
            "input is too long",
            "exceeds the maximum number of tokens",
            "token count exceeds",
        ]
    ):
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
      'unknown'           - 无法细分，按短冷却与 RPM 切换上限保守处理
    """
    text_lower = response_text.lower()

    if _is_single_request_oversize(text_lower):
        return "request_too_large"

    if _TPD_WORD_RE.search(text_lower) or any(
        k in text_lower
        for k in [
            "tokens per day",
            "tokens_per_day",
            "tokensperday",
            "daily token",
        ]
    ):
        return "tpd"

    if _TPM_WORD_RE.search(text_lower) or any(
        k in text_lower
        for k in [
            "tokens per",
            "tokens_per",
            "tokensper",
            "token limit",
            "token quota",
            "input_token",
            "output_token",
            "input token",
            "output token",
        ]
    ):
        return "tpm"

    if _RPD_WORD_RE.search(text_lower) or any(
        k in text_lower
        for k in [
            "requests per day",
            "requests_per_day",
            "requestsperday",
            "requests per 24",
            "daily request",
            "daily limit",
            "requests today",
            "per day",
            "per_day",
        ]
    ):
        return "rpd"

    if _RPM_WORD_RE.search(text_lower) or any(
        k in text_lower
        for k in [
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
        ]
    ):
        return "rpm"

    if any(
        k in text_lower
        for k in [
            "insufficient_quota",
            "exceeded your current quota",
            "billing",
            "credit",
            "spending limit",
            "spending_limit",
            "hard limit",
            "hard_limit",
        ]
    ):
        return "quota_exhausted"

    if any(
        k in text_lower
        for k in [
            "resource has been exhausted",
            "resource exhausted",
            "resource_exhausted",
        ]
    ):
        return "rpm"

    return "unknown"


def _get_header_ci(headers, name: str) -> str | None:
    if not headers:
        return None
    val = headers.get(name)
    if val is not None:
        return str(val)
    if isinstance(headers, dict):
        target = name.lower()
        for k, v in headers.items():
            if isinstance(k, str) and k.lower() == target and v is not None:
                return str(v)
    return None


def parse_retry_after_seconds(headers) -> float | None:
    raw = _get_header_ci(headers, "retry-after")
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


def _nth_weekday_of_month(year: int, month: int, weekday: int, n: int) -> date:
    first = date(year, month, 1)
    offset = (weekday - first.weekday()) % 7
    return first + timedelta(days=offset + 7 * (n - 1))


def _us_pacific_utc_offset(dt_utc: datetime) -> timedelta:
    year = dt_utc.year
    march_2nd_sun = _nth_weekday_of_month(year, 3, 6, 2)
    nov_1st_sun = _nth_weekday_of_month(year, 11, 6, 1)
    dst_start_utc = datetime(year, 3, march_2nd_sun.day, 10, 0, tzinfo=timezone.utc)
    dst_end_utc = datetime(year, 11, nov_1st_sun.day, 9, 0, tzinfo=timezone.utc)
    if dst_start_utc <= dt_utc < dst_end_utc:
        return timedelta(hours=-7)
    return timedelta(hours=-8)


def compute_seconds_until_midnight(tz_name: str, now_utc: datetime | None = None) -> float:
    now = now_utc or datetime.now(timezone.utc)
    if now.tzinfo is None:
        now = now.replace(tzinfo=timezone.utc)
    else:
        now = now.astimezone(timezone.utc)

    cleaned = tz_name.strip()
    if cleaned.upper() == "UTC":
        next_day = now.date() + timedelta(days=1)
        next_midnight_utc = datetime(next_day.year, next_day.month, next_day.day, 0, 0, tzinfo=timezone.utc)
        return max(1.0, (next_midnight_utc - now).total_seconds())

    try:
        tz = ZoneInfo(cleaned)
        local_now = now.astimezone(tz)
        next_day = local_now.date() + timedelta(days=1)
        next_midnight_local = datetime(next_day.year, next_day.month, next_day.day, 0, 0, tzinfo=tz)
        next_midnight_utc = next_midnight_local.astimezone(timezone.utc)
        return max(1.0, (next_midnight_utc - now).total_seconds())
    except ZoneInfoNotFoundError:
        if cleaned.lower() in {"america/los_angeles", "us/pacific"}:
            local_now = now + _us_pacific_utc_offset(now)
            next_day = local_now.date() + timedelta(days=1)
            # 07:30 UTC maps to 23:30 PST / 00:30 PDT, always prior to the 09:00/10:00 UTC DST switch.
            midnight_probe_utc = datetime(next_day.year, next_day.month, next_day.day, 7, 30, tzinfo=timezone.utc)
            offset = _us_pacific_utc_offset(midnight_probe_utc)
            next_midnight_utc = (
                datetime(next_day.year, next_day.month, next_day.day, 0, 0, tzinfo=timezone.utc) - offset
            )
            return max(1.0, (next_midnight_utc - now).total_seconds())
        raise


def _normalize_model_label(model: str | None) -> str:
    if not isinstance(model, str):
        return DEFAULT_MODEL_SCOPE
    cleaned = model.strip().lower()
    return cleaned or DEFAULT_MODEL_SCOPE


def normalize_model_name(body: dict | None) -> str:
    if not isinstance(body, dict):
        return DEFAULT_MODEL_SCOPE
    return _normalize_model_label(body.get("model"))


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


def _is_terminal_sse_chunk(payload: object, *, is_anthropic: bool) -> bool:
    if not isinstance(payload, str) or not payload:
        return False
    if is_anthropic:
        return "event: message_stop\n" in payload or "event: message_stop\r\n" in payload
    return any(
        line.startswith("data:") and line[5:].strip() == "[DONE]"
        for line in payload.splitlines()
    )


def _is_cacheable_models_payload(payload: object) -> bool:
    return (
        isinstance(payload, dict)
        and isinstance(payload.get("data"), list)
        and not payload.get("error")
    )


class UpstreamRuntime:
    """Isolated runtime state (keys, throttling, cooldowns, retries, streaming) for a single upstream."""

    def __init__(
        self,
        cfg: UpstreamConfig,
        http_client_getter: Callable[[], tuple[httpx.AsyncClient, bool]],
    ):
        self.config = cfg
        self.name = cfg.name
        self.base_url = cfg.base_url.rstrip("/")
        self.api_keys = shuffle_api_keys(cfg.api_keys)
        self.allowed_tokens = list(cfg.allowed_tokens) if cfg.allowed_tokens is not None else None
        self.backend_mode = cfg.backend_mode
        self.gemini_include_thoughts = bool(cfg.gemini_include_thoughts)
        self.anthropic_model_map = dict(cfg.anthropic_model_map or {})
        self.global_throttle_interval = float(cfg.global_throttle_interval or 0.0)
        self.key_throttle_interval = float(cfg.key_throttle_interval or 0.0)
        self.rpm_cooldown_seconds = float(cfg.rpm_cooldown_seconds or 0.0)
        self.rpd_cooldown_seconds = float(cfg.rpd_cooldown_seconds or 0.0)
        self.rpd_reset_timezone = cfg.rpd_reset_timezone
        self.server_error_cooldown_seconds = float(cfg.server_error_cooldown_seconds or 0.0)
        self.max_rpm_key_retries = int(cfg.max_rpm_key_retries or 0)
        self.max_tpm_key_retries = int(cfg.max_tpm_key_retries or 0)
        self.max_transient_retries = int(cfg.max_transient_retries or 0)
        self.rate_limit_per_model = bool(cfg.rate_limit_per_model)
        self.upstream_read_timeout = float(cfg.upstream_read_timeout or 600.0)
        self.sse_heartbeat_interval = float(cfg.sse_heartbeat_interval or 0.0)
        self.sse_heartbeat_mode = str(cfg.sse_heartbeat_mode or "comment").strip().lower()
        self.stream_pre_response_wait = float(cfg.stream_pre_response_wait or 0.0)
        self.models_cache_ttl_seconds = float(
            cfg.models_cache_ttl_seconds
            if cfg.models_cache_ttl_seconds is not None
            else DEFAULT_MODELS_CACHE_TTL_SECONDS
        )

        self._http_client_getter = http_client_getter

        # Per-upstream isolated scheduling / throttling / cooldown state
        self.models_cache_lock = asyncio.Lock()
        self._models_cache_payload: dict | None = None
        self._models_cache_expires_at: float = 0.0
        self._models_cache_next_retry_at: float = 0.0
        self.model_key_cycles: OrderedDict[str, tuple[tuple[str, ...], Iterator[str]]] = OrderedDict()
        self.key_lock = asyncio.Lock()
        self.global_last_send_time: float | None = None
        self.key_last_send_time: dict[tuple[str, str], float] = {}
        self.global_throttle_lock = asyncio.Lock()
        self.key_throttle_locks: OrderedDict[tuple[str, str], asyncio.Lock] = OrderedDict()
        self.key_rpm_cooldown_until: dict[tuple[str, str], float] = {}
        self.key_cooldown_kinds: dict[tuple[str, str], str] = {}
        self.key_consecutive_429: dict[tuple[str, str], int] = {}
        self.scope_5xx_cooldown_until: dict[str, tuple[float, int]] = {}
        self.scope_5xx_streak: dict[str, int] = {}
        self.scope_5xx_breaker_streak: dict[str, int] = {}
        self.scope_5xx_half_open_token: dict[str, object] = {}
        self.scope_5xx_half_open_status: dict[str, int] = {}

    def build_timeout(self) -> httpx.Timeout:
        return httpx.Timeout(
            connect=15.0,
            read=self.upstream_read_timeout,
            write=60.0,
            pool=30.0,
        )

    def detect_backend_mode(self, body: dict) -> str:
        return _detect_backend_mode(body, backend_mode=self.backend_mode)

    def prepare_chat_body(self, body: dict) -> dict:
        return _prepare_chat_body(
            body,
            backend_mode=self.backend_mode,
            include_thoughts=self.gemini_include_thoughts,
        )

    def _normalize_scope_model(self, model: str | None) -> str:
        if not self.rate_limit_per_model:
            return DEFAULT_MODEL_SCOPE
        return _normalize_model_label(model)

    def _format_scope_log(self, raw_model: str | None, scope_model: str) -> str:
        req_model = _normalize_model_label(raw_model)
        if self.rate_limit_per_model:
            return f"upstream={self.name}, model={scope_model}"
        if req_model != DEFAULT_MODEL_SCOPE:
            return f"upstream={self.name}, scope=account, model={req_model}"
        return f"upstream={self.name}, scope=account"

    def _get_model_key_cycle(self, model: str) -> Iterator[str]:
        keys_snapshot = tuple(self.api_keys)
        entry = self.model_key_cycles.get(model)
        if entry is not None and entry[0] == keys_snapshot:
            self.model_key_cycles.move_to_end(model)
            return entry[1]
        it = cycle(keys_snapshot)
        self.model_key_cycles[model] = (keys_snapshot, it)
        self.model_key_cycles.move_to_end(model)
        while len(self.model_key_cycles) > MAX_MODEL_SCOPES:
            self.model_key_cycles.popitem(last=False)
        return it

    def _get_throttle_lock(self, scope: tuple[str, str]) -> asyncio.Lock:
        lock = self.key_throttle_locks.get(scope)
        if lock is not None:
            self.key_throttle_locks.move_to_end(scope)
            return lock
        lock = asyncio.Lock()
        self.key_throttle_locks[scope] = lock
        max_entries = max(MAX_MODEL_SCOPES, len(self.api_keys) * MAX_MODEL_SCOPES)
        if len(self.key_throttle_locks) > max_entries:
            for oldest_scope in list(self.key_throttle_locks.keys()):
                if oldest_scope == scope:
                    continue
                oldest_lock = self.key_throttle_locks[oldest_scope]
                if not oldest_lock.locked():
                    self.key_throttle_locks.pop(oldest_scope, None)
                    self.key_last_send_time.pop(oldest_scope, None)
                    if len(self.key_throttle_locks) <= max_entries:
                        break
        return lock

    def _reset_key_429_streak(self, api_key: str, model: str = DEFAULT_MODEL_SCOPE) -> None:
        norm_model = self._normalize_scope_model(model)
        self.key_consecutive_429.pop((api_key, norm_model), None)

    def _reset_scope_5xx_state(self, model: str = DEFAULT_MODEL_SCOPE, *, reset_breaker: bool = True) -> None:
        norm_model = self._normalize_scope_model(model)
        self.scope_5xx_streak.pop(norm_model, None)
        self.scope_5xx_cooldown_until.pop(norm_model, None)
        self.scope_5xx_half_open_token.pop(norm_model, None)
        self.scope_5xx_half_open_status.pop(norm_model, None)
        if reset_breaker:
            self.scope_5xx_breaker_streak.pop(norm_model, None)

    def _release_half_open_probe(self, session: _RetrySession) -> None:
        token = session.half_open_probe_token
        norm_model = session.half_open_scope_model
        session.half_open_probe_token = None
        session.half_open_scope_model = None
        if token is None or norm_model is None:
            return
        if self.scope_5xx_half_open_token.get(norm_model) is token:
            self.scope_5xx_half_open_token.pop(norm_model, None)
            self.scope_5xx_half_open_status.pop(norm_model, None)

    def _record_success(self, api_key: str, model: str = DEFAULT_MODEL_SCOPE) -> None:
        self._reset_key_429_streak(api_key, model=model)
        self._reset_scope_5xx_state(model=model, reset_breaker=True)

    def _max_short_cooldown_cap(self, base_cooldown: float) -> float:
        if self.rpd_cooldown_seconds > 0:
            return max(base_cooldown, self.rpd_cooldown_seconds)
        return max(base_cooldown, DEFAULT_MAX_COOLDOWN_CAP_SECONDS)

    def _evict_scope_5xx_entries(self, now: float) -> None:
        if len(self.scope_5xx_cooldown_until) <= MAX_MODEL_SCOPES:
            return
        expired = [m for m, (exp, _) in self.scope_5xx_cooldown_until.items() if exp <= now]
        for m in expired:
            self.scope_5xx_cooldown_until.pop(m, None)
            self.scope_5xx_streak.pop(m, None)
            self.scope_5xx_half_open_status.pop(m, None)
        while len(self.scope_5xx_cooldown_until) > MAX_MODEL_SCOPES:
            oldest = min(
                self.scope_5xx_cooldown_until,
                key=lambda m: self.scope_5xx_cooldown_until[m][0],
            )
            self.scope_5xx_cooldown_until.pop(oldest, None)
            self.scope_5xx_streak.pop(oldest, None)
            self.scope_5xx_breaker_streak.pop(oldest, None)
            self.scope_5xx_half_open_status.pop(oldest, None)

    def _record_scope_5xx_failure(
        self,
        model: str = DEFAULT_MODEL_SCOPE,
        status_code: int = 503,
        retry_after_seconds: float | None = None,
    ) -> float:
        norm_model = self._normalize_scope_model(model)
        scope_label = self._format_scope_log(model, norm_model)
        now = time.monotonic()

        existing = self.scope_5xx_cooldown_until.get(norm_model)
        if existing is not None and now < existing[0]:
            # Breaker is already open (e.g., an older pre-breaker in-flight request finished late);
            # avoid stacking breaker_streak / cooldowns in the same failure window.
            self.scope_5xx_half_open_token.pop(norm_model, None)
            self.scope_5xx_half_open_status.pop(norm_model, None)
            return existing[0] - now

        streak = self.scope_5xx_streak.get(norm_model, 0) + 1
        self.scope_5xx_streak[norm_model] = streak
        breaker_streak = self.scope_5xx_breaker_streak.get(norm_model, 0)

        # Trip immediately on half-open probe failure (breaker_streak > 0),
        # or after SCOPE_5XX_BREAKER_THRESHOLD consecutive availability errors.
        should_trip = breaker_streak > 0 or streak >= SCOPE_5XX_BREAKER_THRESHOLD
        if not should_trip:
            return 0.0

        self.scope_5xx_half_open_token.pop(norm_model, None)
        self.scope_5xx_half_open_status.pop(norm_model, None)

        next_breaker_streak = breaker_streak + 1
        base = self.server_error_cooldown_seconds
        if base > 0:
            multiplier = 2 ** min(next_breaker_streak - 1, MAX_SHORT_COOLDOWN_BACKOFF_EXP)
            cooldown = min(base * multiplier, self._max_short_cooldown_cap(base))
        else:
            cooldown = 0.0
        if retry_after_seconds is not None and retry_after_seconds > 0:
            cooldown = max(cooldown, retry_after_seconds)
        if cooldown <= 0:
            return 0.0

        self.scope_5xx_breaker_streak[norm_model] = next_breaker_streak
        self.scope_5xx_cooldown_until[norm_model] = (now + cooldown, status_code)
        self._evict_scope_5xx_entries(now)
        logger.warning(
            f"Scope 5xx circuit breaker opened ({scope_label}, status={status_code}, "
            f"cooldown={cooldown:.1f}s, breaker_streak={next_breaker_streak})"
        )
        return cooldown

    def mark_key_cooldown(
        self,
        api_key: str,
        kind: str = "rpm",
        retry_after_seconds: float | None = None,
        model: str = DEFAULT_MODEL_SCOPE,
    ) -> float:
        norm_model = self._normalize_scope_model(model)
        scope = (api_key, norm_model)
        scope_label = self._format_scope_log(model, norm_model)
        if kind in LONG_COOLDOWN_KINDS:
            if self.rpd_reset_timezone and self.rpd_cooldown_seconds > 0:
                default_cooldown = compute_seconds_until_midnight(self.rpd_reset_timezone)
            else:
                default_cooldown = self.rpd_cooldown_seconds
        elif kind == SERVER_ERROR_COOLDOWN_KIND:
            default_cooldown = self.server_error_cooldown_seconds
        else:
            default_cooldown = self.rpm_cooldown_seconds

        streak = self.key_consecutive_429.get(scope, 0) + 1

        if kind not in LONG_COOLDOWN_KINDS and default_cooldown > 0:
            multiplier = 2 ** min(streak - 1, MAX_SHORT_COOLDOWN_BACKOFF_EXP)
            cooldown = min(default_cooldown * multiplier, self._max_short_cooldown_cap(default_cooldown))
        else:
            cooldown = default_cooldown

        if retry_after_seconds is not None and retry_after_seconds > 0:
            cooldown = max(cooldown, retry_after_seconds)

        if cooldown <= 0:
            self.key_rpm_cooldown_until.pop(scope, None)
            self.key_cooldown_kinds.pop(scope, None)
            self.key_consecutive_429.pop(scope, None)
            return 0.0

        now = time.monotonic()
        new_expire = now + cooldown
        existing_expire = self.key_rpm_cooldown_until.get(scope)
        existing_kind = self.key_cooldown_kinds.get(scope)

        if (
            existing_expire is not None
            and existing_expire > now
            and existing_expire > new_expire
            and kind not in LONG_COOLDOWN_KINDS
        ):
            return existing_expire - now

        self.key_consecutive_429[scope] = streak
        self.key_rpm_cooldown_until[scope] = new_expire
        if (
            existing_expire is not None
            and existing_expire > now
            and existing_kind in LONG_COOLDOWN_KINDS
            and kind not in LONG_COOLDOWN_KINDS
        ):
            self.key_cooldown_kinds[scope] = existing_kind
        else:
            self.key_cooldown_kinds[scope] = kind

        max_entries = max(MAX_MODEL_SCOPES, len(self.api_keys) * MAX_MODEL_SCOPES)
        if len(self.key_rpm_cooldown_until) > max_entries:
            expired_scopes = [s for s, exp in self.key_rpm_cooldown_until.items() if exp <= now]
            for s in expired_scopes:
                self.key_rpm_cooldown_until.pop(s, None)
                self.key_cooldown_kinds.pop(s, None)
                self.key_consecutive_429.pop(s, None)
            while len(self.key_rpm_cooldown_until) > max_entries:
                oldest_scope = min(
                    self.key_rpm_cooldown_until, key=lambda s: self.key_rpm_cooldown_until[s]
                )
                self.key_rpm_cooldown_until.pop(oldest_scope, None)
                self.key_cooldown_kinds.pop(oldest_scope, None)
                self.key_consecutive_429.pop(oldest_scope, None)

        if len(self.key_consecutive_429) > max_entries:
            inactive_scopes = [
                s
                for s in self.key_consecutive_429
                if self.key_rpm_cooldown_until.get(s, 0.0) <= now
            ]
            for s in inactive_scopes:
                self.key_consecutive_429.pop(s, None)
                if len(self.key_consecutive_429) <= max_entries:
                    break
            while len(self.key_consecutive_429) > max_entries:
                oldest_streak_scope = next(iter(self.key_consecutive_429))
                self.key_consecutive_429.pop(oldest_streak_scope, None)

        streak_info = f", streak={streak}" if streak > 1 else ""
        logger.info(
            f"Key {mask_key(api_key)} ({scope_label}) marked {kind.upper()} cooldown for {cooldown:.1f}s{streak_info}"
        )
        return cooldown

    def _min_remaining_cooldown_seconds(self, model: str = DEFAULT_MODEL_SCOPE) -> float:
        if not self.api_keys:
            return 0.0
        norm_model = self._normalize_scope_model(model)
        now = time.monotonic()
        return min(
            max(0.0, self.key_rpm_cooldown_until.get((key, norm_model), 0.0) - now)
            for key in self.api_keys
        )

    def _all_keys_in_cooldown(self, model: str = DEFAULT_MODEL_SCOPE) -> bool:
        if not self.api_keys:
            return False
        norm_model = self._normalize_scope_model(model)
        now = time.monotonic()
        return all(
            (expire := self.key_rpm_cooldown_until.get((key, norm_model))) is not None
            and now < expire
            for key in self.api_keys
        )

    def _all_keys_in_long_cooldown(self, model: str = DEFAULT_MODEL_SCOPE) -> bool:
        if not self.api_keys:
            return False
        norm_model = self._normalize_scope_model(model)
        now = time.monotonic()
        return all(
            (expire := self.key_rpm_cooldown_until.get((key, norm_model))) is not None
            and now < expire
            and self.key_cooldown_kinds.get((key, norm_model)) in LONG_COOLDOWN_KINDS
            for key in self.api_keys
        )

    def _all_keys_in_5xx_cooldown(self, model: str = DEFAULT_MODEL_SCOPE) -> bool:
        if not self.api_keys:
            return False
        norm_model = self._normalize_scope_model(model)
        now = time.monotonic()
        return all(
            (expire := self.key_rpm_cooldown_until.get((key, norm_model))) is not None
            and now < expire
            and self.key_cooldown_kinds.get((key, norm_model)) == SERVER_ERROR_COOLDOWN_KIND
            for key in self.api_keys
        )

    def _all_keys_in_rate_limit_cooldown(self, model: str = DEFAULT_MODEL_SCOPE) -> bool:
        if not self.api_keys:
            return False
        norm_model = self._normalize_scope_model(model)
        now = time.monotonic()
        return all(
            (expire := self.key_rpm_cooldown_until.get((key, norm_model))) is not None
            and now < expire
            and self.key_cooldown_kinds.get((key, norm_model)) != SERVER_ERROR_COOLDOWN_KIND
            for key in self.api_keys
        )

    def _has_available_key(self, excluded_keys: set[str], model: str = DEFAULT_MODEL_SCOPE) -> bool:
        if len(excluded_keys) >= len(self.api_keys):
            return False
        norm_model = self._normalize_scope_model(model)
        now = time.monotonic()
        for candidate in self.api_keys:
            if candidate in excluded_keys:
                continue
            expire = self.key_rpm_cooldown_until.get((candidate, norm_model))
            if expire is None or now >= expire:
                return True
        return False

    def _is_scope_in_cooldown(self, api_key: str, norm_model: str) -> bool:
        scope = (api_key, norm_model)
        expire = self.key_rpm_cooldown_until.get(scope)
        if expire is None:
            return False
        if time.monotonic() >= expire:
            self.key_rpm_cooldown_until.pop(scope, None)
            self.key_cooldown_kinds.pop(scope, None)
            return False
        return True

    async def enforce_throttle(self, api_key: str, model: str = DEFAULT_MODEL_SCOPE) -> bool:
        norm_model = self._normalize_scope_model(model)
        scope = (api_key, norm_model)
        scope_label = self._format_scope_log(model, norm_model)
        key_lock_item = self._get_throttle_lock(scope)
        async with key_lock_item:
            if self._is_scope_in_cooldown(api_key, norm_model):
                return False

            if self.key_throttle_interval > 0 and scope in self.key_last_send_time:
                now = time.monotonic()
                key_wait = (self.key_last_send_time[scope] + self.key_throttle_interval) - now
                if key_wait > 0:
                    logger.info(
                        f"Key throttle: waiting {key_wait:.2f}s for key {mask_key(api_key)} ({scope_label})"
                    )
                    await asyncio.sleep(key_wait)
                    if self._is_scope_in_cooldown(api_key, norm_model):
                        return False

            async with self.global_throttle_lock:
                now = time.monotonic()
                send_at = now
                if self.global_last_send_time is not None and self.global_throttle_interval > 0:
                    send_at = max(send_at, self.global_last_send_time + self.global_throttle_interval)
                self.global_last_send_time = send_at
                global_wait = send_at - now

            if global_wait > 0:
                logger.info(
                    f"Global throttle: waiting {global_wait:.2f}s before request with key {mask_key(api_key)} ({scope_label})"
                )
                await asyncio.sleep(global_wait)
                if self._is_scope_in_cooldown(api_key, norm_model):
                    return False

            self.key_last_send_time[scope] = time.monotonic()
            return True

    async def _pick_next_key(
        self,
        excluded_keys: set[str],
        model: str = DEFAULT_MODEL_SCOPE,
    ) -> str | None:
        if len(excluded_keys) >= len(self.api_keys):
            return None
        norm_model = self._normalize_scope_model(model)
        now = time.monotonic()
        async with self.key_lock:
            cycle_iter = self._get_model_key_cycle(norm_model)
            for _ in range(len(self.api_keys)):
                candidate = next(cycle_iter)
                if candidate in excluded_keys:
                    continue
                scope = (candidate, norm_model)
                expire = self.key_rpm_cooldown_until.get(scope)
                if expire is None or now >= expire:
                    if expire is not None:
                        self.key_rpm_cooldown_until.pop(scope, None)
                        self.key_cooldown_kinds.pop(scope, None)
                    return candidate
        return None

    @staticmethod
    def _build_error_headers(
        retry_after_seconds: float | None = None,
        *,
        raw_retry_after: str | None = None,
        attempts: int | None = None,
        should_retry: bool | None = None,
        from_cooldown: bool = False,
    ) -> dict[str, str] | None:
        headers: dict[str, str] = {}
        if retry_after_seconds is not None and retry_after_seconds > 0:
            headers["Retry-After"] = str(math.ceil(retry_after_seconds))
        elif raw_retry_after:
            headers["Retry-After"] = str(raw_retry_after)
        if attempts is not None:
            headers["X-Proxy-Attempts"] = str(attempts)
        if should_retry is False:
            headers["X-Should-Retry"] = "false"
        if from_cooldown:
            headers["X-Proxy-Cooldown"] = "true"
        return headers or None

    def _raise_all_keys_exhausted(
        self,
        is_stream: bool,
        model: str = DEFAULT_MODEL_SCOPE,
        *,
        attempts: int = 0,
        from_cooldown: bool = False,
    ) -> NoReturn:
        norm_model = self._normalize_scope_model(model)
        min_remaining = self._min_remaining_cooldown_seconds(model=norm_model)
        suffix = " for streaming" if is_stream else ""
        model_info = f" for model '{norm_model}'" if norm_model != DEFAULT_MODEL_SCOPE else ""
        if self._all_keys_in_5xx_cooldown(model=norm_model):
            logger.error(
                f"[upstream={self.name}] All {len(self.api_keys)} API keys in 5xx cooldown{suffix}{model_info}."
            )
            raise HTTPException(
                status_code=503,
                detail=(
                    f"All {len(self.api_keys)} API keys in upstream '{self.name}' are temporarily unavailable"
                    f"{model_info}. Please try again later."
                ),
                headers=self._build_error_headers(
                    min_remaining,
                    attempts=attempts,
                    from_cooldown=from_cooldown,
                ),
            )

        logger.error(
            f"[upstream={self.name}] All {len(self.api_keys)} API keys exhausted{suffix}{model_info}."
        )
        should_retry = False if self._all_keys_in_long_cooldown(model=norm_model) else None
        raise HTTPException(
            status_code=429,
            detail=(
                f"All {len(self.api_keys)} API keys in upstream '{self.name}' are rate limited"
                f"{model_info}. Please try again later."
            ),
            headers=self._build_error_headers(
                min_remaining,
                attempts=attempts,
                should_retry=should_retry,
                from_cooldown=from_cooldown,
            ),
        )

    def _check_pre_request_cooldown(
        self,
        is_stream: bool,
        model: str = DEFAULT_MODEL_SCOPE,
        session: _RetrySession | None = None,
    ) -> None:
        norm_model = self._normalize_scope_model(model)
        scope_label = self._format_scope_log(model, norm_model)
        prefix = "[Stream] " if is_stream else ""

        entry = self.scope_5xx_cooldown_until.get(norm_model)
        probe_status = 503
        if entry is not None:
            expire, status_code = entry
            probe_status = status_code
            now = time.monotonic()
            if now < expire:
                remaining = expire - now
                logger.warning(
                    f"{prefix}Fast-failing due to active 5xx circuit breaker "
                    f"({scope_label}, status={status_code}, remaining={remaining:.1f}s)"
                )
                raise HTTPException(
                    status_code=status_code,
                    detail=(
                        f"Upstream '{self.name}' is temporarily unavailable (HTTP {status_code} cooldown). "
                        f"Please retry after {math.ceil(remaining)}s."
                    ),
                    headers=self._build_error_headers(
                        remaining,
                        attempts=0,
                        from_cooldown=True,
                    ),
                )
            self.scope_5xx_cooldown_until.pop(norm_model, None)
            self.scope_5xx_streak.pop(norm_model, None)
            self.scope_5xx_half_open_status.setdefault(norm_model, status_code)

        in_flight_token = self.scope_5xx_half_open_token.get(norm_model)
        if in_flight_token is not None and (
            session is None or session.half_open_probe_token is not in_flight_token
        ):
            status_code = self.scope_5xx_half_open_status.get(norm_model, probe_status)
            probe_wait = min(
                HALF_OPEN_PROBE_WAIT_SECONDS,
                max(1.0, self.server_error_cooldown_seconds or HALF_OPEN_PROBE_WAIT_SECONDS),
            )
            logger.warning(
                f"{prefix}Fast-failing while 5xx half-open probe is in flight "
                f"({scope_label}, status={status_code}, retry_after={probe_wait:.1f}s)"
            )
            raise HTTPException(
                status_code=status_code,
                detail=(
                    f"Upstream '{self.name}' is probing recovery after HTTP {status_code}. "
                    f"Please retry after {math.ceil(probe_wait)}s."
                ),
                headers=self._build_error_headers(
                    probe_wait,
                    attempts=0,
                    from_cooldown=True,
                ),
            )

        if self._all_keys_in_cooldown(model=model):
            self._raise_all_keys_exhausted(
                is_stream=is_stream,
                model=model,
                attempts=0,
                from_cooldown=True,
            )

        if (
            session is not None
            and session.half_open_probe_token is None
            and self.scope_5xx_breaker_streak.get(norm_model, 0) > 0
        ):
            token = object()
            self.scope_5xx_half_open_token[norm_model] = token
            self.scope_5xx_half_open_status.setdefault(norm_model, probe_status)
            session.half_open_probe_token = token
            session.half_open_scope_model = norm_model
            logger.info(
                f"{prefix}Allowing single 5xx half-open probe "
                f"({scope_label}, breaker_streak={self.scope_5xx_breaker_streak[norm_model]})"
            )

    def _max_total_switches(self) -> int:
        return max(self.max_rpm_key_retries, self.max_tpm_key_retries, self.max_transient_retries)

    def _handle_upstream_error_response(
        self,
        status_code: int,
        response_text: str,
        headers,
        api_key: str,
        session: _RetrySession,
        is_stream: bool,
        model: str = DEFAULT_MODEL_SCOPE,
    ) -> None:
        prefix = "[Stream] " if is_stream else ""
        norm_model = self._normalize_scope_model(model)
        scope_label = self._format_scope_log(model, norm_model)
        max_total = self._max_total_switches()

        if status_code == 429:
            kind = classify_429(response_text)
            retry_after_header = _get_header_ci(headers, "retry-after")
            parsed_retry_after = parse_retry_after_seconds(headers)
            snippet = sanitize_log_snippet(response_text)

            if kind in {"request_too_large", "quota_exhausted"}:
                label = (
                    "Single request exceeds token/size limit"
                    if kind == "request_too_large"
                    else "Quota/billing exhausted"
                )
                default_msg = (
                    "Request exceeds token limit."
                    if kind == "request_too_large"
                    else "Quota/billing exhausted."
                )
                logger.warning(
                    f"{prefix}{label} with key {mask_key(api_key)} ({scope_label}); "
                    f"stopping key rotation: {snippet}"
                )
                raise HTTPException(
                    status_code=429,
                    detail=response_text or default_msg,
                    headers=self._build_error_headers(
                        raw_retry_after=str(retry_after_header) if retry_after_header else None,
                        attempts=session.attempts,
                        should_retry=False,
                    ),
                )

            # Reachable upstream: clear any prior 5xx availability streak
            self._reset_scope_5xx_state(model=model, reset_breaker=True)

            applied_cooldown = self.mark_key_cooldown(
                api_key,
                kind=kind,
                retry_after_seconds=parsed_retry_after,
                model=model,
            )
            session.tried_keys.add(api_key)
            session.last_error_kind = "rate_limit"

            cap = self.max_tpm_key_retries if kind in {"tpm", "tpd"} else self.max_rpm_key_retries
            can_switch = (
                session.rate_limit_switches < cap
                and session.total_switches < max_total
                and self._has_available_key(session.tried_keys, model=model)
            )

            all_in_cd = self._all_keys_in_cooldown(model=model)
            effective_retry_after = (
                self._min_remaining_cooldown_seconds(model=model)
                if all_in_cd
                else max(parsed_retry_after or 0.0, applied_cooldown)
            )
            default_detail = (
                "Token quota exceeded."
                if kind in {"tpm", "tpd"}
                else "Rate limit exceeded."
            )
            if effective_retry_after > 0 and not response_text:
                default_detail = f"{default_detail[:-1]} Please retry after {math.ceil(effective_retry_after)}s."

            session.last_error = HTTPException(
                status_code=429,
                detail=response_text or default_detail,
                headers=self._build_error_headers(
                    effective_retry_after if effective_retry_after > 0 else None,
                    raw_retry_after=str(retry_after_header) if retry_after_header else None,
                    attempts=session.attempts,
                    should_retry=False if self._all_keys_in_long_cooldown(model=model) else None,
                ),
            )

            if can_switch:
                session.rate_limit_switches += 1
                session.total_switches += 1
                logger.warning(
                    f"{prefix}{kind.upper()} rate limited with key {mask_key(api_key)} "
                    f"({scope_label}, key-switch {session.rate_limit_switches}/{cap}, "
                    f"{len(session.tried_keys)}/{len(self.api_keys)} keys tried); rotating to next key: {snippet}"
                )
                return

            if self._all_keys_in_rate_limit_cooldown(model=model):
                logger.warning(
                    f"{prefix}{kind.upper()} rate limited with key {mask_key(api_key)} "
                    f"({scope_label}, {len(session.tried_keys)}/{len(self.api_keys)} keys tried): {snippet}"
                )
                self._raise_all_keys_exhausted(
                    is_stream=is_stream,
                    model=model,
                    attempts=session.attempts,
                )

            logger.warning(
                f"{prefix}{kind.upper()} rate limit persisted with key {mask_key(api_key)} "
                f"({scope_label}, {len(session.tried_keys)}/{len(self.api_keys)} keys tried, "
                f"max switches={cap}); stopping key rotation: {snippet}"
            )
            raise session.last_error

        if is_server_error_status(status_code):
            retry_after_header = _get_header_ci(headers, "retry-after")
            parsed_retry_after = parse_retry_after_seconds(headers)
            applied_cooldown = self.mark_key_cooldown(
                api_key,
                kind=SERVER_ERROR_COOLDOWN_KIND,
                retry_after_seconds=parsed_retry_after,
                model=model,
            )
            session.tried_keys.add(api_key)
            session.last_error_kind = "server_error"

            breaker_cooldown = (
                self._record_scope_5xx_failure(
                    model=model,
                    status_code=status_code,
                    retry_after_seconds=parsed_retry_after,
                )
                if is_availability_error_status(status_code)
                else 0.0
            )

            if breaker_cooldown > 0:
                effective_retry_after = breaker_cooldown
            elif self._all_keys_in_cooldown(model=model):
                effective_retry_after = self._min_remaining_cooldown_seconds(model=model)
            else:
                effective_retry_after = max(parsed_retry_after or 0.0, applied_cooldown)

            session.last_error = HTTPException(
                status_code=status_code,
                detail=response_text,
                headers=self._build_error_headers(
                    effective_retry_after if effective_retry_after > 0 else None,
                    raw_retry_after=str(retry_after_header) if retry_after_header else None,
                    attempts=session.attempts,
                ),
            )

            can_switch = (
                breaker_cooldown <= 0
                and session.transient_switches < self.max_transient_retries
                and session.total_switches < max_total
                and self._has_available_key(session.tried_keys, model=model)
            )
            if can_switch:
                session.transient_switches += 1
                session.total_switches += 1
                logger.warning(
                    f"{prefix}HTTP {status_code} (server error, {scope_label}, "
                    f"key-switch {session.transient_switches}/{self.max_transient_retries}, "
                    f"{len(session.tried_keys)}/{len(self.api_keys)} keys tried) "
                    f"with key {mask_key(api_key)}: {sanitize_log_snippet(response_text)}"
                )
                return

            logger.error(
                f"{prefix}HTTP {status_code} persisted ({scope_label}) with key {mask_key(api_key)} "
                f"({len(session.tried_keys)}/{len(self.api_keys)} keys tried, max retries={self.max_transient_retries}): "
                f"{sanitize_log_snippet(response_text)}"
            )
            raise session.last_error

        logger.error(
            f"{prefix}Non-recoverable HTTP {status_code} ({scope_label}) with key {mask_key(api_key)}: "
            f"{sanitize_log_snippet(response_text)}"
        )
        retry_after_header = _get_header_ci(headers, "retry-after")
        should_retry = False if 400 <= status_code < 500 and status_code != 408 else None
        raise HTTPException(
            status_code=status_code,
            detail=response_text,
            headers=self._build_error_headers(
                raw_retry_after=str(retry_after_header) if retry_after_header else None,
                attempts=session.attempts,
                should_retry=should_retry,
            ),
        )

    def _record_transport_error(
        self,
        exc: Exception,
        api_key: str | None,
        session: _RetrySession,
        *,
        is_stream: bool,
        model: str = DEFAULT_MODEL_SCOPE,
        phase_label: str = "request",
    ) -> bool:
        norm_model = self._normalize_scope_model(model)
        scope_label = self._format_scope_log(model, norm_model)
        max_total = self._max_total_switches()

        applied_cooldown = 0.0
        if api_key is not None:
            applied_cooldown = self.mark_key_cooldown(
                api_key,
                kind=SERVER_ERROR_COOLDOWN_KIND,
                model=model,
            )
            session.tried_keys.add(api_key)

        breaker_cooldown = self._record_scope_5xx_failure(model=model, status_code=502)
        if breaker_cooldown > 0:
            effective_retry_after = breaker_cooldown
        elif self._all_keys_in_cooldown(model=model):
            effective_retry_after = self._min_remaining_cooldown_seconds(model=model)
        else:
            effective_retry_after = applied_cooldown

        err_detail = str(exc) or type(exc).__name__
        detail_prefix = "Upstream streaming request failed" if is_stream else "Upstream request failed"
        session.last_error_kind = "server_error"
        session.last_error = HTTPException(
            status_code=502,
            detail=f"{detail_prefix}: {err_detail}",
            headers=self._build_error_headers(
                effective_retry_after if effective_retry_after > 0 else None,
                attempts=session.attempts,
            ),
        )

        can_switch = (
            breaker_cooldown <= 0
            and session.transient_switches < self.max_transient_retries
            and session.total_switches < max_total
            and self._has_available_key(session.tried_keys, model=model)
        )
        key_info = f" with key {mask_key(api_key)}" if api_key else ""
        if can_switch:
            session.transient_switches += 1
            session.total_switches += 1
            logger.warning(
                f"{'[Stream] ' if is_stream else ''}[upstream={self.name}] {phase_label} "
                f"(key-switch {session.transient_switches}/{self.max_transient_retries}, "
                f"{len(session.tried_keys)}/{len(self.api_keys)} keys tried){key_info}: {err_detail}"
            )
            return True

        logger.error(
            f"{'[Stream] ' if is_stream else ''}Unexpected error ({scope_label}){key_info}: {err_detail}"
        )
        return False

    def _format_stream_error_payload(self, exc: object) -> dict:
        if isinstance(exc, HTTPException):
            return build_openai_error_payload(exc.status_code, exc.detail)
        err_detail = str(exc) or (
            f"read timeout after {self.upstream_read_timeout:g}s"
            if isinstance(exc, httpx.ReadTimeout)
            else type(exc).__name__
        )
        status_code = 504 if isinstance(exc, httpx.ReadTimeout) else 502
        return build_openai_error_payload(status_code, f"Streaming interrupted: {err_detail}")

    def _format_anthropic_stream_error_payload(self, exc: object) -> dict:
        if isinstance(exc, HTTPException):
            return build_anthropic_error_payload(exc.status_code, exc.detail)
        err_detail = str(exc) or (
            f"read timeout after {self.upstream_read_timeout:g}s"
            if isinstance(exc, httpx.ReadTimeout)
            else type(exc).__name__
        )
        status_code = 504 if isinstance(exc, httpx.ReadTimeout) else 502
        return build_anthropic_error_payload(status_code, f"Streaming interrupted: {err_detail}")

    def _build_sse_heartbeat_frame(self, model: str, stream_id: str) -> str:
        if self.sse_heartbeat_mode == "empty_delta":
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

    def clear_models_cache(self) -> None:
        self._models_cache_payload = None
        self._models_cache_expires_at = 0.0
        self._models_cache_next_retry_at = 0.0

    def _has_fresh_models_cache(self, now: float) -> bool:
        return self._models_cache_payload is not None and (
            now < self._models_cache_expires_at or now < self._models_cache_next_retry_at
        )

    async def get_models(self, *, force_refresh: bool = False):
        if self.models_cache_ttl_seconds <= 0:
            return await self.call_with_retry("/models", method="GET")

        now = time.monotonic()
        if not force_refresh and self._has_fresh_models_cache(now):
            assert self._models_cache_payload is not None
            logger.debug(
                f"[upstream={self.name}] Serving /models from cache "
                f"({len(self._models_cache_payload['data'])} models)"
            )
            return copy.deepcopy(self._models_cache_payload)

        async with self.models_cache_lock:
            now = time.monotonic()
            if not force_refresh and self._has_fresh_models_cache(now):
                assert self._models_cache_payload is not None
                logger.debug(
                    f"[upstream={self.name}] Serving /models from cache "
                    f"({len(self._models_cache_payload['data'])} models)"
                )
                return copy.deepcopy(self._models_cache_payload)

            try:
                payload = await self.call_with_retry("/models", method="GET")
            except Exception as exc:
                if not force_refresh and self._models_cache_payload is not None:
                    retry_backoff = min(
                        MODELS_REFRESH_ERROR_BACKOFF_SECONDS,
                        self.models_cache_ttl_seconds,
                    )
                    self._models_cache_next_retry_at = time.monotonic() + retry_backoff
                    logger.warning(
                        f"[upstream={self.name}] Failed to refresh /models ({exc}); "
                        f"serving stale cached models for up to {retry_backoff:g}s"
                    )
                    return copy.deepcopy(self._models_cache_payload)
                raise

            if _is_cacheable_models_payload(payload):
                cached_copy = copy.deepcopy(payload)
                effective_ttl = (
                    min(self.models_cache_ttl_seconds, EMPTY_MODELS_CACHE_TTL_SECONDS)
                    if not cached_copy["data"]
                    else self.models_cache_ttl_seconds
                )
                self._models_cache_payload = cached_copy
                self._models_cache_expires_at = time.monotonic() + effective_ttl
                self._models_cache_next_retry_at = 0.0
                logger.info(
                    f"[upstream={self.name}] Cached /models list "
                    f"({len(cached_copy['data'])} models, ttl={effective_ttl:g}s)"
                )
                return payload

            if not force_refresh and self._models_cache_payload is not None:
                retry_backoff = min(
                    MODELS_REFRESH_ERROR_BACKOFF_SECONDS,
                    self.models_cache_ttl_seconds,
                )
                self._models_cache_next_retry_at = time.monotonic() + retry_backoff
                logger.warning(
                    f"[upstream={self.name}] Upstream returned non-cacheable /models payload; "
                    f"serving stale cached models for up to {retry_backoff:g}s"
                )
                return copy.deepcopy(self._models_cache_payload)

            return payload

    async def call_with_retry(self, path: str, body: dict | None = None, method: str = "POST"):
        model = normalize_model_name(body)
        scope_label = self._format_scope_log(model, self._normalize_scope_model(model))
        session = _RetrySession()
        try:
            self._check_pre_request_cooldown(is_stream=False, model=model, session=session)

            while True:
                api_key = await self._pick_next_key(session.tried_keys, model=model)
                if api_key is None:
                    break

                logger.info(
                    f"Using API key (attempt {session.attempts + 1}, {scope_label}): {mask_key(api_key)}"
                )
                client, owns_client = self._http_client_getter()

                try:
                    if not await self.enforce_throttle(api_key, model=model):
                        logger.info(
                            f"Key {mask_key(api_key)} ({scope_label}) entered cooldown while waiting; skipping request."
                        )
                        session.tried_keys.add(api_key)
                        continue

                    if session.attempts == 0:
                        self._check_pre_request_cooldown(is_stream=False, model=model, session=session)
                    else:
                        breaker_entry = self.scope_5xx_cooldown_until.get(self._normalize_scope_model(model))
                        if (
                            breaker_entry is not None
                            and time.monotonic() < breaker_entry[0]
                            and session.last_error is not None
                        ):
                            raise session.last_error

                    session.attempts += 1
                    url = f"{self.base_url}{path}"
                    headers = {"Authorization": f"Bearer {api_key}"}
                    if method.upper() != "GET":
                        headers["Content-Type"] = "application/json"
                    req_timeout = self.build_timeout()
                    if method.upper() == "GET":
                        response = await client.get(url, headers=headers, timeout=req_timeout)
                    else:
                        response = await client.post(url, json=body, headers=headers, timeout=req_timeout)

                    if response.status_code == 200:
                        try:
                            data = response.json()
                        except ValueError as exc:
                            logger.error(
                                f"Upstream returned invalid JSON ({scope_label}) with key {mask_key(api_key)}: {exc}"
                            )
                            raise HTTPException(
                                status_code=502,
                                detail="Invalid JSON response received from upstream.",
                            )
                        self._record_success(api_key, model=model)
                        logger.info(f"Request successful with key {mask_key(api_key)} ({scope_label})")
                        return data

                    self._handle_upstream_error_response(
                        response.status_code,
                        response.text,
                        response.headers,
                        api_key,
                        session,
                        is_stream=False,
                        model=model,
                    )

                except HTTPException:
                    raise

                except asyncio.CancelledError:
                    raise

                except httpx.ReadTimeout as e:
                    timeout_detail = str(e) or f"read timeout after {self.upstream_read_timeout:g}s"
                    logger.error(
                        f"Upstream read timeout ({self.upstream_read_timeout:g}s, {scope_label}) "
                        f"with key {mask_key(api_key)}: {timeout_detail}"
                    )
                    raise HTTPException(
                        status_code=504,
                        detail=f"Upstream request timed out: {timeout_detail}",
                        headers=self._build_error_headers(attempts=session.attempts),
                    )

                except Exception as e:
                    should_retry = self._record_transport_error(
                        e,
                        api_key,
                        session,
                        is_stream=False,
                        model=model,
                        phase_label="Transport error",
                    )
                    if not should_retry:
                        assert session.last_error is not None
                        raise session.last_error

                finally:
                    if owns_client:
                        with anyio.CancelScope(shield=True):
                            await client.aclose()

            if session.attempts == 0:
                self._check_pre_request_cooldown(is_stream=False, model=model, session=session)
            if session.last_error is not None:
                if (
                    session.last_error_kind == "rate_limit"
                    and self._all_keys_in_rate_limit_cooldown(model=model)
                ):
                    self._raise_all_keys_exhausted(
                        is_stream=False,
                        model=model,
                        attempts=session.attempts,
                    )
                raise session.last_error
            self._raise_all_keys_exhausted(
                is_stream=False,
                model=model,
                attempts=session.attempts,
                from_cooldown=True,
            )
        finally:
            self._release_half_open_probe(session)

    async def call_streaming_with_retry(self, path: str, body: dict):
        model = normalize_model_name(body)
        scope_label = self._format_scope_log(model, self._normalize_scope_model(model))
        state_from_ctx = _stream_retry_state.get()
        owns_session = state_from_ctx is None
        session = _RetrySession() if owns_session else state_from_ctx

        try:
            if session.attempts == 0:
                self._check_pre_request_cooldown(is_stream=True, model=model, session=session)

            while True:
                api_key = await self._pick_next_key(session.tried_keys, model=model)
                if api_key is None:
                    break

                logger.info(
                    f"Using API key (stream, attempt {session.attempts + 1}, {scope_label}): {mask_key(api_key)}"
                )
                client, owns_client = self._http_client_getter()
                response = None

                try:
                    if not await self.enforce_throttle(api_key, model=model):
                        await _close_stream_resources(response, client, owns_client)
                        logger.info(
                            f"Key {mask_key(api_key)} ({scope_label}) entered cooldown while waiting; skipping streaming request."
                        )
                        session.tried_keys.add(api_key)
                        continue

                    if session.attempts == 0:
                        self._check_pre_request_cooldown(is_stream=True, model=model, session=session)
                    else:
                        breaker_entry = self.scope_5xx_cooldown_until.get(self._normalize_scope_model(model))
                        if (
                            breaker_entry is not None
                            and time.monotonic() < breaker_entry[0]
                            and session.last_error is not None
                        ):
                            raise session.last_error

                    session.attempts += 1
                    url = f"{self.base_url}{path}"
                    request = client.build_request(
                        "POST",
                        url,
                        json=body,
                        headers={
                            "Authorization": f"Bearer {api_key}",
                            "Content-Type": "application/json",
                        },
                        timeout=self.build_timeout(),
                    )
                    response = await client.send(request, stream=True)

                    if response.status_code == 200:
                        self._record_success(api_key, model=model)
                        logger.info(f"Streaming request successful with key {mask_key(api_key)} ({scope_label})")
                        session.last_error = None
                        session.last_error_kind = None
                        return response, client, owns_client, api_key

                    status_code = response.status_code
                    resp_headers = response.headers
                    error_body = await response.aread()
                    await _close_stream_resources(response, client, owns_client)
                    response = None
                    owns_client = False
                    error_text = error_body.decode(errors="replace")

                    self._handle_upstream_error_response(
                        status_code,
                        error_text,
                        resp_headers,
                        api_key,
                        session,
                        is_stream=True,
                        model=model,
                    )

                except HTTPException:
                    await _close_stream_resources(response, client, owns_client)
                    raise

                except httpx.ReadTimeout as e:
                    await _close_stream_resources(response, client, owns_client)
                    timeout_detail = str(e) or f"read timeout after {self.upstream_read_timeout:g}s"
                    logger.error(
                        f"[Stream] Upstream read timeout ({self.upstream_read_timeout:g}s, {scope_label}) "
                        f"with key {mask_key(api_key)}: {timeout_detail}"
                    )
                    raise HTTPException(
                        status_code=504,
                        detail=f"Upstream streaming request timed out: {timeout_detail}",
                        headers=self._build_error_headers(attempts=session.attempts),
                    )

                except asyncio.CancelledError:
                    await _close_stream_resources(response, client, owns_client)
                    raise

                except Exception as e:
                    await _close_stream_resources(response, client, owns_client)
                    should_retry = self._record_transport_error(
                        e,
                        api_key,
                        session,
                        is_stream=True,
                        model=model,
                        phase_label="Streaming transport error",
                    )
                    if not should_retry:
                        assert session.last_error is not None
                        raise session.last_error

            if session.attempts == 0:
                self._check_pre_request_cooldown(is_stream=True, model=model, session=session)
            if session.last_error is not None:
                if (
                    session.last_error_kind == "rate_limit"
                    and self._all_keys_in_rate_limit_cooldown(model=model)
                ):
                    self._raise_all_keys_exhausted(
                        is_stream=True,
                        model=model,
                        attempts=session.attempts,
                    )
                raise session.last_error
            self._raise_all_keys_exhausted(
                is_stream=True,
                model=model,
                attempts=session.attempts,
                from_cooldown=True,
            )
        finally:
            if owns_session:
                self._release_half_open_probe(session)

    async def stream_chat_completion_response(
        self,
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
        heartbeat_interval = max(0.0, float(self.sse_heartbeat_interval))
        heartbeat_mode = self.sse_heartbeat_mode
        pre_wait = max(0.0, float(self.stream_pre_response_wait))
        if heartbeat_interval > 0:
            pre_wait = min(pre_wait, heartbeat_interval)
        heartbeats_sent = 0
        disconnect_reason: str | None = None
        done_enqueued = False
        saw_done_sent = False
        headers_received = asyncio.Event()

        async def upstream_runner() -> None:
            nonlocal done_enqueued
            retry_session = _RetrySession()
            has_emitted_data = False
            state_token = _stream_retry_state.set(retry_session)

            try:
                while True:
                    response = None
                    client = None
                    owns_client = False
                    used_api_key: str | None = None
                    pending_tool_calls: dict[tuple[int, int], dict] = {}
                    stream_state: dict = {}
                    event_lines: list[str] = []
                    logged_finished = False
                    done_enqueued = False
                    anthropic_converter = (
                        AnthropicStreamConverter(anthropic_model) if is_anthropic else None
                    )

                    def _log_stream_finished() -> None:
                        nonlocal logged_finished
                        if logged_finished or used_api_key is None:
                            return
                        logged_finished = True
                        if is_gemini:
                            if stream_state.get("normalized_index") or stream_state.get(
                                "normalized_finish_reason"
                            ):
                                logger.info(
                                    f"[upstream={self.name}] Normalized Gemini stream tool_calls "
                                    f"(index={bool(stream_state.get('normalized_index'))}, "
                                    f"finish_reason={bool(stream_state.get('normalized_finish_reason'))})"
                                )
                            usage_summary = stream_state.get("usage_summary")
                            if usage_summary:
                                logger.info(
                                    f"[upstream={self.name}] Gemini stream usage "
                                    f"(prompt={usage_summary['prompt_tokens']}, "
                                    f"completion={usage_summary['completion_tokens']}, "
                                    f"reasoning={usage_summary['reasoning_tokens']}, "
                                    f"total={usage_summary['total_tokens']}, "
                                    f"inferred={usage_summary['inferred']})"
                                )
                            if not stream_state.get("saw_content") and not stream_state.get(
                                "saw_tool_calls"
                            ):
                                logger.warning(
                                    f"[upstream={self.name}] Gemini stream finished with empty content and no tool_calls "
                                    f"(finish_reasons={stream_state.get('finish_reasons', [])})"
                                )

                        logger.info(
                            f"[upstream={self.name}] Streaming completely finished with key {mask_key(used_api_key)}"
                        )

                    try:
                        response, client, owns_client, used_api_key = await self.call_streaming_with_retry(
                            "/chat/completions", body
                        )
                        headers_received.set()

                        async for line in response.aiter_lines():
                            if line:
                                if is_gemini:
                                    line = process_stream_line_for_gemini(
                                        line, pending_tool_calls, stream_state
                                    )
                                if line.startswith("data:") and line[5:].strip() == "[DONE]":
                                    stream_state["saw_done"] = True

                                if anthropic_converter is not None:
                                    if line.startswith("data:"):
                                        frames = anthropic_converter.process_openai_line(line)
                                        if anthropic_converter.finished:
                                            stream_state["saw_done"] = True
                                        for frame in frames:
                                            has_emitted_data = True
                                            await queue.put(("chunk", frame))
                                        if anthropic_converter.finished:
                                            done_enqueued = True
                                            break
                                    continue

                                event_lines.append(line)
                                if stream_state.get("saw_done"):
                                    payload_text = "\n".join(event_lines) + "\n\n"
                                    event_lines.clear()
                                    has_emitted_data = True
                                    await queue.put(("chunk", payload_text))
                                    done_enqueued = True
                                    break
                            elif event_lines:
                                is_data_event = any(not item.startswith(":") for item in event_lines)
                                payload_text = "\n".join(event_lines) + "\n\n"
                                event_lines.clear()
                                is_done_event = is_data_event and bool(stream_state.get("saw_done"))
                                if is_data_event:
                                    has_emitted_data = True
                                    await queue.put(("chunk", payload_text))
                                else:
                                    await queue.put(("comment", payload_text))
                                if is_done_event:
                                    done_enqueued = True
                                    break

                        if anthropic_converter is not None:
                            if not anthropic_converter.finished:
                                for frame in anthropic_converter.finish():
                                    has_emitted_data = True
                                    await queue.put(("chunk", frame))
                            stream_state["saw_done"] = True
                            done_enqueued = True
                        elif event_lines:
                            is_data_event = any(not item.startswith(":") for item in event_lines)
                            payload_text = "\n".join(event_lines) + "\n\n"
                            event_lines.clear()
                            is_done_event = is_data_event and bool(stream_state.get("saw_done"))
                            if is_data_event:
                                has_emitted_data = True
                                await queue.put(("chunk", payload_text))
                            else:
                                await queue.put(("comment", payload_text))
                            if is_done_event:
                                done_enqueued = True

                        _log_stream_finished()
                        await queue.put(("eof", bool(stream_state.get("saw_done"))))
                        return

                    except asyncio.CancelledError:
                        if done_enqueued or saw_done_sent:
                            _log_stream_finished()
                            return
                        elapsed = time.monotonic() - stream_started_at
                        diag_parts = [
                            f"upstream={self.name}",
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
                        timeout_detail = str(exc) or f"read timeout after {self.upstream_read_timeout:g}s"
                        key_info = f" with key {mask_key(used_api_key)}" if used_api_key else ""
                        logger.error(
                            f"[Stream] [upstream={self.name}] Upstream read timeout "
                            f"({self.upstream_read_timeout:g}s){key_info}: {timeout_detail}"
                        )
                        if event_lines and anthropic_converter is None:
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
                                        headers=self._build_error_headers(attempts=retry_session.attempts),
                                    ),
                                )
                            )
                        return

                    except httpx.TransportError as exc:
                        if not has_emitted_data and self._record_transport_error(
                            exc,
                            used_api_key,
                            retry_session,
                            is_stream=True,
                            model=stream_model,
                            phase_label="Pre-chunk transport error",
                        ):
                            headers_received.clear()
                            await _close_stream_resources(response, client, owns_client)
                            response = None
                            client = None
                            owns_client = False
                            continue

                        err_detail = str(exc) or type(exc).__name__
                        if event_lines and anthropic_converter is None:
                            if any(not item.startswith(":") for item in event_lines):
                                has_emitted_data = True
                                await queue.put(("chunk", "\n".join(event_lines) + "\n\n"))
                            else:
                                await queue.put(("comment", "\n".join(event_lines) + "\n\n"))
                            event_lines.clear()
                        if has_emitted_data:
                            await queue.put(("error", exc))
                        elif retry_session.last_error is not None:
                            await queue.put(("error", retry_session.last_error))
                        else:
                            await queue.put(
                                (
                                    "error",
                                    HTTPException(
                                        status_code=502,
                                        detail=f"Upstream streaming request failed: {err_detail}",
                                        headers=self._build_error_headers(attempts=retry_session.attempts),
                                    ),
                                )
                            )
                        return

                    except Exception as exc:
                        err_detail = str(exc) or type(exc).__name__
                        logger.error(f"[upstream={self.name}] Error during streaming: {err_detail}")
                        if event_lines and anthropic_converter is None:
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
                self._release_half_open_probe(retry_session)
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
                if saw_done_sent or done_enqueued:
                    return
                if await _is_request_disconnected(request):
                    if saw_done_sent or done_enqueued:
                        return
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

        if heartbeat_interval <= 0 or pre_wait > 0:
            get_task = asyncio.create_task(queue.get())
            done: set[asyncio.Task] = set()
            headers_task: asyncio.Task[bool] | None = None
            try:
                if heartbeat_interval > 0:
                    deadline = time.monotonic() + pre_wait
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
                else:
                    # Heartbeat disabled: never flush HTTP 200 OK while still retrying 429/503;
                    # wait until upstream either returns 200 OK headers or fails with an error.
                    while True:
                        if not headers_received.is_set():
                            headers_task = asyncio.create_task(headers_received.wait())
                            wait_tasks_hdr: set[asyncio.Task] = {get_task, headers_task}
                            if disconnect_task is not None and not disconnect_task.done():
                                wait_tasks_hdr.add(disconnect_task)
                            done, _ = await asyncio.wait(
                                wait_tasks_hdr,
                                return_when=asyncio.FIRST_COMPLETED,
                            )
                            if not headers_task.done():
                                headers_task.cancel()
                            with anyio.CancelScope(shield=True):
                                await asyncio.gather(headers_task, return_exceptions=True)
                            headers_task = None
                            if disconnect_task is not None and disconnect_task in done and disconnected_by_watch:
                                break
                            if get_task in done:
                                break
                            if headers_received.is_set():
                                if pre_wait <= 0:
                                    done = set()
                                    break
                                continue
                            continue

                        if pre_wait <= 0:
                            done = set()
                            break

                        deadline = time.monotonic() + pre_wait
                        while True:
                            wait_tasks_chunk: set[asyncio.Task] = {get_task}
                            if disconnect_task is not None and not disconnect_task.done():
                                wait_tasks_chunk.add(disconnect_task)
                            remaining = deadline - time.monotonic()
                            if remaining <= 0:
                                done = set()
                                break
                            done, _ = await asyncio.wait(
                                wait_tasks_chunk,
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

                        if (
                            (disconnect_task is not None and disconnect_task in done and disconnected_by_watch)
                            or get_task in done
                            or headers_received.is_set()
                        ):
                            break
            except BaseException:
                if disconnect_reason is None:
                    disconnect_reason = "pre_wait_cancelled"
                cancel_upstream()
                if headers_task is not None and not headers_task.done():
                    headers_task.cancel()
                if disconnect_task is not None and not disconnect_task.done():
                    disconnect_task.cancel()
                if not get_task.done():
                    get_task.cancel()
                with anyio.CancelScope(shield=True):
                    abort_tasks: list[asyncio.Task] = [upstream_task, get_task]
                    if headers_task is not None:
                        abort_tasks.append(headers_task)
                    if disconnect_task is not None:
                        abort_tasks.append(disconnect_task)
                    await asyncio.gather(*abort_tasks, return_exceptions=True)
                raise

            if disconnect_task is not None and disconnect_task in done and disconnected_by_watch:
                cancel_upstream()
                if not get_task.done():
                    get_task.cancel()
                with anyio.CancelScope(shield=True):
                    await asyncio.gather(
                        upstream_task, get_task, disconnect_task, return_exceptions=True
                    )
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
                    logger.error(f"[upstream={self.name}] Streaming setup error: {err}")
                    raise HTTPException(status_code=500, detail="Unexpected streaming error.")
                if (
                    initial_item[0] == "comment"
                    and heartbeat_interval > 0
                    and heartbeat_mode == "empty_delta"
                ):
                    send_initial_keepalive = True
            else:
                send_initial_keepalive = heartbeat_interval > 0
        else:
            send_initial_keepalive = heartbeat_interval > 0

        async def generate():
            nonlocal get_task, heartbeats_sent, disconnect_reason, saw_done_sent
            client_disconnected = False
            try:
                if send_initial_keepalive:
                    if await _is_request_disconnected(request):
                        if not saw_done_sent and not done_enqueued:
                            client_disconnected = True
                            if disconnect_reason is None:
                                disconnect_reason = "initial_heartbeat_check"
                            cancel_upstream()
                        return
                    heartbeats_sent += 1
                    yield (
                        build_anthropic_ping_frame()
                        if is_anthropic
                        else self._build_sse_heartbeat_frame(heartbeat_model, stream_id)
                    )

                if initial_item is not None:
                    kind, payload = initial_item
                    if kind == "eof":
                        saw_done_sent = bool(payload)
                        return
                    if kind == "error":
                        if is_anthropic:
                            err_payload = self._format_anthropic_stream_error_payload(payload)
                            yield format_anthropic_sse("error", err_payload)
                        else:
                            err_payload = self._format_stream_error_payload(payload)
                            yield f"data: {json.dumps(err_payload, ensure_ascii=False)}\n\n"
                        return
                    is_terminal_chunk = kind == "chunk" and _is_terminal_sse_chunk(
                        payload, is_anthropic=is_anthropic
                    )
                    yield payload
                    if is_terminal_chunk:
                        saw_done_sent = True

                next_heartbeat_at = (
                    time.monotonic() + heartbeat_interval if heartbeat_interval > 0 else None
                )
                while True:
                    if disconnected_by_watch:
                        if not saw_done_sent and not done_enqueued:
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
                        if not saw_done_sent and not done_enqueued:
                            client_disconnected = True
                            cancel_upstream()
                        break

                    if get_task in done:
                        kind, payload = get_task.result()
                        get_task = None

                        if kind == "eof":
                            saw_done_sent = saw_done_sent or bool(payload)
                            break
                        if kind == "error":
                            if is_anthropic:
                                err_payload = self._format_anthropic_stream_error_payload(payload)
                                yield format_anthropic_sse("error", err_payload)
                            else:
                                err_payload = self._format_stream_error_payload(payload)
                                yield f"data: {json.dumps(err_payload, ensure_ascii=False)}\n\n"
                            break
                        is_terminal_chunk = kind == "chunk" and _is_terminal_sse_chunk(
                            payload, is_anthropic=is_anthropic
                        )
                        yield payload
                        if is_terminal_chunk:
                            saw_done_sent = True
                        if heartbeat_interval > 0 and (
                            kind != "comment" or heartbeat_mode != "empty_delta"
                        ):
                            next_heartbeat_at = time.monotonic() + heartbeat_interval
                        continue

                    if disconnect_task is not None and disconnect_task in done:
                        continue

                    if await _is_request_disconnected(request):
                        if not saw_done_sent and not done_enqueued:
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
                            else self._build_sse_heartbeat_frame(heartbeat_model, stream_id)
                        )
                        next_heartbeat_at = time.monotonic() + heartbeat_interval

            except (GeneratorExit, asyncio.CancelledError):
                client_disconnected = True
                if not saw_done_sent and not done_enqueued:
                    if disconnect_reason is None:
                        disconnect_reason = "stream_cancelled"
                    cancel_upstream()
                raise
            finally:
                if disconnect_task is not None and not disconnect_task.done():
                    disconnect_task.cancel()
                if get_task is not None and not get_task.done():
                    get_task.cancel()
                if not saw_done_sent and not done_enqueued:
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


class UpstreamRouter:
    """Strict `<channel>/<model>` prefix router with NO cross-upstream failover."""

    def __init__(
        self,
        upstreams: list[UpstreamRuntime],
        multi_mode: bool,
        global_anthropic_model_map: dict[str, str] | None = None,
    ):
        if not upstreams:
            raise RuntimeError("At least one upstream runtime is required")
        self.ordered = list(upstreams)
        self.by_name = {u.name.lower(): u for u in upstreams}
        self.multi_mode = multi_mode
        self.global_anthropic_model_map: dict[str, str] = dict(global_anthropic_model_map or {})

    @property
    def channel_names(self) -> list[str]:
        return [u.name for u in self.ordered]

    def get_by_name(self, name: str) -> UpstreamRuntime | None:
        return self.by_name.get(name.strip().lower())

    def resolve(
        self,
        raw_model: str | None,
        *,
        allowed_channels: list[str] | None = None,
    ) -> tuple[UpstreamRuntime, str]:
        cleaned = str(raw_model or "").strip()

        if not self.multi_mode:
            single = self.ordered[0]
            if "/" in cleaned:
                prefix, _, rest = cleaned.partition("/")
                if prefix.strip().lower() == single.name.lower() and rest.strip():
                    return single, rest.strip()
            return single, cleaned

        visible_channels = allowed_channels if allowed_channels is not None else self.channel_names
        channels_hint = ", ".join(visible_channels)
        if not cleaned or "/" not in cleaned:
            raise HTTPException(
                status_code=400,
                detail=(
                    f"Model must use '<channel>/<model>' prefix format. "
                    f"Available channels: {channels_hint}."
                ),
            )

        channel_raw, _, model_raw = cleaned.partition("/")
        channel_key = channel_raw.strip().lower()
        stripped_model = model_raw.strip()

        upstream = self.by_name.get(channel_key)
        if upstream is None:
            raise HTTPException(
                status_code=400,
                detail=(
                    f"Unknown upstream channel '{channel_raw.strip()}'. "
                    f"Available channels: {channels_hint}."
                ),
            )
        if allowed_channels is not None and upstream.name not in allowed_channels:
            return upstream, stripped_model
        if not stripped_model:
            raise HTTPException(
                status_code=400,
                detail=(
                    f"Missing model name after channel prefix '{upstream.name}/'. "
                    f"Expected '<channel>/<model>'."
                ),
            )

        return upstream, stripped_model
