import json
import math
import os
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional
from urllib.parse import urlsplit
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from pydantic import BaseModel, PrivateAttr, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


_BUILTIN_RESET_TIMEZONES = {
    "utc": "UTC",
    "america/los_angeles": "America/Los_Angeles",
    "us/pacific": "US/Pacific",
}


def _normalize_and_validate_reset_timezone(value: Optional[str]) -> Optional[str]:
    if value is None:
        return None
    cleaned = str(value).strip()
    if not cleaned:
        return None
    builtin = _BUILTIN_RESET_TIMEZONES.get(cleaned.lower())
    if builtin is not None:
        return builtin
    try:
        ZoneInfo(cleaned)
    except (ZoneInfoNotFoundError, ValueError) as exc:
        raise ValueError(
            f"Unsupported rpd_reset_timezone '{cleaned}'. Use 'UTC', 'America/Los_Angeles', "
            f"or install tzdata for other IANA timezones."
        ) from exc
    return cleaned


def _normalize_non_empty_list(values: List[str], field_name: str) -> List[str]:
    cleaned: list[str] = []
    seen: set[str] = set()
    for item in values:
        stripped = str(item).strip()
        if not stripped or stripped in seen:
            continue
        seen.add(stripped)
        cleaned.append(stripped)
    if not cleaned:
        raise ValueError(f"{field_name} must contain at least one non-empty value")
    return cleaned


def _validate_base_url(value: str) -> str:
    cleaned = value.strip().rstrip("/")
    if not cleaned:
        raise ValueError("BASE_URL must not be empty")
    parsed = urlsplit(cleaned)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        raise ValueError("BASE_URL must be a valid http:// or https:// URL")
    return cleaned


def _validate_model_map(value: Dict[str, str]) -> Dict[str, str]:
    cleaned: dict[str, str] = {}
    for k, v in value.items():
        key = str(k).strip()
        target = str(v).strip()
        if key and target:
            cleaned[key] = target
    return cleaned


class UpstreamConfig(BaseModel):
    name: str
    base_url: str
    api_keys: List[str]
    allowed_tokens: Optional[List[str]] = None
    backend_mode: Optional[Literal["generic", "gemini"]] = None
    gemini_include_thoughts: Optional[bool] = None
    anthropic_model_map: Optional[Dict[str, str]] = None
    global_throttle_interval: Optional[float] = None
    key_throttle_interval: Optional[float] = None
    rpm_cooldown_seconds: Optional[float] = None
    rpd_cooldown_seconds: Optional[float] = None
    rpd_reset_timezone: Optional[str] = None
    server_error_cooldown_seconds: Optional[float] = None
    max_rpm_key_retries: Optional[int] = None
    max_tpm_key_retries: Optional[int] = None
    max_transient_retries: Optional[int] = None
    rate_limit_per_model: Optional[bool] = None
    upstream_read_timeout: Optional[float] = None
    sse_heartbeat_interval: Optional[float] = None
    sse_heartbeat_mode: Optional[Literal["comment", "empty_delta"]] = None
    stream_pre_response_wait: Optional[float] = None
    models_cache_ttl_seconds: Optional[float] = None

    @model_validator(mode="before")
    @classmethod
    def normalize_field_case(cls, data: Any) -> Any:
        if isinstance(data, dict):
            return {str(k).strip().lower(): v for k, v in data.items()}
        return data

    @field_validator("name")
    @classmethod
    def validate_name(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Upstream name must not be empty")
        if "/" in cleaned or any(ch.isspace() for ch in cleaned):
            raise ValueError("Upstream name must not contain '/' or whitespace")
        return cleaned

    @field_validator("base_url")
    @classmethod
    def validate_upstream_base_url(cls, value: str) -> str:
        return _validate_base_url(value)

    @field_validator("api_keys")
    @classmethod
    def validate_upstream_api_keys(cls, value: List[str]) -> List[str]:
        return _normalize_non_empty_list(value, "api_keys")

    @field_validator("allowed_tokens")
    @classmethod
    def validate_upstream_allowed_tokens(cls, value: Optional[List[str]]) -> Optional[List[str]]:
        if value is None:
            return None
        return _normalize_non_empty_list(value, "allowed_tokens")

    @field_validator("backend_mode", mode="before")
    @classmethod
    def normalize_backend_mode(cls, value):
        if isinstance(value, str):
            cleaned = value.strip().lower()
            return cleaned or None
        return value

    @field_validator("anthropic_model_map", mode="before")
    @classmethod
    def normalize_model_map(cls, value):
        if value is None:
            return None
        if isinstance(value, str) and not value.strip():
            return {}
        return value

    @field_validator("anthropic_model_map")
    @classmethod
    def validate_upstream_model_map(cls, value: Optional[Dict[str, str]]) -> Optional[Dict[str, str]]:
        if value is None:
            return None
        return _validate_model_map(value)

    @field_validator("sse_heartbeat_mode", mode="before")
    @classmethod
    def normalize_hb_mode(cls, value):
        if isinstance(value, str):
            cleaned = value.strip().lower()
            return cleaned or None
        return value

    @field_validator("rpd_reset_timezone")
    @classmethod
    def validate_upstream_rpd_reset_timezone(cls, value: Optional[str]) -> Optional[str]:
        return _normalize_and_validate_reset_timezone(value)

    @field_validator(
        "global_throttle_interval",
        "key_throttle_interval",
        "rpm_cooldown_seconds",
        "rpd_cooldown_seconds",
        "server_error_cooldown_seconds",
        "sse_heartbeat_interval",
        "stream_pre_response_wait",
        "models_cache_ttl_seconds",
    )
    @classmethod
    def validate_non_negative_float(cls, value: Optional[float]) -> Optional[float]:
        if value is None:
            return None
        if not math.isfinite(value) or value < 0:
            raise ValueError("Interval/cooldown seconds must be finite and >= 0")
        return value

    @field_validator("max_rpm_key_retries", "max_tpm_key_retries", "max_transient_retries")
    @classmethod
    def validate_non_negative_int(cls, value: Optional[int]) -> Optional[int]:
        if value is None:
            return None
        if value < 0:
            raise ValueError("Retry count must be >= 0")
        return value

    @field_validator("upstream_read_timeout")
    @classmethod
    def validate_timeout(cls, value: Optional[float]) -> Optional[float]:
        if value is None:
            return None
        if not math.isfinite(value) or value <= 0:
            raise ValueError("upstream_read_timeout must be finite and > 0")
        return value


class Settings(BaseSettings):
    ALLOWED_TOKENS: Optional[List[str]] = None
    _multi_upstream: bool = PrivateAttr(default=False)

    # 多上游配置（优先于单上游配置；二选一：UPSTREAMS_FILE 或 UPSTREAMS）
    UPSTREAMS_FILE: Optional[str] = None
    UPSTREAMS: Optional[List[UpstreamConfig]] = None

    # 单上游配置（向后兼容；未配置 UPSTREAMS / UPSTREAMS_FILE 时必填）
    API_KEYS: Optional[List[str]] = None
    BASE_URL: Optional[str] = None

    # 全局默认值（单上游直接使用；多上游中未单独覆盖的字段自动继承这些默认值）
    BACKEND_MODE: Optional[Literal["generic", "gemini"]] = None
    GEMINI_INCLUDE_THOUGHTS: bool = False  # Gemini 模式下是否将 reasoning_effort 自动转换为带 include_thoughts=true 的 thinking_config
    ANTHROPIC_MODEL_MAP: Dict[str, str] = {}  # 可选：Anthropic 接口模型名到上游模型名的映射
    GLOBAL_THROTTLE_INTERVAL: float = 1.0  # 全局最小发送间隔（秒）
    KEY_THROTTLE_INTERVAL: float = 6.0     # 同一 Key 最小使用间隔（秒）
    RPM_COOLDOWN_SECONDS: float = 60.0             # RPM/TPM/通用 429 触发后该 key 的固定冷却时长（秒，与更大的 Retry-After 取较大值）
    RPD_COOLDOWN_SECONDS: float = 14400.0          # RPD/TPD 每日限额 429 触发后该 key 的兜底长冷却时长（秒；配置 RPD_RESET_TIMEZONE 后按重置午夜计算，0 表示禁用）
    RPD_RESET_TIMEZONE: Optional[str] = None       # 可选：RPD/TPD 配额重置时区（如 "America/Los_Angeles" 或 "UTC"）；未返回 Retry-After 时优先按该时区下一个 00:00 冷却
    SERVER_ERROR_COOLDOWN_SECONDS: float = 60.0    # 5xx（如 503）/瞬时网络异常触发后的固定冷却时长（秒，同时用于单 Key 与作用域熔断，与更大的 Retry-After 取较大值）
    MAX_RPM_KEY_RETRIES: int = 1                   # RPM/RPD 429 时单次请求最多额外切换的 Key 次数（0 表示立即终止）
    MAX_TPM_KEY_RETRIES: int = 1                   # TPM/TPD 429 时单次请求最多额外切换的 Key 次数（0 表示立即终止）
    MAX_TRANSIENT_RETRIES: int = 1                 # 服务端报错（5xx）与瞬时网络故障时最多切换不同 Key 重试的次数（0 表示不重试）
    RATE_LIMIT_PER_MODEL: bool = False     # 是否按 (Key, Model) 独立统计限频、冷却与轮询；默认 false 按整个 Key（账号）合并统计，更安全
    UPSTREAM_READ_TIMEOUT: float = 600.0   # 上游读取超时时长（秒）
    SSE_HEARTBEAT_INTERVAL: float = 0.0   # 流式等待/保活 SSE 心跳间隔（秒，默认 0 表示禁用）
    SSE_HEARTBEAT_MODE: Literal["comment", "empty_delta"] = "comment"  # SSE 心跳帧格式："comment"（: keep-alive）或 "empty_delta"
    STREAM_PRE_RESPONSE_WAIT: float = 2.0  # 流式发送首帧响应头前的宽限等待时长（秒，0 表示立即进入流式心跳）
    MODELS_CACHE_TTL_SECONDS: float = 86400.0  # /v1/models 模型列表单上游内存缓存时长（秒，默认 86400s 即 1 天，0 表示禁用缓存）

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=True,
        # 同时从环境变量和.env文件获取配置
        env_nested_delimiter="__",
        extra="ignore",
    )

    @field_validator("API_KEYS")
    @classmethod
    def validate_api_keys(cls, value: Optional[List[str]]) -> Optional[List[str]]:
        if value is None:
            return None
        return _normalize_non_empty_list(value, "API_KEYS")

    @field_validator("ALLOWED_TOKENS")
    @classmethod
    def validate_allowed_tokens(cls, value: Optional[List[str]]) -> Optional[List[str]]:
        if value is None:
            return None
        return _normalize_non_empty_list(value, "ALLOWED_TOKENS")

    @field_validator("UPSTREAMS", mode="before")
    @classmethod
    def normalize_empty_upstreams(cls, value):
        if isinstance(value, str) and not value.strip():
            return None
        return value

    @field_validator("BASE_URL", mode="before")
    @classmethod
    def normalize_empty_base_url(cls, value):
        if isinstance(value, str) and not value.strip():
            return None
        return value

    @field_validator("BASE_URL")
    @classmethod
    def validate_base_url(cls, value: Optional[str]) -> Optional[str]:
        if value is None:
            return None
        return _validate_base_url(value)

    @field_validator("UPSTREAMS_FILE", mode="before")
    @classmethod
    def normalize_empty_upstreams_file(cls, value):
        if isinstance(value, str) and not value.strip():
            return None
        return value

    @field_validator("BACKEND_MODE", mode="before")
    @classmethod
    def normalize_empty_backend_mode(cls, value):
        if isinstance(value, str):
            cleaned = value.strip().lower()
            return cleaned or None
        return value

    @field_validator("ANTHROPIC_MODEL_MAP", mode="before")
    @classmethod
    def normalize_anthropic_model_map(cls, value):
        if value is None:
            return {}
        if isinstance(value, str) and not value.strip():
            return {}
        return value

    @field_validator("ANTHROPIC_MODEL_MAP")
    @classmethod
    def validate_anthropic_model_map(cls, value: Dict[str, str]) -> Dict[str, str]:
        return _validate_model_map(value)

    @field_validator("SSE_HEARTBEAT_MODE", mode="before")
    @classmethod
    def normalize_sse_heartbeat_mode(cls, value):
        if isinstance(value, str):
            cleaned = value.strip().lower()
            return cleaned or "comment"
        return value

    @field_validator("RPD_RESET_TIMEZONE")
    @classmethod
    def validate_rpd_reset_timezone(cls, value: Optional[str]) -> Optional[str]:
        return _normalize_and_validate_reset_timezone(value)

    @field_validator(
        "GLOBAL_THROTTLE_INTERVAL",
        "KEY_THROTTLE_INTERVAL",
        "RPM_COOLDOWN_SECONDS",
        "RPD_COOLDOWN_SECONDS",
        "SERVER_ERROR_COOLDOWN_SECONDS",
        "SSE_HEARTBEAT_INTERVAL",
        "STREAM_PRE_RESPONSE_WAIT",
        "MODELS_CACHE_TTL_SECONDS",
    )
    @classmethod
    def validate_non_negative_interval(cls, value: float) -> float:
        if not math.isfinite(value) or value < 0:
            raise ValueError("Interval/cooldown seconds must be finite and >= 0")
        return value

    @field_validator("MAX_RPM_KEY_RETRIES", "MAX_TPM_KEY_RETRIES", "MAX_TRANSIENT_RETRIES")
    @classmethod
    def validate_non_negative_retries(cls, value: int) -> int:
        if value < 0:
            raise ValueError("Retry count must be >= 0")
        return value

    @field_validator("UPSTREAM_READ_TIMEOUT")
    @classmethod
    def validate_positive_timeout(cls, value: float) -> float:
        if not math.isfinite(value) or value <= 0:
            raise ValueError("UPSTREAM_READ_TIMEOUT must be finite and > 0")
        return value

    @model_validator(mode="after")
    def load_and_validate_upstreams(self) -> "Settings":
        raw_upstreams: list[UpstreamConfig] = []
        configured_multi = False

        if self.UPSTREAMS is not None:
            configured_multi = True
            raw_upstreams = list(self.UPSTREAMS)
        elif self.UPSTREAMS_FILE:
            configured_multi = True
            file_path = Path(self.UPSTREAMS_FILE)
            if not file_path.is_file():
                raise ValueError(f"UPSTREAMS_FILE not found: {self.UPSTREAMS_FILE}")
            try:
                loaded = json.loads(file_path.read_text(encoding="utf-8"))
            except Exception as exc:
                raise ValueError(f"Failed to parse UPSTREAMS_FILE '{self.UPSTREAMS_FILE}': {exc}") from exc

            if isinstance(loaded, dict) and isinstance(loaded.get("upstreams"), list):
                items = loaded["upstreams"]
            elif isinstance(loaded, list):
                items = loaded
            else:
                raise ValueError("UPSTREAMS_FILE must contain a JSON array or {'upstreams': [...]}")

            raw_upstreams = [UpstreamConfig.model_validate(item) for item in items]

        if configured_multi:
            if not raw_upstreams:
                raise ValueError("UPSTREAMS / UPSTREAMS_FILE must define at least one upstream")
            seen_names: set[str] = set()
            for item in raw_upstreams:
                key = item.name.lower()
                if key in seen_names:
                    raise ValueError(f"Duplicate upstream channel name: '{item.name}'")
                seen_names.add(key)
            if any(item.allowed_tokens is None for item in raw_upstreams) and not self.ALLOWED_TOKENS:
                raise ValueError("ALLOWED_TOKENS is required when any upstream omits allowed_tokens")
            if self.ALLOWED_TOKENS is None:
                self.ALLOWED_TOKENS = []
            if self.ANTHROPIC_MODEL_MAP:
                for map_key, target in self.ANTHROPIC_MODEL_MAP.items():
                    ch_raw, sep, model_raw = target.partition("/")
                    if (
                        not sep
                        or ch_raw.strip().lower() not in seen_names
                        or not model_raw.strip()
                    ):
                        raise ValueError(
                            f"Invalid global ANTHROPIC_MODEL_MAP target '{target}' for key '{map_key}'. "
                            f"In multi-upstream mode, global ANTHROPIC_MODEL_MAP targets must use "
                            f"'<channel>/<model>' format referencing a configured upstream channel "
                            f"(or configure per-upstream anthropic_model_map in UPSTREAMS_FILE)."
                        )
            resolved = [
                self._resolve_upstream_defaults(item, inherit_anthropic_model_map=False)
                for item in raw_upstreams
            ]
            self.UPSTREAMS = resolved
            self._multi_upstream = True
        else:
            if not self.ALLOWED_TOKENS:
                raise ValueError("ALLOWED_TOKENS is required")
            if not self.BASE_URL:
                raise ValueError("BASE_URL is required when UPSTREAMS / UPSTREAMS_FILE is not configured")
            if not self.API_KEYS:
                raise ValueError("API_KEYS is required when UPSTREAMS / UPSTREAMS_FILE is not configured")
            self.UPSTREAMS = [
                self._resolve_upstream_defaults(
                    UpstreamConfig(
                        name="default",
                        base_url=self.BASE_URL,
                        api_keys=self.API_KEYS,
                    )
                )
            ]
            self._multi_upstream = False

        return self

    def _resolve_upstream_defaults(
        self,
        upstream: UpstreamConfig,
        *,
        inherit_anthropic_model_map: bool = True,
    ) -> UpstreamConfig:
        return upstream.model_copy(
            update={
                "allowed_tokens": (
                    list(upstream.allowed_tokens)
                    if upstream.allowed_tokens is not None
                    else list(self.ALLOWED_TOKENS or [])
                ),
                "backend_mode": upstream.backend_mode if upstream.backend_mode is not None else self.BACKEND_MODE,
                "gemini_include_thoughts": (
                    upstream.gemini_include_thoughts
                    if upstream.gemini_include_thoughts is not None
                    else self.GEMINI_INCLUDE_THOUGHTS
                ),
                "anthropic_model_map": (
                    dict(upstream.anthropic_model_map)
                    if upstream.anthropic_model_map is not None
                    else (dict(self.ANTHROPIC_MODEL_MAP) if inherit_anthropic_model_map else {})
                ),
                "global_throttle_interval": (
                    upstream.global_throttle_interval
                    if upstream.global_throttle_interval is not None
                    else self.GLOBAL_THROTTLE_INTERVAL
                ),
                "key_throttle_interval": (
                    upstream.key_throttle_interval
                    if upstream.key_throttle_interval is not None
                    else self.KEY_THROTTLE_INTERVAL
                ),
                "rpm_cooldown_seconds": (
                    upstream.rpm_cooldown_seconds
                    if upstream.rpm_cooldown_seconds is not None
                    else self.RPM_COOLDOWN_SECONDS
                ),
                "rpd_cooldown_seconds": (
                    upstream.rpd_cooldown_seconds
                    if upstream.rpd_cooldown_seconds is not None
                    else self.RPD_COOLDOWN_SECONDS
                ),
                "rpd_reset_timezone": (
                    upstream.rpd_reset_timezone
                    if upstream.rpd_reset_timezone is not None
                    else self.RPD_RESET_TIMEZONE
                ),
                "server_error_cooldown_seconds": (
                    upstream.server_error_cooldown_seconds
                    if upstream.server_error_cooldown_seconds is not None
                    else self.SERVER_ERROR_COOLDOWN_SECONDS
                ),
                "max_rpm_key_retries": (
                    upstream.max_rpm_key_retries
                    if upstream.max_rpm_key_retries is not None
                    else self.MAX_RPM_KEY_RETRIES
                ),
                "max_tpm_key_retries": (
                    upstream.max_tpm_key_retries
                    if upstream.max_tpm_key_retries is not None
                    else self.MAX_TPM_KEY_RETRIES
                ),
                "max_transient_retries": (
                    upstream.max_transient_retries
                    if upstream.max_transient_retries is not None
                    else self.MAX_TRANSIENT_RETRIES
                ),
                "rate_limit_per_model": (
                    upstream.rate_limit_per_model
                    if upstream.rate_limit_per_model is not None
                    else self.RATE_LIMIT_PER_MODEL
                ),
                "upstream_read_timeout": (
                    upstream.upstream_read_timeout
                    if upstream.upstream_read_timeout is not None
                    else self.UPSTREAM_READ_TIMEOUT
                ),
                "sse_heartbeat_interval": (
                    upstream.sse_heartbeat_interval
                    if upstream.sse_heartbeat_interval is not None
                    else self.SSE_HEARTBEAT_INTERVAL
                ),
                "sse_heartbeat_mode": (
                    upstream.sse_heartbeat_mode
                    if upstream.sse_heartbeat_mode is not None
                    else self.SSE_HEARTBEAT_MODE
                ),
                "stream_pre_response_wait": (
                    upstream.stream_pre_response_wait
                    if upstream.stream_pre_response_wait is not None
                    else self.STREAM_PRE_RESPONSE_WAIT
                ),
                "models_cache_ttl_seconds": (
                    upstream.models_cache_ttl_seconds
                    if upstream.models_cache_ttl_seconds is not None
                    else self.MODELS_CACHE_TTL_SECONDS
                ),
            }
        )

    @property
    def is_multi_upstream(self) -> bool:
        return self._multi_upstream


# 优先从环境变量获取,如果没有则从.env文件获取
settings = Settings(_env_file=os.getenv("ENV_FILE", ".env"))
