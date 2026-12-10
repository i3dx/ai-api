import math
import os
from typing import List, Literal, Optional

from pydantic import field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


def _normalize_non_empty_list(values: List[str], field_name: str) -> List[str]:
    cleaned: list[str] = []
    seen: set[str] = set()
    for item in values:
        stripped = item.strip()
        if not stripped or stripped in seen:
            continue
        seen.add(stripped)
        cleaned.append(stripped)
    if not cleaned:
        raise ValueError(f"{field_name} must contain at least one non-empty value")
    return cleaned


class Settings(BaseSettings):
    API_KEYS: List[str]
    ALLOWED_TOKENS: List[str]
    BASE_URL: str
    BACKEND_MODE: Optional[Literal["generic", "gemini"]] = None
    GEMINI_INCLUDE_THOUGHTS: bool = False  # Gemini 模式下是否将 reasoning_effort 自动转换为带 include_thoughts=true 的 thinking_config
    GLOBAL_THROTTLE_INTERVAL: float = 1.0  # 全局最小发送间隔（秒）
    KEY_THROTTLE_INTERVAL: float = 6.0     # 同一 Key 最小使用间隔（秒）
    RPM_COOLDOWN_SECONDS: float = 60.0     # RPM 429 触发后该 key 的冷却时长（秒）
    RPD_COOLDOWN_SECONDS: float = 3600.0   # RPD 429 触发后该 key 的冷却时长（秒）
    MAX_RPM_KEY_RETRIES: int = 2           # RPM/RPD 429 时单次请求最多额外切换的 Key 次数（0 表示立即终止）
    MAX_TPM_KEY_RETRIES: int = 2           # TPM/TPD 429 时单次请求最多额外切换的 Key 次数（0 表示立即终止）
    MAX_TRANSIENT_RETRIES: int = 1         # 服务端报错（5xx）与瞬时网络故障时最多切换不同 Key 重试的次数（0 表示不重试）
    RATE_LIMIT_PER_MODEL: bool = False     # 是否按 (Key, Model) 独立统计限频、冷却与轮询；默认 false 按整个 Key（账号）合并统计，更安全
    UPSTREAM_READ_TIMEOUT: float = 600.0   # 上游读取超时时长（秒）
    SSE_HEARTBEAT_INTERVAL: float = 0.0   # 流式等待/保活 SSE 心跳间隔（秒，默认 0 表示禁用）
    SSE_HEARTBEAT_MODE: Literal["comment", "empty_delta"] = "comment"  # SSE 心跳帧格式："comment"（: keep-alive）或 "empty_delta"（空 delta 的标准 OpenAI data 帧）
    STREAM_PRE_RESPONSE_WAIT: float = 2.0  # 流式发送首帧响应头前的宽限等待时长（秒，0 表示立即进入流式心跳）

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
    def validate_api_keys(cls, value: List[str]) -> List[str]:
        return _normalize_non_empty_list(value, "API_KEYS")

    @field_validator("ALLOWED_TOKENS")
    @classmethod
    def validate_allowed_tokens(cls, value: List[str]) -> List[str]:
        return _normalize_non_empty_list(value, "ALLOWED_TOKENS")

    @field_validator("BASE_URL")
    @classmethod
    def validate_base_url(cls, value: str) -> str:
        cleaned = value.strip().rstrip("/")
        if not cleaned:
            raise ValueError("BASE_URL must not be empty")
        if not (cleaned.startswith("http://") or cleaned.startswith("https://")):
            raise ValueError("BASE_URL must start with http:// or https://")
        return cleaned

    @field_validator("BACKEND_MODE", mode="before")
    @classmethod
    def normalize_empty_backend_mode(cls, value):
        if isinstance(value, str) and not value.strip():
            return None
        return value

    @field_validator("SSE_HEARTBEAT_MODE", mode="before")
    @classmethod
    def normalize_sse_heartbeat_mode(cls, value):
        if isinstance(value, str):
            cleaned = value.strip().lower()
            return cleaned or "comment"
        return value

    @field_validator(
        "GLOBAL_THROTTLE_INTERVAL",
        "KEY_THROTTLE_INTERVAL",
        "RPM_COOLDOWN_SECONDS",
        "RPD_COOLDOWN_SECONDS",
        "SSE_HEARTBEAT_INTERVAL",
        "STREAM_PRE_RESPONSE_WAIT",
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


# 优先从环境变量获取,如果没有则从.env文件获取
settings = Settings(_env_file=os.getenv("ENV_FILE", ".env"))
