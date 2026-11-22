from fastapi import FastAPI, HTTPException, Header, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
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

if not BASE_URL:
    raise RuntimeError("BASE_URL is required")

# ===== 错误分组 =====
RETRY_WITH_NEXT_KEY = {429}   # 仅对明确可识别的限频场景继续轮询 Key
RETRY_TRANSIENT = set()  # 其它错误直接返回上游结果，不再重试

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


def detect_backend_mode(body: dict) -> str:
    """Resolve backend mode from explicit config first, then request model."""
    if BACKEND_MODE in {"generic", "gemini"}:
        return BACKEND_MODE

    model = str(body.get("model") or "").strip().lower()
    if model.startswith("gemini"):
        return "gemini"

    return "generic"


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


def cache_thought_signatures_from_response(response_data: dict) -> None:
    for choice in response_data.get("choices") or []:
        if not isinstance(choice, dict):
            continue
        message = choice.get("message")
        if not isinstance(message, dict):
            continue
        for tool_call in message.get("tool_calls") or []:
            if isinstance(tool_call, dict):
                cache_thought_signature(tool_call.get("id"), tool_call.get("extra_content"))


def process_stream_line_for_signatures(
    line: str, pending_tool_calls: dict[tuple[int, int], dict]
) -> None:
    if not line.startswith("data:"):
        return
    payload = line[5:].strip()
    if not payload or payload == "[DONE]":
        return

    try:
        chunk = json.loads(payload)
    except json.JSONDecodeError:
        return

    if not isinstance(chunk, dict):
        return

    for choice in chunk.get("choices") or []:
        if not isinstance(choice, dict):
            continue
        choice_idx = choice.get("index", 0)
        delta = choice.get("delta")
        if not isinstance(delta, dict):
            continue
        for tc in delta.get("tool_calls") or []:
            if not isinstance(tc, dict):
                continue
            tc_idx = tc.get("index", 0)
            entry = pending_tool_calls.setdefault((choice_idx, tc_idx), {})
            if isinstance(tc.get("id"), str) and tc["id"]:
                entry["id"] = tc["id"]
            if isinstance(tc.get("extra_content"), dict) and tc["extra_content"]:
                existing = entry.get("extra_content")
                if isinstance(existing, dict):
                    entry["extra_content"] = _merge_dicts(existing, tc["extra_content"])
                else:
                    entry["extra_content"] = deepcopy(tc["extra_content"])
            if entry.get("id") and entry.get("extra_content"):
                cache_thought_signature(entry["id"], entry["extra_content"])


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

# ===== 非流式请求的重试处理 =====
async def call_with_retry(path: str, body: dict = None, method: str = "POST"):
    """非流式请求：透传 body 到上游 API，自动轮询 Key 并重试"""
    tried_keys = set()
    last_exception = None

    while len(tried_keys) < len(API_KEYS):
        async with key_lock:
            api_key = next(key_cycle)

        if api_key in tried_keys:
            continue
        tried_keys.add(api_key)
        logger.info(f"Using API key (attempt {len(tried_keys)}/{len(API_KEYS)}): **********{api_key[-6:]}")

        try:
            # 节流控制（基于发送时间）
            await enforce_throttle(api_key)

            url = f"{BASE_URL}{path}"
            async with httpx.AsyncClient(timeout=120.0) as client:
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

            # 判断是否可重试
            if should_retry(response.status_code):
                # --- 差异化处理 429 ---
                if response.status_code == 429:
                    kind = classify_429(response.text)
                    retry_after = response.headers.get("retry-after", str(RPM_COOLDOWN_SECONDS))
                    if kind == "tpm":
                        logger.warning(
                            f"TPM quota exceeded with key **********{api_key[-6:]}. "
                            f"Retry-After: {retry_after}s. Stopping key rotation."
                        )
                        raise HTTPException(
                            status_code=429,
                            detail=f"Token quota exceeded. Please retry after {retry_after}s.",
                            headers={"Retry-After": retry_after},
                        )
                    elif kind == "rpm":
                        # 明确识别为 RPM 限频时，才标记冷却并继续换 key
                        mark_rpm_cooldown(api_key)
                        logger.warning(
                            f"RPM rate limited (type={kind}) with key **********{api_key[-6:]} "
                            f"({len(tried_keys)}/{len(API_KEYS)} keys tried)."
                        )
                    else:
                        logger.warning(
                            f"Unclassified 429 with key **********{api_key[-6:]}; "
                            "returning upstream response without retrying."
                        )
                        raise HTTPException(
                            status_code=429,
                            detail=response.text,
                            headers={"Retry-After": retry_after} if "retry-after" in response.headers else None,
                        )
                else:
                    error_type = "key-issue" if response.status_code in RETRY_WITH_NEXT_KEY else "transient"
                    logger.warning(
                        f"HTTP {response.status_code} ({error_type}) with key **********{api_key[-6:]} "
                        f"({len(tried_keys)}/{len(API_KEYS)} keys tried): {response.text[:200]}"
                    )
                last_exception = httpx.HTTPStatusError(
                    f"HTTP {response.status_code}",
                    request=response.request,
                    response=response,
                )
                continue  # enforce_throttle 会自动控制间隔

            # 不可重试的错误，直接返回
            logger.error(
                f"Non-recoverable HTTP {response.status_code} with key **********{api_key[-6:]}: "
                f"{response.text[:200]}"
            )
            raise HTTPException(status_code=response.status_code, detail=response.text)

        except httpx.HTTPStatusError:
            continue

        except HTTPException:
            raise

        except Exception as e:
            logger.error(f"Unexpected error with key **********{api_key[-6:]}: {str(e)}")
            last_exception = e
            continue

    # 所有 key 都失败了
    logger.error(f"All {len(API_KEYS)} API keys exhausted. Tried: {len(tried_keys)}")

    if isinstance(last_exception, httpx.HTTPStatusError):
        status = last_exception.response.status_code
        if status == 429:
            raise HTTPException(status_code=429, detail=f"All {len(API_KEYS)} API keys are rate limited. Please try again later.")
        elif status in {503, 502, 500, 504}:
            raise HTTPException(status_code=status, detail="Service temporarily unavailable. Try again later.")
        elif status in {401, 403}:
            raise HTTPException(status_code=status, detail=f"All {len(API_KEYS)} API keys failed authentication/authorization.")

    raise HTTPException(status_code=500, detail="All provider attempts failed.")

# ===== 流式请求的重试处理 =====
async def call_streaming_with_retry(path: str, body: dict):
    """流式请求：透传 body 到上游 API，返回 httpx 流式响应和使用的 API key"""
    tried_keys = set()

    last_exception = None

    while len(tried_keys) < len(API_KEYS):
        async with key_lock:
            api_key = next(key_cycle)

        if api_key in tried_keys:
            continue
        tried_keys.add(api_key)
        logger.info(f"Using API key (stream, attempt {len(tried_keys)}/{len(API_KEYS)}): **********{api_key[-6:]}")

        try:
            # 节流控制（基于发送时间）
            await enforce_throttle(api_key)

            url = f"{BASE_URL}{path}"
            client = httpx.AsyncClient(timeout=120.0)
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

            # 非 200，读取响应体后关闭
            error_body = await response.aread()
            await response.aclose()
            await client.aclose()

            if should_retry(response.status_code):
                # --- 差异化处理 429 ---
                if response.status_code == 429:
                    kind = classify_429(error_body.decode())
                    retry_after = response.headers.get("retry-after", str(RPM_COOLDOWN_SECONDS))
                    if kind == "tpm":
                        logger.warning(
                            f"[Stream] TPM quota exceeded with key **********{api_key[-6:]}. "
                            f"Retry-After: {retry_after}s. Stopping key rotation."
                        )
                        raise HTTPException(
                            status_code=429,
                            detail=f"Token quota exceeded. Please retry after {retry_after}s.",
                            headers={"Retry-After": retry_after},
                        )
                    elif kind == "rpm":
                        # 明确识别为 RPM 限频时，才标记冷却并继续换 key
                        mark_rpm_cooldown(api_key)
                        logger.warning(
                            f"[Stream] RPM rate limited (type={kind}) with key **********{api_key[-6:]} "
                            f"({len(tried_keys)}/{len(API_KEYS)} keys tried)."
                        )
                    else:
                        logger.warning(
                            f"[Stream] Unclassified 429 with key **********{api_key[-6:]}; "
                            "returning upstream response without retrying."
                        )
                        raise HTTPException(
                            status_code=429,
                            detail=error_body.decode(),
                            headers={"Retry-After": retry_after} if "retry-after" in response.headers else None,
                        )
                else:
                    error_type = "key-issue" if response.status_code in RETRY_WITH_NEXT_KEY else "transient"
                    logger.warning(
                        f"HTTP {response.status_code} ({error_type}) in streaming with key **********{api_key[-6:]} "
                        f"({len(tried_keys)}/{len(API_KEYS)} keys tried): {error_body.decode()[:200]}"
                    )
                last_exception = httpx.HTTPStatusError(
                    f"HTTP {response.status_code}",
                    request=response.request,
                    response=response,
                )
                continue  # enforce_throttle 会自动控制间隔
            else:
                logger.error(
                    f"Non-recoverable HTTP {response.status_code} in streaming with key **********{api_key[-6:]}"
                )
                raise HTTPException(status_code=response.status_code, detail=error_body.decode())

        except HTTPException:
            raise

        except Exception as e:
            logger.error(f"Unexpected streaming error with key **********{api_key[-6:]}: {str(e)}")
            continue

    # 所有 key 都失败，按实际错误码分类返回
    logger.error(f"All {len(API_KEYS)} API keys exhausted for streaming. Tried: {len(tried_keys)}")

    if isinstance(last_exception, httpx.HTTPStatusError):
        status = last_exception.response.status_code
        if status == 429:
            raise HTTPException(status_code=429, detail=f"All {len(API_KEYS)} API keys are rate limited. Please try again later.")
        elif status in {503, 502, 500, 504}:
            raise HTTPException(status_code=status, detail="Service temporarily unavailable. Try again later.")
        elif status in {401, 403}:
            raise HTTPException(status_code=status, detail=f"All {len(API_KEYS)} API keys failed authentication/authorization.")

    raise HTTPException(status_code=500, detail="All provider attempts failed.")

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
            try:
                async for line in response.aiter_lines():
                    if line:
                        if is_gemini:
                            process_stream_line_for_signatures(line, pending_tool_calls)
                        yield f"{line}\n\n"
            except Exception as e:
                logger.error(f"Error during streaming: {str(e)}")
                yield f"data: {json.dumps({'error': f'Streaming interrupted: {str(e)}'})}\n\n"
            finally:
                yield "data: [DONE]\n\n"
                logger.info(f"Streaming completely finished with key **********{used_api_key[-6:]}")
                await response.aclose()
                await client.aclose()

        return StreamingResponse(content=generate(), media_type="text/event-stream")

    else:
        result = await call_with_retry("/chat/completions", body)
        if is_gemini and isinstance(result, dict):
            cache_thought_signatures_from_response(result)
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
