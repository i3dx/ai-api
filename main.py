import asyncio
from contextlib import asynccontextmanager
import logging
import secrets

import anyio
from fastapi import Depends, FastAPI, Header, HTTPException, Query, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, Response
import httpx
from starlette.exceptions import HTTPException as StarletteHTTPException
import uvicorn

from app import config
from app.anthropic import (
    anthropic_to_openai_request,
    build_anthropic_error_payload,
    estimate_anthropic_input_tokens,
    match_anthropic_model,
    openai_to_anthropic_response,
)
from app.gemini import normalize_and_cache_gemini_response
from app.upstream import (
    CLIENT_DISCONNECT_CHECK_INTERVAL,
    UpstreamRouter,
    UpstreamRuntime,
    _is_request_disconnected,
    build_openai_error_payload,
    mask_key,
)

# ===== 日志配置 =====
logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)

# ===== 全局鉴权与连接池配置 =====
ALLOWED_TOKENS: list[str] = list(config.settings.ALLOWED_TOKENS or [])
UPSTREAM_LIMITS = httpx.Limits(
    max_connections=100,
    max_keepalive_connections=20,
    keepalive_expiry=30.0,
)


def _build_default_timeout() -> httpx.Timeout:
    return httpx.Timeout(
        connect=15.0,
        read=float(getattr(config.settings, "UPSTREAM_READ_TIMEOUT", 600.0)),
        write=60.0,
        pool=30.0,
    )


def get_http_client() -> tuple[httpx.AsyncClient, bool]:
    client = getattr(app.state, "http_client", None)
    if client is not None and not client.is_closed:
        return client, False
    return httpx.AsyncClient(timeout=_build_default_timeout(), limits=UPSTREAM_LIMITS), True


def build_upstream_router(settings_obj: config.Settings) -> UpstreamRouter:
    runtimes = [
        UpstreamRuntime(cfg, get_http_client)
        for cfg in (settings_obj.UPSTREAMS or [])
    ]
    return UpstreamRouter(
        runtimes,
        multi_mode=settings_obj.is_multi_upstream,
        global_anthropic_model_map=(
            dict(settings_obj.ANTHROPIC_MODEL_MAP)
            if settings_obj.is_multi_upstream
            else {}
        ),
    )


router = build_upstream_router(config.settings)


@asynccontextmanager
async def lifespan(app: FastAPI):
    mode_label = "multi-upstream (<channel>/<model>)" if router.multi_mode else "single-upstream"
    logger.info(f"Starting up in {mode_label} mode with {len(router.ordered)} upstream(s):")
    for u in router.ordered:
        logger.info(
            f"  - upstream='{u.name}', base_url={u.base_url}, keys={len(u.api_keys)} "
            f"(order: {[mask_key(k) for k in u.api_keys]}), "
            f"allowed_tokens={len(_effective_upstream_tokens(u))}, "
            f"backend_mode={u.backend_mode or 'auto'}, "
            f"sse_heartbeat_interval={u.sse_heartbeat_interval:g}s, "
            f"stream_pre_response_wait={u.stream_pre_response_wait:g}s, "
            f"upstream_read_timeout={u.upstream_read_timeout:g}s"
        )
    app.state.http_client = httpx.AsyncClient(
        timeout=_build_default_timeout(),
        limits=UPSTREAM_LIMITS,
    )
    try:
        yield
    finally:
        await app.state.http_client.aclose()


# ===== FastAPI 应用初始化 =====
app = FastAPI(
    lifespan=lifespan,
    docs_url=None,
    redoc_url=None,
    openapi_url=None,
)

# ===== 跨域配置 =====
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def _is_anthropic_request(request: Request) -> bool:
    path = request.url.path
    return path == "/v1/messages" or path.startswith("/v1/messages/")


@app.exception_handler(StarletteHTTPException)
async def openai_http_exception_handler(request: Request, exc: StarletteHTTPException):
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


@app.exception_handler(RequestValidationError)
async def request_validation_exception_handler(request: Request, exc: RequestValidationError):
    detail = exc.errors()
    if _is_anthropic_request(request):
        return JSONResponse(
            status_code=422,
            content=build_anthropic_error_payload(422, detail),
        )
    return JSONResponse(
        status_code=422,
        content=build_openai_error_payload(422, detail),
    )


# ===== 授权验证 =====
def _token_matches(candidate: str, allowed_tokens: list[str]) -> bool:
    return any(secrets.compare_digest(candidate, allowed) for allowed in allowed_tokens)


def _effective_upstream_tokens(upstream: UpstreamRuntime) -> list[str]:
    if not router.multi_mode:
        return ALLOWED_TOKENS
    return upstream.allowed_tokens if upstream.allowed_tokens is not None else ALLOWED_TOKENS


def _all_allowed_tokens() -> list[str]:
    if not router.multi_mode:
        return list(ALLOWED_TOKENS)
    tokens: list[str] = []
    seen: set[str] = set()
    for u in router.ordered:
        for t in _effective_upstream_tokens(u):
            if t not in seen:
                seen.add(t)
                tokens.append(t)
    return tokens


def _authorized_upstreams(token: str) -> list[UpstreamRuntime]:
    return [
        u for u in router.ordered
        if _token_matches(token, _effective_upstream_tokens(u))
    ]


def _authorized_channel_names(token: str) -> list[str]:
    return [u.name for u in _authorized_upstreams(token)]


def _require_upstream_access(candidate: str, upstream: UpstreamRuntime) -> None:
    if not _token_matches(candidate, _effective_upstream_tokens(upstream)):
        logger.error(f"Token not allowed for upstream '{upstream.name}'")
        raise HTTPException(status_code=401, detail="Invalid token")


async def verify_authorization(authorization: str | None = Header(default=None)) -> str:
    if not authorization:
        logger.error("Missing Authorization header")
        raise HTTPException(status_code=401, detail="Missing Authorization header")
    scheme, sep, token = authorization.strip().partition(" ")
    candidate = token.strip()
    if not sep or scheme.lower() != "bearer" or not candidate:
        logger.error("Invalid Authorization header format")
        raise HTTPException(status_code=401, detail="Invalid Authorization header format")
    if not _token_matches(candidate, _all_allowed_tokens()):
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

    if not _token_matches(candidate, _all_allowed_tokens()):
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


def _prefix_models_data(upstream_name: str, payload: object) -> list[dict]:
    if not isinstance(payload, dict) or not isinstance(payload.get("data"), list):
        return []
    prefixed: list[dict] = []
    for item in payload["data"]:
        if not isinstance(item, dict):
            continue
        model_id = item.get("id")
        if not isinstance(model_id, str) or not model_id.strip():
            continue
        entry = dict(item)
        entry["id"] = f"{upstream_name}/{model_id.strip()}"
        prefixed.append(entry)
    return prefixed


# ===== 模型列表 =====
@app.get("/v1/models")
async def list_models(
    request: Request,
    upstream: str | None = Query(default=None),
    refresh: bool = Query(default=False),
    token: str = Depends(verify_authorization),
):
    if not router.multi_mode:
        return await _run_with_disconnect_cancel(
            request, router.ordered[0].get_models(force_refresh=refresh)
        )

    if upstream is not None and upstream.strip():
        target = router.get_by_name(upstream)
        if target is None:
            raise HTTPException(
                status_code=400,
                detail=(
                    f"Unknown upstream channel '{upstream.strip()}'. "
                    f"Available channels: {', '.join(_authorized_channel_names(token))}."
                ),
            )
        _require_upstream_access(token, target)
        result = await _run_with_disconnect_cancel(
            request, target.get_models(force_refresh=refresh)
        )
        if isinstance(result, Response):
            return result
        return {"object": "list", "data": _prefix_models_data(target.name, result)}

    authorized_upstreams = _authorized_upstreams(token)
    if not authorized_upstreams:
        raise HTTPException(status_code=401, detail="Invalid token")

    async def fetch_all_models():
        tasks = [
            asyncio.create_task(u.get_models(force_refresh=refresh))
            for u in authorized_upstreams
        ]
        try:
            results = await asyncio.gather(*tasks, return_exceptions=True)
        except asyncio.CancelledError:
            for t in tasks:
                if not t.done():
                    t.cancel()
            with anyio.CancelScope(shield=True):
                await asyncio.gather(*tasks, return_exceptions=True)
            raise
        combined: list[dict] = []
        last_error: Exception | None = None
        succeeded = 0
        for u, res in zip(authorized_upstreams, results):
            if isinstance(res, Exception):
                last_error = res
                logger.warning(f"[upstream={u.name}] Failed to fetch /models: {res}")
                continue
            succeeded += 1
            combined.extend(_prefix_models_data(u.name, res))
        if succeeded == 0 and last_error is not None:
            if isinstance(last_error, HTTPException):
                raise last_error
            raise HTTPException(status_code=502, detail=f"Failed to fetch models: {last_error}")
        return {"object": "list", "data": combined}

    return await _run_with_disconnect_cancel(request, fetch_all_models())


# ===== Chat Completions（透传模式） =====
@app.post("/v1/chat/completions")
async def chat_completion(request: Request, token: str = Depends(verify_authorization)):
    body = await parse_json_object_body(request)
    raw_stream = body.get("stream", False)
    if raw_stream is None:
        is_stream = False
    elif isinstance(raw_stream, bool):
        is_stream = raw_stream
    else:
        raise HTTPException(status_code=400, detail="'stream' must be a boolean.")

    upstream, stripped_model = router.resolve(
        body.get("model"),
        allowed_channels=_authorized_channel_names(token) if router.multi_mode else None,
    )
    _require_upstream_access(token, upstream)
    body["model"] = stripped_model

    is_gemini = upstream.detect_backend_mode(body) == "gemini"
    body = upstream.prepare_chat_body(body)

    if is_stream:
        return await upstream.stream_chat_completion_response(request, body, is_gemini)

    result = await _run_with_disconnect_cancel(
        request, upstream.call_with_retry("/chat/completions", body)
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
    token: str = Depends(verify_anthropic_authorization),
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

    raw_model_field = body.get("model")
    if raw_model_field is None:
        raw_requested_model = ""
    elif isinstance(raw_model_field, str):
        raw_requested_model = raw_model_field.strip()
    else:
        raise HTTPException(status_code=400, detail="'model' must be a string.")
    skip_upstream_model_map = False
    if not router.multi_mode:
        upstream, stripped_model = router.resolve(raw_requested_model)
        _require_upstream_access(token, upstream)
    elif "/" in raw_requested_model:
        upstream, stripped_model = router.resolve(
            raw_requested_model,
            allowed_channels=_authorized_channel_names(token),
        )
        _require_upstream_access(token, upstream)
    else:
        authorized = _authorized_upstreams(token)
        authorized_names = [u.name for u in authorized]
        resolved_upstream: UpstreamRuntime | None = None
        resolved_model: str = ""

        # Rule A: Single-channel tokens try that channel's own anthropic_model_map first
        if len(authorized) == 1 and authorized[0].anthropic_model_map:
            mapped = match_anthropic_model(raw_requested_model, authorized[0].anthropic_model_map)
            if mapped is not None:
                resolved_upstream = authorized[0]
                resolved_model = mapped
                skip_upstream_model_map = True

        # Rule B: Unmatched requests fall back to global cross-channel ANTHROPIC_MODEL_MAP (<channel>/<model>)
        if resolved_upstream is None and router.global_anthropic_model_map:
            mapped_global = match_anthropic_model(
                raw_requested_model, router.global_anthropic_model_map
            )
            if mapped_global is not None:
                resolved_upstream, resolved_model = router.resolve(
                    mapped_global,
                    allowed_channels=authorized_names,
                )
                _require_upstream_access(token, resolved_upstream)
                skip_upstream_model_map = True

        # Rule C: Fallback to standard router error
        if resolved_upstream is None:
            resolved_upstream, resolved_model = router.resolve(
                raw_requested_model,
                allowed_channels=authorized_names,
            )
            _require_upstream_access(token, resolved_upstream)

        upstream = resolved_upstream
        stripped_model = resolved_model

    routed_body = dict(body)
    routed_body["model"] = stripped_model
    openai_body, _ = anthropic_to_openai_request(
        routed_body,
        model_map=None if skip_upstream_model_map else upstream.anthropic_model_map,
    )
    response_model = raw_requested_model or stripped_model

    is_gemini = upstream.detect_backend_mode(openai_body) == "gemini"
    openai_body = upstream.prepare_chat_body(openai_body)

    if is_stream:
        return await upstream.stream_chat_completion_response(
            request,
            openai_body,
            is_gemini,
            anthropic_model=response_model,
        )

    result = await _run_with_disconnect_cancel(
        request, upstream.call_with_retry("/chat/completions", openai_body)
    )
    if isinstance(result, Response):
        return result
    if is_gemini and isinstance(result, dict):
        normalize_and_cache_gemini_response(result)
    if isinstance(result, dict):
        return openai_to_anthropic_response(result, response_model)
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
async def embedding(request: Request, token: str = Depends(verify_authorization)):
    body = await parse_json_object_body(request)
    upstream, stripped_model = router.resolve(
        body.get("model"),
        allowed_channels=_authorized_channel_names(token) if router.multi_mode else None,
    )
    _require_upstream_access(token, upstream)
    body["model"] = stripped_model
    return await _run_with_disconnect_cancel(
        request, upstream.call_with_retry("/embeddings", body)
    )


# ===== 健康检查 =====
@app.get("/health")
async def health_check(token: str = Depends(verify_authorization)):
    logger.debug("Health check endpoint called")
    visible_upstreams = _authorized_channel_names(token)
    return {"status": "healthy", "upstreams": visible_upstreams}


# ===== 启动入口 =====
if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
