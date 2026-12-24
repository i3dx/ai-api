# AI-API

[![License: PolyForm-Noncommercial-1.0.0](https://img.shields.io/badge/License-PolyForm--Noncommercial--1.0.0-blue.svg)](LICENSE)

一个基于 FastAPI 的 OpenAI / Anthropic 双协议兼容代理服务。

> **许可说明**：本项目采用国际标准 **PolyForm Noncommercial License 1.0.0**（`PolyForm-Noncommercial-1.0.0`）发布。源码与预构建镜像向个人学习、研究与非商业自托管使用免费开放；**未经作者书面授权，禁止任何商业用途与直接或间接盈利行为**。详情请见 [LICENSE](LICENSE) 与 [NOTICE](NOTICE)。

这个项目最早来源于一个轻量级代理实现，当前版本已经围绕实际使用场景做了较多调整，重点解决了多 Key 轮询时的限频、重试与兼容性问题，适合作为自托管的统一 API 入口。

## 项目定位

适用于以下场景：

- 需要把多个上游 API Key 封装成一个统一入口
- 需要通过自定义 Bearer Token 控制下游客户端访问
- 需要减少 429、临时性 5xx 等错误对调用方的影响
- 需要把不同兼容后端统一暴露为 OpenAI 风格接口

## 当前特性

- 多上游独立配置与 `<渠道>/<模型>` 前缀路由（每个上游拥有独立的 `base_url`、`api_keys`、限频/冷却/重试/超时与兼容模式，状态完全隔离且**严格禁止跨上游故障转移**；各上游可选配置独立的 `allowed_tokens`，省略则自动继承 `.env` 的 `ALLOWED_TOKENS`）
- 多 API Key 轮询（服务启动从环境变量首次读取 `API_KEYS` 后随机打乱一次顺序，避免容器多次重启总是优先消耗前部 Key；默认按 Key 统一轮询，可通过 `RATE_LIMIT_PER_MODEL=true` 切换为按 `(Key, Model)` 独立轮询）
- 全局限频控制，避免请求过于密集
- 单 Key 限频与冷却控制，默认按整个 Key（账号）合并统计以防止多模型并发打爆同一账号配额；也可通过 `RATE_LIMIT_PER_MODEL=true` 切换为按 `(Key, Model)` 独立统计（适配按模型分摊配额的供应商）
- 自动重试与换 Key
- 支持非流式和流式聊天补全（OpenAI `/v1/chat/completions` 与 Anthropic `/v1/messages`，可直接对接 Claude Code）
- 支持 Anthropic Token 估算接口 `/v1/messages/count_tokens` 与可选模型映射 `ANTHROPIC_MODEL_MAP`
- 支持 `embeddings` 透传
- 支持模型列表查询
- Bearer Token 鉴权
- 默认开启 CORS
- 可选 Gemini 兼容处理

## 工作方式

服务对外暴露 OpenAI 风格接口，对内将请求转发到你配置的上游 `BASE_URL`。

请求进入后大致会经历以下流程：

1. 校验客户端传入的 Bearer Token
2. 按轮询顺序选择一个上游 API Key（跳过处于冷却中的 Key）
3. 执行全局限频与单 Key 限频（默认按整个账号/Key 合并统计）
4. 将请求转发给上游兼容接口
5. 如果遇到可恢复错误，则自动重试或切换到下一个 Key

默认会对以下状态码进行重试：

- `429`：自动区分为以下几类限流（默认 `RATE_LIMIT_PER_MODEL=false` 时按整个 `Key` 合并统计；设为 `true` 时按 `(Key, Model)` 独立统计；当所有 Key 均处于冷却中时，直接快速返回 `429` 与 `Retry-After`，不再强行探测冷却中的 Key；`429` 不会重置 `5xx` 熔断状态）：
  - `RPM` / `TPM`（明确识别的短限流）：标记当前 Key 固定短冷却（取 `max(上游 Retry-After, RPM_COOLDOWN_SECONDS)`，默认 `60s`，不再指数退避），并在 `MAX_RPM_KEY_RETRIES` / `MAX_TPM_KEY_RETRIES`（默认均为 `1` 次，共享单次请求 429 切换预算）上限内立即尝试切换下一个可用 Key
  - `unknown`（无法细分原因的通用 `429`）：标记当前 Key 固定短冷却（取 `max(上游 Retry-After, RPM_COOLDOWN_SECONDS)`），但**立即停止换 Key**，透传返回 `429` 与 `X-Should-Retry: false`，减少无效重试
  - `RPD` / `TPD`（每日请求或 Token 数超限，如 Gemini `RequestsPerDay`）：标记当前 Key 长冷却（若配置 `RPD_RESET_TIMEZONE` 如 `"America/Los_Angeles"` 且 `RPD_COOLDOWN_SECONDS > 0`，按该时区到下一个 `00:00` 的剩余秒数计算；否则使用 `RPD_COOLDOWN_SECONDS` 兜底，默认 `14400s`；均与上游 `Retry-After` 取较大值），在切换上限内尝试切换下一个 Key；若所有 Key 均处于长冷却中，则直接快速返回 `429`、`Retry-After` 与 `X-Should-Retry: false`，避免下游 SDK 无效重试
  - `request_too_large`（单次请求体超过上限，如 `Requested > Limit`）或 `quota_exhausted`（账单/硬配额耗尽）：立即停止轮询，透传返回 `429` 与 `X-Should-Retry: false`
- 任何 HTTP `5xx` 服务端报错及上游网络/连接异常（`ReadTimeout` 除外）：
  - 触发异常的 Key 会被立即标记 `5xx` 固定冷却（时长 `SERVER_ERROR_COOLDOWN_SECONDS`，默认 `60s`，不再指数退避，同时尊重更大的上游 `Retry-After`），并在 `MAX_TRANSIENT_RETRIES`（默认 `1`，最小可设为 `0` 不重试）上限内**立即**切换到不同可用 Key（不再阻塞睡眠 2~15 秒），同时在响应头返回 `Retry-After` 与 `X-Proxy-Attempts` 供下游重试逻辑协同处理
  - 当同一作用域在时间窗口（`max(60s, SERVER_ERROR_COOLDOWN_SECONDS)`）内连续出现 `3` 次可用性故障（`502`/`503`/`504`/`520+` 或传输异常）时，自动打开作用域级 `5xx` 熔断冷却（固定时长 `SERVER_ERROR_COOLDOWN_SECONDS`，与更大的上游 `Retry-After` 取较大值，不再指数退避）；超过时间窗口后旧故障计数自动清零；在冷却窗口内下游（包括带有自动重试的客户端）的重试会直接快速返回 `503`、`Retry-After` 与 `X-Proxy-Cooldown: true`，不向上游发起无效请求；冷却到期后仅放行单个半开探针恢复试探，防止并发雪崩，探针成功（`200 OK`）后清除熔断状态，探针失败则按固定时长重新打开熔断
- `401`、`403`、`404`、`422` 等非临时性客户端/鉴权错误：直接透传返回并附带 `X-Should-Retry: false`，不再重试或换 Key

上游请求默认超时配置为：连接 `15s`、读取 `600s`（可通过 `UPSTREAM_READ_TIMEOUT` 调整）、写入 `60s`、连接池 `30s`；若发生读取超时，服务会直接返回 `504`（若流式响应已发出 `200 OK` 头，则在流内返回 OpenAI 格式 `504` 错误事件）。

对于流式请求，代理还内置长连接保活与下游断连回收机制：

- 当关闭心跳（默认 `SSE_HEARTBEAT_INTERVAL=0`）时，代理会等待上游实际返回 `200 OK` 或错误后再下发响应头，避免在 `429`/`503` 重试期间过早发出 `200 OK` 导致下游客户端失去 HTTP 重试能力；当开启心跳（`SSE_HEARTBEAT_INTERVAL > 0`）且超过 `STREAM_PRE_RESPONSE_WAIT`（默认 `2s`）上游仍在思考或重试等待时，代理会发送 `200 OK` 并每 `SSE_HEARTBEAT_INTERVAL` 秒按 `SSE_HEARTBEAT_MODE` 发送保活心跳（默认 `comment` 发送 `: keep-alive\n\n`，可选 `empty_delta` 发送空 `delta: {}` 的标准 OpenAI `data:` 分片），防止 Nginx / 客户端空闲断连
- 在 `200 OK` 发出后、首个业务 `data:` 分片发出前，仍会在网关内部透明换 Key / 重试瞬时故障；若所有重试均失败，则在流内下发标准 OpenAI 错误事件与 `data: [DONE]`
- 全程并发监听下游连接状态（包括等待首包期间与流式传输期间），一旦检测到客户端主动断开，立即取消上游请求 Task 并关闭连接，避免上游长考或配额浪费（非流式请求在等待期间也会联动取消）

## 多上游前缀路由

在 `.env` 中设置 `UPSTREAMS_FILE="upstreams.json"`（可复制 [`upstreams.example.json`](upstreams.example.json) 修改）或直接传入 `UPSTREAMS` JSON 数组，即可启用多上游模式；未配置时自动兼容原有的单上游 `BASE_URL` + `API_KEYS` 模式。

- **独立配置与状态隔离**：每个上游单独配置 `name`、`base_url`、`api_keys`，其余所有 `allowed_tokens`、限频、冷却、重试、超时、心跳、`backend_mode`、`gemini_include_thoughts`、`anthropic_model_map` 均可按上游单独覆盖（省略则继承 `.env` 全局默认值；若设置了 `allowed_tokens`，则该上游仅接受其自身的 Token 列表）；各上游的 Key 轮询游标、节流锁与冷却表完全独立。
- **`<渠道>/<模型>` 前缀路由**：多上游模式下，下游请求统一发往同一个代理地址，并在 `model` 字段中指定前缀（例如 `openai/gpt-4o`、`gemini/gemini-2.5-pro`）。代理剥离前缀后将真实模型名转发给对应上游；缺失前缀或渠道名不存在时直接返回 `400` 错误。
- **禁止跨上游故障转移**：请求一旦命中某个渠道，只在该渠道自身的 `api_keys` 内轮询与重试；若该渠道全部 Key 受限或上游报错，直接将错误返回给下游，**绝不会回退到其他上游**。
- **模型列表聚合与缓存**：`GET /v1/models` 会汇总所有上游的模型并自动加上 `<渠道>/` 前缀（也支持 `GET /v1/models?upstream=<渠道名>` 单独查询）；每个上游的模型列表默认在内存中缓存 1 天（`MODELS_CACHE_TTL_SECONDS=86400.0`，支持单上游 `models_cache_ttl_seconds` 覆盖），并发请求自动合并且不缓存错误响应，过期刷新失败时自动兜底返回旧缓存，必要时可通过 `?refresh=true` 强制刷新。
- **Claude Code 多上游用法**：客户端只需设置 `ANTHROPIC_BASE_URL` 与 `ANTHROPIC_AUTH_TOKEN`，无需在客户端重复配置 `ANTHROPIC_DEFAULT_*_MODEL`：
  - 在 `.env` 中通过全局 `ANTHROPIC_MODEL_MAP` 将档位映射到 `<渠道>/<模型>`（如 `'{"fable":"gemini/gemini-2.5-pro","opus":"gemini/gemini-2.5-pro","sonnet":"openai/gpt-4.1","haiku":"gemini/gemini-2.5-flash"}'`），Claude Code 发出的 `claude-fable-*`、`claude-opus-*`、`claude-sonnet-*`、`claude-haiku-*` 等无前缀请求会自动分发到对应渠道并保持原 `model` 名回传；多上游模式下全局 `ANTHROPIC_MODEL_MAP` 不会再被各上游继承，避免双重映射。
  - 若某个 Token 仅被授权访问单个上游渠道，无前缀请求会优先匹配该上游的 `anthropic_model_map`；未命中时仍会回退匹配全局 `ANTHROPIC_MODEL_MAP`（若全局目标指向其他无权渠道则返回 `401`）。
  - 显式带前缀的请求（如 `ANTHROPIC_MODEL="openai/sonnet"` 或 `"openai/gpt-4.1"`）依然直接路由到指定渠道，再应用该上游自身的 `anthropic_model_map`。

## 兼容后端

当 `BACKEND_MODE` **未设置**时，服务会按请求中的 `model` 自动判断后端模式：

- 模型名以 `gemini` 开头（不区分大小写）时自动进入 `gemini` 模式
- 其他情况默认使用 `generic`（标准 OpenAI 兼容接口）

如果显式将 `BACKEND_MODE` 配置为 `generic` 或 `gemini`，则会强制使用对应模式并覆盖自动识别。

Gemini 模式下会自动处理 OpenAI 客户端与 Google `/v1beta/openai` 兼容接口之间的差异（保留完整工具调用结构，不再降级为纯文本）：

- 在流式与非流式响应中自动提取并缓存每个 `tool_call.id` 对应的 `extra_content.google.thought_signature`（进程内 LRU 内存缓存，上限 `4096` 条，服务重启后清空）
- 当下游客户端在后续轮次丢弃 `extra_content` 时，自动按 `tool_call.id` 从缓存回填真实签名；若缓存未命中（如服务重启前的旧会话），则为该轮首个 `tool_call` 自动补充 `skip_thought_signature_validator` 兜底
- 自动规范化工具调用响应：为流式响应中缺失 `delta.tool_calls[].index` 的分片补全 `index`（及按需补全 `type: "function"`），并将携带 `tool_calls` 但返回 `finish_reason: "stop"` 的响应修正为 `"tool_calls"`，改善 Open WebUI 等严格客户端的兼容性
- 当开启 `GEMINI_INCLUDE_THOUGHTS` 时，自动将请求中的 `reasoning_effort`（非 `"none"`）转换为 `extra_body.google.thinking_config`（Gemini 2.5 映射为 `thinking_budget`，其他 Gemini 模型映射为 `thinking_level`，并附带 `include_thoughts: true`），同时移除原 `reasoning_effort` 字段以避免兼容层冲突
- 流式请求自动补充 `stream_options.include_usage: true`；在流式与非流式响应中，若上游未返回 `completion_tokens_details.reasoning_tokens`，会自动根据 `total_tokens - prompt_tokens - completion_tokens` 推断并回填给下游客户端

## 环境要求

- Python 3.10+
- 可选：Docker

## 安装与启动

> 如果你只需要直接部署运行，无需克隆仓库或安装 Python 依赖，可直接参考下方的 [Docker 部署](#docker-部署) 拉取预构建镜像。

### 1. 安装依赖

```bash
pip install -r requirements.txt
```

### 2. 配置环境变量

项目默认读取根目录下的 `.env` 文件。
你可以直接复制 [`.env.example`](.env.example) 为 `.env` 后再修改。

示例：

```env
API_KEYS=["sk-key-1","sk-key-2"]
ALLOWED_TOKENS=["client-token-1","client-token-2"]
BASE_URL="https://api.openai.com/v1"
BACKEND_MODE="generic"
GEMINI_INCLUDE_THOUGHTS=false
ANTHROPIC_MODEL_MAP='{}'
GLOBAL_THROTTLE_INTERVAL=1.0
KEY_THROTTLE_INTERVAL=6.0
RPM_COOLDOWN_SECONDS=60.0
RPD_COOLDOWN_SECONDS=14400.0
# RPD_RESET_TIMEZONE="America/Los_Angeles"
SERVER_ERROR_COOLDOWN_SECONDS=60.0
MAX_RPM_KEY_RETRIES=1
MAX_TPM_KEY_RETRIES=1
MAX_TRANSIENT_RETRIES=1
RATE_LIMIT_PER_MODEL=false
UPSTREAM_READ_TIMEOUT=600.0
SSE_HEARTBEAT_INTERVAL=0.0
SSE_HEARTBEAT_MODE="comment"
STREAM_PRE_RESPONSE_WAIT=2.0
MODELS_CACHE_TTL_SECONDS=86400.0
```

配置项说明：

- `API_KEYS`：上游 API Key 列表（JSON 数组格式，自动去重且不能为空；启动读取后会随机排序一次用于轮询），必填
- `ALLOWED_TOKENS`：允许客户端访问本服务的 Bearer Token 列表（JSON 数组格式，不能为空），必填
- `BASE_URL`：上游兼容接口地址，必填，服务会自动去除末尾 `/`（如 OpenAI 为 `https://api.openai.com/v1`，Gemini OpenAI 兼容端点为 `https://generativelanguage.googleapis.com/v1beta/openai`）
- `BACKEND_MODE`：后端模式，可选，支持 `generic` 或 `gemini`，默认不设置（未设置或留空时按 `model` 是否以 `gemini` 开头自动识别）
- `GEMINI_INCLUDE_THOUGHTS`：是否在 Gemini 模式下将 `reasoning_effort` 自动转换为带 `include_thoughts=true` 的 `thinking_config`，布尔值，默认 `False`
- `ANTHROPIC_MODEL_MAP`：可选，Anthropic 接口请求模型名到上游模型名的 JSON 映射（默认 `{}`）。按以下 **4 级优先级**匹配：
  1. **精确匹配**（先区分大小写，再忽略大小写）
  2. **Glob 通配符匹配**（支持 `*`、`?`，按非通配符字面长度从长到短优先，如 `"claude-sonnet-4-*"` 优先于 `"claude-*"`）
  3. **Claude 家族短名匹配**（内置 `opus`、`sonnet`、`haiku`、`fable` 词边界匹配，无需记忆具体日期或后缀如 `[1m]`，直接写 `'{"opus":"...","sonnet":"...","haiku":"...","fable":"..."}'` 即可）
  4. **全局兜底 `"*"`**（最低优先级）
  在多上游模式下，全局 `ANTHROPIC_MODEL_MAP` 的目标值**必须**使用 `<渠道>/<模型>` 格式指向已配置的渠道（支持不同档位路由到不同上游），且不会下发给各上游的 `anthropic_model_map`；单上游的 `anthropic_model_map` 仅填写上游真实模型名。在 Linux Shell、`docker run -e` 或可能被 `source` 的 `.env` 中配置时，**最外层务必用单引号包裹**，避免 Shell 吃掉双引号并展开 `*` 通配符，例如：`ANTHROPIC_MODEL_MAP='{"fable":"gpt-4.1","opus":"gpt-4.1","sonnet":"gpt-4.1","haiku":"gpt-4.1-mini"}'`
- `GLOBAL_THROTTLE_INTERVAL`：任意两次请求发送之间的最小全局间隔，单位秒，默认 `1.0`
- `KEY_THROTTLE_INTERVAL`：单 Key 两次使用之间的最小间隔（默认 `RATE_LIMIT_PER_MODEL=false` 时按整个 `Key` 合并计算；设为 `true` 时按 `(Key, Model)` 独立计算），单位秒，默认 `6.0`
- `RPM_COOLDOWN_SECONDS`：触发 RPM/TPM/通用 `429` 后记录的 Key 固定冷却时长（与上游 `Retry-After` 取较大值，不再指数退避），默认 `60.0`
- `RPD_COOLDOWN_SECONDS`：触发 RPD/TPD（每日请求或 Token 限制）类型 `429` 后记录的 Key 兜底长冷却时长（未配置 `RPD_RESET_TIMEZONE` 时生效，设为 `0` 可禁用 RPD 冷却；与上游 `Retry-After` 取较大值），默认 `14400.0`
- `RPD_RESET_TIMEZONE`：可选，RPD/TPD 配额重置时区（如 `"America/Los_Angeles"` 对应 Google AI Studio 太平洋时间午夜重置，或 `"UTC"`）；配置后在无更大 `Retry-After` 时自动按该时区下一个 `00:00` 的剩余秒数冷却，默认留空
- `SERVER_ERROR_COOLDOWN_SECONDS`：触发 `5xx`（如 `503`）或瞬时网络故障后的固定冷却时长（同时用于单 Key 冷却与连续 `3` 次可用性故障触发的作用域熔断冷却，不再指数退避，且与上游 `Retry-After` 取较大值），默认 `60.0`
- `MAX_RPM_KEY_RETRIES`：触发 RPM/RPD 类型 `429` 时单次请求最多额外切换的 Key 次数（设为 `0` 表示遇到即立即终止），默认 `1`
- `MAX_TPM_KEY_RETRIES`：触发 TPM/TPD 类型 `429` 时单次请求最多额外切换的 Key 次数（设为 `0` 表示遇到即立即终止），默认 `1`
- `MAX_TRANSIENT_RETRIES`：触发任意 `5xx` 服务端报错或上游瞬时网络故障时，单次请求最多切换不同 Key 重试的次数（最小为 `0` 表示不重试），默认 `1`
- `RATE_LIMIT_PER_MODEL`：是否按 `(Key, Model)` 独立统计限流、冷却、单 Key 节流与轮询游标，布尔值，默认 `False`（按整个账号/Key 合并统计，更安全）；若确认上游供应商按模型独立计算配额且不共享限流，可设为 `true`
- `UPSTREAM_READ_TIMEOUT`：上游请求读取超时时长（涵盖首包等待与流式相邻分片间隔），单位秒，必须大于 `0`，默认 `600.0`
- `SSE_HEARTBEAT_INTERVAL`：流式响应等待上游或分片静默时向下游发送心跳的间隔，单位秒，默认 `0.0`（默认不启用心跳；设为大于 `0` 如 `15.0` 可开启周期性心跳）
- `SSE_HEARTBEAT_MODE`：流式心跳帧格式，可选 `comment`（默认，发送标准 SSE 注释 `: keep-alive\n\n`）或 `empty_delta`（发送 `delta: {}` 的标准 OpenAI `chat.completion.chunk` `data:` 帧，适合会忽略注释行且按首个/相邻 `data:` 帧计时超时的客户端或网关）
- `STREAM_PRE_RESPONSE_WAIT`：流式请求在提前发送 `200 OK` 响应头前等待上游首包/快失败的宽限时间，单位秒，默认 `2.0`（设为 `0` 表示立即返回 `200 OK` 并进入心跳保活）
- `MODELS_CACHE_TTL_SECONDS`：`/v1/models` 每个上游的模型列表内存缓存有效期，单位秒，默认 `86400.0`（24 小时，设为 `0` 禁用缓存）；支持在多上游配置中按上游单独覆盖 `models_cache_ttl_seconds`，并通过 `GET /v1/models?refresh=true` 按需强制刷新
- `ENV_FILE`：可选，用于指定另一个环境文件路径，默认 `.env`

### 3. 本地运行

```bash
python main.py
```

或：

```bash
uvicorn main:app --host 0.0.0.0 --port 8000
```

服务默认监听 `8000` 端口。

### 4. 快速验证

服务启动后，可以先调用健康检查（需携带有效 Bearer Token）：

```bash
curl http://127.0.0.1:8000/health \
  -H "Authorization: Bearer client-token-1"
```

再测试一次聊天补全：

```bash
curl http://127.0.0.1:8000/v1/chat/completions \
  -H "Authorization: Bearer client-token-1" \
  -H "Content-Type: application/json" \
  -d '{
    "model": "gpt-4o-mini",
    "messages": [
      {
        "role": "user",
        "content": "你好"
      }
    ],
    "stream": false
  }'
```

## Docker 部署

项目已通过 GitHub Actions 自动构建并发布公开多架构镜像（支持 `linux/amd64`、`linux/arm64`）至 GitHub Container Registry：

- `ghcr.io/i3dx/ai-api:latest`（每次推送至 `main` / `master` 分支自动更新）
- `ghcr.io/i3dx/ai-api:<version>`（在 GitHub Actions 手动触发并填写版本号时额外生成，例如 `v1.0.0`）

### 使用预构建镜像（推荐）

#### 1. 拉取镜像

```bash
docker pull ghcr.io/i3dx/ai-api:latest
```

#### 2. 启动容器

参照上方的[配置环境变量](#2-配置环境变量)准备好 `.env` 文件后运行：

```bash
docker run -d \
  --name ai-api \
  --restart unless-stopped \
  -p 8000:8000 \
  --env-file .env \
  ghcr.io/i3dx/ai-api:latest
```

如果你不想使用 `.env` 文件，也可以直接通过 `-e` 传入环境变量，例如：

```bash
docker run -d \
  --name ai-api \
  --restart unless-stopped \
  -p 8000:8000 \
  -e API_KEYS='["sk-key-1","sk-key-2"]' \
  -e ALLOWED_TOKENS='["client-token-1"]' \
  -e BASE_URL="https://api.openai.com/v1" \
  ghcr.io/i3dx/ai-api:latest
```

### 本地自行构建（可选）

如果你修改了源码并需要本地重新打包：

```bash
docker build -t ai-api .

docker run -d \
  --name ai-api \
  --restart unless-stopped \
  -p 8000:8000 \
  --env-file .env \
  ai-api
```

当前依赖在 `requirements.txt` 中使用了版本区间约束，目的是降低上游大版本升级带来的兼容性风险。

## API 接口

### 健康检查

需要 Bearer Token 鉴权：

```http
GET /health
Authorization: Bearer client-token-1
```

### 获取模型列表

```http
GET /v1/models
Authorization: Bearer client-token-1
```

### 聊天补全

```http
POST /v1/chat/completions
Authorization: Bearer client-token-1
Content-Type: application/json

{
  "model": "gpt-4o-mini",
  "messages": [
    {
      "role": "user",
      "content": "你好"
    }
  ],
  "stream": false
}
```

流式请求同样可用，只需把 `stream` 设为 `true`。

### Anthropic Messages 接口（兼容 Claude Code）

支持 `x-api-key` 或 `Authorization: Bearer` 两种鉴权方式（均校验 `ALLOWED_TOKENS`），自动完成 Anthropic Messages API 与上游 OpenAI Chat Completions 协议互转（包含系统提示词、多模态图片、`tools` / `tool_use` / `tool_result`、`thinking` 思考块、流式 SSE 事件与错误格式规范化），并完整复用多 Key 轮询、限流冷却、重试与 Gemini 兼容逻辑。

```http
POST /v1/messages
x-api-key: client-token-1
anthropic-version: 2023-06-01
Content-Type: application/json

{
  "model": "gpt-4o-mini",
  "max_tokens": 1024,
  "messages": [
    {
      "role": "user",
      "content": "你好"
    }
  ],
  "stream": true
}
```

Token 估算接口（本地估算，不消耗上游额度）：

```http
POST /v1/messages/count_tokens
x-api-key: client-token-1
Content-Type: application/json
```

#### 配合 Claude Code 使用

```bash
export ANTHROPIC_BASE_URL="http://127.0.0.1:8000"
export ANTHROPIC_AUTH_TOKEN="client-token-1"
# 服务端配置 ANTHROPIC_MODEL_MAP 后，客户端无需设置 ANTHROPIC_MODEL 或 ANTHROPIC_DEFAULT_*_MODEL
# 单上游示例：ANTHROPIC_MODEL_MAP='{"fable":"gpt-4.1","opus":"gpt-4.1","sonnet":"gpt-4.1","haiku":"gpt-4.1-mini"}'
# 多上游示例：ANTHROPIC_MODEL_MAP='{"fable":"gemini/gemini-2.5-pro","opus":"gemini/gemini-2.5-pro","sonnet":"openai/gpt-4.1","haiku":"gemini/gemini-2.5-flash"}'
claude
```

### 向量接口

```http
POST /v1/embeddings
Authorization: Bearer client-token-1
Content-Type: application/json

{
  "model": "text-embedding-3-small",
  "input": "hello"
}
```

## 返回行为说明

- 对外接口保持 OpenAI 兼容风格
- 非流式请求直接返回上游 JSON 结果（Gemini 模式下会附带缓存签名并规范化 `finish_reason`）
- 流式请求以 `text/event-stream` 方式转发；若上游流结束时未发送 `data: [DONE]`，代理会自动补发
- 错误响应统一规范化为 OpenAI 标准格式：`{"error": {"message": ..., "type": ..., "param": null, "code": ...}}`
- 当所有 Key 都因 RPM 限流耗尽时，服务会返回 `429` 及所有 Key 均受限的提示信息

## 项目结构

- `main.py`：主应用入口、FastAPI 生命周期与连接池、路由、鉴权与异常响应规范化
- `app/upstream.py`：单上游独立运行态 `UpstreamRuntime` 与严格 `<渠道>/<模型>` 前缀路由器 `UpstreamRouter`
- `upstreams.example.json`：多上游配置示例文件
- `app/anthropic.py`：Anthropic Messages API 协议转换（请求/响应转换、SSE 状态机、错误规范化与 Token 估算）
- `app/gemini.py`：Gemini 后端兼容逻辑（思考配置转换、`thought_signature` 缓存恢复、SSE 与用量补全）
- `app/config.py`：环境变量与配置校验加载
- `app/__init__.py`：`app` 包初始化文件
- `.env.example`：环境变量配置示例
- `Dockerfile`：容器构建配置
- `.dockerignore`：Docker 构建忽略规则，排除本地测试、缓存、环境配置等无关文件
- `.github/workflows/docker-publish.yml`：GitHub Actions 多架构 Docker 镜像自动构建与推送工作流
- `requirements.txt`：Python 依赖
- `LICENSE`：国际标准非商业软件许可协议（`PolyForm-Noncommercial-1.0.0` 原文）
- `NOTICE`：强制版权声明（`Required Notice`）、商业授权联系入口与上游 MIT 许可保留说明

## 使用建议

- `ALLOWED_TOKENS` 不要直接复用上游真实 API Key
- 生产环境建议通过反向代理或网关进一步限制来源
- 如果上游限速严格，优先根据实际配额调大两个 throttle 参数
- 默认 CORS 为全开放，如有公网暴露需求，建议按实际来源收紧

## 致谢

项目起点来自 `yinpeng` 于 2024 年发布的早期轻量级代理实现（MIT License），后经过约一年的持续重构、Bug 修复与核心功能扩展（多上游路由、双协议转换、多 Key 限流与重试机制、Gemini 工具调用与思考链兼容等），逐步演进为当前版本。同时感谢开发与迭代过程中提供思路与辅助的众多 AI 工具及社区开发者。

## 许可证与版权声明

Copyright © 2025-2026 [i3dx](https://github.com/i3dx/ai-api)

本项目基于国际标准的 **PolyForm Noncommercial License 1.0.0**（SPDX 标识：`PolyForm-Noncommercial-1.0.0`）发布，完整协议条款请参阅 [LICENSE](LICENSE)，强制声明及上游组件 MIT 许可保留说明请参阅 [NOTICE](NOTICE)。

- **免费开放（非商业用途）**：允许任何个人、学术/教育/公益研究机构免费下载、学习、研究、修改、Fork 及进行**个人非商业自托管使用**。
- **禁止未经授权商用**：未经作者书面商业授权，禁止将本项目（含源码、衍生版与预构建 Docker 镜像）用于任何商业用途或盈利活动（包括但不限于收费 API 中转、SaaS 托管、按量计费、账号/额度转售、集成到商业/付费产品中分发，或企业生产商业运营）。
- **分发与署名要求**：任何再分发或衍生版本都必须完整保留 [LICENSE](LICENSE) 与 [NOTICE](NOTICE) 中的 `Required Notice` 版权声明。
- **商业授权联系**：如需商业使用或企业级授权，请通过 [GitHub Issues](https://github.com/i3dx/ai-api/issues) 联系作者。
