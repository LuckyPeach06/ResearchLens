# API 服务说明

本文说明 W10 服务化阶段已落地的 HTTP 接口：FastAPI 启动骨架、配置加载、健康
检查、`POST /chat` SSE 流式问答、请求守卫（参数校验、限流、超时与首次进度前
重试）以及会话管理（`/sessions` 创建 / 列表 / 详情 / 删除、生命周期与
checkpointer 清理）。简单 UI 属于后续服务化任务；逐字 Token 流式属于后续扩展任务。

相关代码与文档：

- 服务入口：[`app/main.py`](../app/main.py)
- SSE 流式接口：[`app/api/chat.py`](../app/api/chat.py)
- 请求守卫：[`app/api/guard.py`](../app/api/guard.py)
- 会话管理：[`app/api/sessions.py`](../app/api/sessions.py)
- 配置定义：[`app/config.py`](../app/config.py)
- 环境变量示例：[`.env.example`](../.env.example)
- 测试：[`tests/test_main.py`](../tests/test_main.py)、[`tests/test_chat.py`](../tests/test_chat.py)、[`tests/test_api_guard.py`](../tests/test_api_guard.py)、[`tests/test_sessions.py`](../tests/test_sessions.py)

## 1. 启动方式

依赖与配置准备完成后（见根目录 `README.md` 的「快速开始」），有两种启动方式：

```bash
# 方式一：uvicorn 直接加载模块级 app（推荐）
uvicorn app.main:app --host 127.0.0.1 --port 8000

# 开发时可加 --reload
uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload

# 方式二：python 模块入口，监听 APP_HOST / APP_PORT 配置
python -m app.main
```

- `uvicorn app.main:app` 直接使用模块级 `app = create_app()`；
- `python -m app.main` 调用 `main()`，从 `settings.app_host` / `settings.app_port`
  读取监听地址与端口（默认 `127.0.0.1:8000`）；
- 应用创建过程**不访问** LLM、Qdrant、Embedding 或 DuckDB，因此无密钥 / 离线
  环境也能启动并响应 `/health`；调用 `/chat` 时才会执行真实工作流。

## 2. 配置加载

配置统一由 `app/config.py` 的 `Settings`（pydantic-settings）从 `.env` 与环境
变量读取，字段名大小写不敏感。与服务相关的字段：

| 字段 | 环境变量 | 默认值 | 说明 |
|---|---|---|---|
| `app_name` | `APP_NAME` | `ResearchLens` | 应用名；用于 FastAPI 标题、`/health`、`/` |
| `app_version` | `APP_VERSION` | `0.1.0` | 应用版本；用于 FastAPI 版本与 `/health` |
| `app_host` | `APP_HOST` | `127.0.0.1` | `python -m app.main` 监听地址 |
| `app_port` | `APP_PORT` | `8000` | `python -m app.main` 监听端口，范围 1-65535 |
| `chat_timeout_seconds` | `CHAT_TIMEOUT_SECONDS` | `120` | 单次 `/chat` SSE 请求最长持续时间（秒，> 0） |
| `chat_heartbeat_seconds` | `CHAT_HEARTBEAT_SECONDS` | `10` | `/chat` 无事件时的心跳注释间隔（秒，> 0） |
| `api_rate_limit_enabled` | `API_RATE_LIMIT_ENABLED` | `true` | 是否开启按客户端 IP 的请求限流 |
| `api_rate_limit_requests` | `API_RATE_LIMIT_REQUESTS` | `30` | 单个限流窗口内允许的请求数（>= 1） |
| `api_rate_limit_window_seconds` | `API_RATE_LIMIT_WINDOW_SECONDS` | `60` | 限流滑动窗口长度（秒，> 0） |
| `api_max_request_bytes` | `API_MAX_REQUEST_BYTES` | `16384` | `/chat` 请求体上限（字节，>= 1） |
| `api_max_retries` | `API_MAX_RETRIES` | `1` | 流式首次进度前失败的最大重试次数（0~5） |
| `api_retry_backoff_seconds` | `API_RETRY_BACKOFF_SECONDS` | `0.5` | 重试前的固定等待秒数（>= 0） |
| `session_ttl_seconds` | `SESSION_TTL_SECONDS` | `86400` | 会话空闲过期时间（秒，> 0） |
| `session_max_sessions` | `SESSION_MAX_SESSIONS` | `1000` | 进程内存最多保留的会话数量（>= 1） |

配置约定：

- `.env` 是唯一密钥位置，代码、日志与接口响应不输出 API Key 等敏感配置；
- `APP_PORT` 超出 1-65535、`CHAT_*` 非正数、`API_*` 越界或
  `SESSION_TTL_SECONDS <= 0` / `SESSION_MAX_SESSIONS < 1` 时在创建 `Settings`
  阶段由 Pydantic 校验拒绝；
- `.env.example` 已补充 `APP_*`、`CHAT_*`、`API_*` 与 `SESSION_*` 示例值，
  可按需复制到 `.env` 修改。

## 3. 应用工厂

`app/main.py` 提供应用工厂：

```python
from app.config import Settings
from app.main import create_app

application = create_app()                       # 使用全局 settings + build_graph()
custom = create_app(Settings(app_name="Demo"))   # 注入自定义配置（测试常用）

# 注入假图（测试 / 自定义入口）
application = create_app(config, graph_factory=lambda: fake_graph)
```

- 工厂根据配置设置 `title` / `version`，注册 `/health`、`/`、`/chat` 与
  `/sessions` 会话管理路由；
- 当前生效配置保存在 `application.state.settings`；
- 图实例保存在 `application.state.graph`：默认通过 `app.agent.graph.build_graph()`
  创建，进程内复用同一 checkpointer；`graph_factory` 允许测试注入假图；
- 会话存储保存在 `application.state.session_store`：先创建图，再通过
  `install_sessions()` 创建 `SessionStore` 并绑定 checkpointer 清理回调，
  保证删除 / 过期 / 淘汰会话时同步清理对应 thread 状态；
- 模块级 `app = create_app()` 供 `uvicorn app.main:app` 使用。

## 4. 接口说明

### 4.1 `GET /health`

健康检查（liveness），返回 200 与固定 JSON 结构：

```json
{
  "status": "ok",
  "app": "ResearchLens",
  "version": "0.1.0"
}
```

说明：

- 只检查进程已启动，不检查 LLM / Qdrant / DuckDB 等外部依赖可达性；
- 依赖就绪检查（readiness）与监控上报可在后续运维阶段扩展；
- 字段 `app` / `version` 来自当前生效配置，可通过注入 `Settings` 改变。

### 4.2 `GET /`

根路由，返回服务名与入口提示：

```json
{
  "name": "ResearchLens",
  "docs": "/docs",
  "health": "/health"
}
```

### 4.3 `POST /chat`（SSE 流式问答）

#### 请求

```http
POST /chat
Content-Type: application/json
```

```json
{
  "question": "贵州茅台 2024 年 ROE 是多少？",
  "thread_id": "可选；不传时自动生成 chat-xxxxxxxxxxxx"
}
```

- `question`：去除首尾空白后必须非空，最大长度 2000 字符；
- `thread_id`：可选，最长 128 字符，只允许 `[A-Za-z0-9_-]`；不传时服务端生成
  `chat-<12位十六进制>` 并在 `start` 事件中返回。会话 ID 即 `thread_id`：
  首次使用会自动注册会话，显式传入已有 `thread_id` 时续聊同一会话（复用
  checkpointer 历史）；会话的查询、列表与删除见 4.5 节；
- 请求体不合法（缺失、空白、超长、非法 `thread_id` 等）由 FastAPI/Pydantic
  返回 422 JSON，不会进入工作流；Content-Type、请求体大小、限流与超时由
  4.4 节请求守卫负责。

```bash
curl -N -X POST http://127.0.0.1:8000/chat \
  -H "Content-Type: application/json" \
  -d '{"question": "贵州茅台 2024 年 ROE 是多少？"}'
```

#### 响应

```http
HTTP/1.1 200 OK
Content-Type: text/event-stream; charset=utf-8
Cache-Control: no-cache
Connection: keep-alive
X-Accel-Buffering: no
```

SSE 线格式统一为：

```text
event: <事件名>
data: <单行 JSON>

```

| 事件 | 时机 | data 示例 / 字段 |
|---|---|---|
| `start` | 请求开始、图执行前 | `{"thread_id":"chat-ab12cd34ef56"}` |
| `progress` | 每个节点执行完成 | `{"node":"router","status":"ok","summary":{"intent":"fact"}}` |
| `answer` | 整张图结束、verify 流程结束后 | `{"answer":"...","citations":[...],"notices":[...],"verify_passed":true,"retry_count":0,"intent":"fact","thread_id":"..."}` |
| `done` | 正常结束 | `{"status":"ok","thread_id":"..."}` |
| `error` | 超时或图执行异常 | `{"status":"error","code":"timeout" 或 "stream_error","message":"..."}` |
| 心跳注释 | 长时间无事件 | `: keep-alive`（SSE 注释行，客户端忽略） |

`progress.summary` 只包含安全摘要，不含公告原文、Prompt 或完整答案：

| 节点 | summary 字段 |
|---|---|
| `router` | `intent` |
| `plan` | `tools`（计划中的非空工具名列表） |
| `parse_params` | `code` / `codes` / `time_scope`（mode / years / periods / 截断后的 assumption） |
| `retrieve` | `docs_count` / `citations_count` |
| `act` | `tool_results_count` / `tools`（每个工具的 `name` 与 `status`） |
| `answer` | `answer_length`（不提前发送正文） |
| `verify` | `verify_passed` / `verify_errors_count` / `retry_target` |
| `prepare_retry` | `retry_target` / `retry_count` |

一次成功请求的示例输出（节选）：

```text
event: start
data: {"thread_id": "chat-ab12cd34ef56"}

event: progress
data: {"node": "prepare_turn", "status": "ok", "summary": {}}

event: progress
data: {"node": "router", "status": "ok", "summary": {"intent": "fact"}}

event: progress
data: {"node": "retrieve", "status": "ok", "summary": {"docs_count": 5, "citations_count": 2}}

event: progress
data: {"node": "verify", "status": "ok", "summary": {"verify_passed": true, "verify_errors_count": 0, "retry_target": ""}}

event: answer
data: {"answer": "……", "citations": [{"doc_id": "1225114741", "page": 8}], "notices": [], "verify_passed": true, "retry_count": 0, "intent": "fact", "thread_id": "chat-ab12cd34ef56"}

event: done
data: {"status": "ok", "thread_id": "chat-ab12cd34ef56"}
```

行为约定：

- **答案只在最终状态发送一次**：`compose` 可能在 `verify` 失败后重试，进度事件
  只报告 `answer_length`，`answer` 事件统一从整张图结束后的最终状态读取，
  避免把未通过校验的草稿当成最终答案；
- **重试表现**：重试会产生重复的 `progress`（如 `act`、`answer`、`verify` 出现
  两次）以及 `prepare_retry` 事件，但 `answer` / `done` 只发送一次；
- **心跳**：超过 `chat_heartbeat_seconds` 没有新事件时输出 `: keep-alive` 注释，
  防止代理/客户端把长时间运行的检索或 LLM 调用误判为连接卡死；
- **断连**：服务端在等待事件期间检查客户端是否断开；断连后停止向队列写入并
  结束生成器。后台线程是 daemon 线程，当前节点执行完后自行退出（Python 无法
  强制终止线程）；
- **超时**：超过 `chat_timeout_seconds` 时发送 `error`（`code="timeout"`）并
  关闭流；图执行异常时发送 `error`（`code="stream_error"`），错误信息截断到
  500 字符且不返回 traceback；
- **当前边界**：本接口暂不提供逐字 Token 流式（未来 `delta` 事件，已记录为
  扩展任务）；流式入口暂不开启 Trace / 用量记录（`TracedGraph` 目前只拦截
  同步 `invoke`，流式 Trace 接入已记录为后续扩展任务）。

### 4.4 请求守卫（校验 / 限流 / 超时 / 重试）

`app/api/guard.py` 在进入 `/chat` 路由与工作流之前提供统一守卫：

#### 请求校验

- **传输层**（`ChatGuardMiddleware`，纯 ASGI 中间件，只拦截 `POST /chat`，
  不缓冲响应体）：
  - `Content-Type` 必须以 `application/json` 开头（允许带 `; charset=...`），
    否则返回 415：

    ```json
    {"status": "error", "code": "unsupported_media_type", "message": "Content-Type 必须为 application/json"}
    ```

  - `Content-Length` 超过 `api_max_request_bytes`（默认 16384）返回 413：

    ```json
    {"status": "error", "code": "request_too_large", "message": "请求体过大（上限 16384 字节）"}
    ```

- **语义层**（`ChatRequest` 复用 guard 校验函数，失败由 Pydantic 返回 422）：
  - `question`：去首尾空白后长度 1~2000；拒绝 NUL 与其他非法控制字符
    （允许 `\t`、`\n`、`\r`）；
  - `thread_id`：可选；长度 1~128，只允许 `[A-Za-z0-9_-]`。

#### 限流

- 按客户端 IP（`request.client.host`）维护**内存滑动窗口**，默认每个 IP
  30 次 / 60 秒，可通过 `API_RATE_LIMIT_*` 或 `api_rate_limit_enabled=false` 调整；
- 超限返回 429，响应头带 `Retry-After`（建议等待秒数，至少 1）与
  `X-RateLimit-Limit`：

  ```json
  {"status": "error", "code": "rate_limited", "message": "请求过于频繁，请稍后重试"}
  ```

- 当前为**单进程内存**实现：进程重启清零、多 worker 不共享；后续压测/部署
  阶段再评估分布式共享存储（如 Redis）与限流指标上报。

#### 超时

- 复用 `chat_timeout_seconds` 作为 `/chat` 流式总预算，`/chat` 异步生成器使用
  guard 的 `Deadline` 对象检查剩余时间；
- 超时发送 `event: error`（`code="timeout"`）并关闭流，不会无限挂起；
- `CHAT_HEARTBEAT_SECONDS` 控制等待期间的心跳注释间隔。

#### 重试

- 规则由 `RetryPolicy` 定义：默认 `api_max_retries=1`、固定退避
  `api_retry_backoff_seconds=0.5`；
- **只在还没有输出任何 `progress` 事件前失败时才自动重试**（例如首次启动图
  立即异常）：关闭旧流迭代器、等待退避后重新执行；`start` 事件只发一次；
- 一旦已经输出过任意 `progress` 事件，后续失败不再自动重跑，直接发送
  `error`（`code="stream_error"`）——避免客户端看到重复进度、重复 LLM 调用
  以及 checkpointer 状态混乱；
- 重试次数耗尽后同样返回 `error(stream_error)`。

### 4.5 会话管理（`/sessions`）

`app/api/sessions.py` 把 `/chat` 的 `thread_id` 升级为可管理的会话：
**会话 ID 即 `thread_id`（`session_id == thread_id`）**，一个会话对应
checkpointer 中的一个 thread，同一会话多轮请求复用消息历史与滚动摘要，
不同会话互相隔离。

#### 接口一览

| 方法 | 路径 | 说明 | 成功响应 |
|---|---|---|---|
| `POST` | `/sessions` | 显式创建空会话，body 可选 `{"title": "..."}` | 201 + 会话元数据 |
| `GET` | `/sessions` | 分页列出会话，按 `updated_at` 倒序（`limit` 默认 20，范围 1~100；`offset` 默认 0） | 200 + `{"sessions": [...], "total": N}` |
| `GET` | `/sessions/{session_id}` | 会话详情 + 从 checkpointer 读取的 `messages` 历史 | 200 + 会话元数据 + `messages` |
| `DELETE` | `/sessions/{session_id}` | 删除会话并清理对应 checkpointer 状态 | 200 + `{"status": "deleted", "session_id": "..."}` |

会话元数据字段：

- `session_id` / `thread_id`：同值，可直接作为 `/chat` 的 `thread_id`；
- `title`：会话标题；显式创建时可选，缺失时由首次 `/chat` 问题自动生成
  （折叠连续空白，最多 50 字符，超长以 `...` 结尾）；已有标题不会被覆盖；
- `created_at` / `updated_at`：ISO-8601 UTC 时间；
- `last_question`：最近一次问题预览（单行，最多 200 字符）；
- `turn_count`：已记录的 `/chat` 请求次数；
- `messages`（仅详情）：按时间顺序的 `{"role", "content"}` 列表，
  `HumanMessage → user`、`AIMessage → assistant`、`SystemMessage → system`、
  `ToolMessage → tool`，其他类型为 `other`；内容块列表会拼接为纯文本。

#### 请求示例

```bash
# 创建会话
curl -X POST http://127.0.0.1:8000/sessions \
  -H "Content-Type: application/json" \
  -d '{"title": "贵州茅台跟踪"}'

# 列表 / 详情 / 删除
curl http://127.0.0.1:8000/sessions
curl http://127.0.0.1:8000/sessions/chat-ab12cd34ef56
curl -X DELETE http://127.0.0.1:8000/sessions/chat-ab12cd34ef56

# 使用会话发问（多轮续聊传同一 thread_id；不传时自动生成并注册会话）
curl -N -X POST http://127.0.0.1:8000/chat \
  -H "Content-Type: application/json" \
  -d '{"question": "贵州茅台 2024 年 ROE 是多少？", "thread_id": "chat-ab12cd34ef56"}'
```

#### 生命周期

- **创建**：`POST /sessions` 显式创建，或 `POST /chat` 首次使用某个
  `thread_id`（未传则自动生成 `chat-<12位十六进制>`）时自动注册；
- **活跃**：每次 `/chat` 通过校验进入路由后刷新 `updated_at`、`turn_count += 1`、
  `last_question`，空标题由本次问题生成；SSE 事件格式不变（`start` 仍只返回
  `thread_id`）；
- **过期**：默认空闲 24 小时（`SESSION_TTL_SECONDS=86400`）未使用即过期，
  采用惰性清理（`get / list / ensure / create / delete` 时顺带清理）；
- **容量淘汰**：默认最多保留 1000 个会话（`SESSION_MAX_SESSIONS=1000`），
  新建导致超限时按最久未活跃（`updated_at` 最旧）淘汰；
- **删除**：`DELETE /sessions/{session_id}` 移除元数据；
- **checkpointer 联动**：显式删除、TTL 过期与容量淘汰都会调用
  `checkpointer.delete_thread(thread_id)` 清理对应 thread 状态；删除后同一
  `thread_id` 再发 `/chat` 会创建全新会话（历史为空）；
- **错误响应**：会话不存在或已过期返回 404：
  `{"status": "error", "code": "session_not_found", "message": "会话不存在或已过期"}`；
  路径中的 `session_id` 只允许 `[A-Za-z0-9_-]` 且长度 1~128，格式非法返回 422；
  会话存储未初始化时返回 503（`code="session_store_unavailable"`）。

#### 当前边界

- 会话元数据与默认 `InMemorySaver` checkpointer 一样保存在**单进程内存**：
  进程重启即清空、多 worker 不共享；
- 当前没有鉴权与多用户隔离，任何调用方都可以按 `session_id` 查询 / 删除会话；
- 会话元数据持久化、多用户鉴权隔离与分布式共享会话属于后续扩展方向。

### 4.6 `/docs` 与 `/openapi.json`

FastAPI 自动提供 Swagger UI（`/docs`）与 OpenAPI 描述（`/openapi.json`），
标题与版本来自配置中的 `app_name` / `app_version`，`/health`、`/`、`/chat`
与会话管理路由均会自动出现在文档中。

## 5. 启动流程

```text
uvicorn app.main:app / python -m app.main
        │
        ▼
加载 app.config.settings（.env + 环境变量）
        │
        ▼
create_app()：设置 title/version，构建图实例，安装会话存储（绑定 checkpointer
              清理回调）与请求守卫中间件，注册 /health、/、/chat 与会话路由
        │
        ▼
监听 APP_HOST:APP_PORT（或 uvicorn 命令行参数）
        │
        ├── GET  /health → 健康检查
        ├── GET  /       → 服务入口提示
        ├── GET  /docs   → Swagger UI
        ├── POST /chat   → 先过守卫（Content-Type/大小/限流），再进入 SSE 流
        └── /sessions*   → 会话创建 / 列表 / 详情 / 删除（会话 ID 即 thread_id）
```

## 6. 测试与验证

```bash
pytest tests/test_main.py tests/test_chat.py tests/test_api_guard.py tests/test_sessions.py -q
pytest -q
```

`tests/test_main.py` 覆盖：模块级 `app` 的 `/health` 与 `/`、`create_app()`
默认配置与自定义配置注入、OpenAPI 标题/版本、`APP_*` 环境变量映射、非法端口
校验、`main()` 按配置调用 `uvicorn.run`。

`tests/test_chat.py` 覆盖：请求校验（422）、SSE 文本格式与安全摘要、成功事件
顺序与响应头、`thread_id` 生成/透传、重试重复 progress 但单次 answer、图异常
`error(stream_error)`、心跳注释、超时 `error(timeout)`、客户端断连提前结束、
OpenAPI 路由与真实 `build_graph` 流式集成。

`tests/test_api_guard.py` 覆盖：question / thread_id 语义校验、RateLimiter
滑动窗口与并发安全、415/413/429 中间件行为、关闭限流与假时钟窗口恢复、
Deadline / RetryPolicy 规则、首次进度前重试与已有进度不重试、超时兜底、
新配置字段边界。

`tests/test_sessions.py` 覆盖：会话文本工具、`SessionStore`（创建 / 续聊 /
分页 / 删除 / TTL 过期 / 容量淘汰 / 回调异常隔离 / 线程安全）、checkpointer
清理与消息历史转换、`/sessions` 接口与统一错误响应、`/chat` 自动注册会话与
删除后重建，以及真实 `build_graph`（假节点）多轮连续、会话隔离与删除后清空
历史。

手工验证：

```bash
uvicorn app.main:app --host 127.0.0.1 --port 8000
# 另开终端
curl http://127.0.0.1:8000/health
curl -X POST http://127.0.0.1:8000/sessions -H "Content-Type: application/json" -d '{"title": "演示会话"}'
curl http://127.0.0.1:8000/sessions
curl -N -X POST http://127.0.0.1:8000/chat \
  -H "Content-Type: application/json" \
  -d '{"question": "贵州茅台 2024 年 ROE 是多少？"}'
```

> `/chat` 会调用真实的 LLM / 检索 / DuckDB，需要外部服务可用；离线自动化测试
> 使用假图，不访问外部服务。

## 7. 当前边界与后续计划

- 已实现：应用工厂、配置加载、`/health`、`/`、`/chat` SSE 基础事件流
  （`start / progress / answer / done / error` + 心跳/断连/超时）、请求守卫
  （Content-Type / 请求体大小校验、按 IP 内存滑动窗口限流、首次进度前重试、
  `Deadline` 超时预算）、会话管理（`/sessions` 创建 / 列表 / 详情 / 删除、
  默认 24h 闲置过期与 1000 上限 LRU 淘汰、删除 / 过期 / 淘汰联动清理
  checkpointer、进程内存存储）、`uvicorn` / `python -m` 启动；
- 后续服务化任务：简单 UI（可选，RL-069）、部署/启动脚本（RL-070）；
- 后续扩展任务：逐字 Token 流式（SSE `delta` 事件，涉及 `app/llm.py` 与
  `app/agent/nodes/compose.py`）、流式入口 Trace / 用量记录、网页版可观测看板；
  会话元数据持久化 / 多用户鉴权隔离 / 分布式共享会话；多进程/分布式限流
  （Redis 等）与并发压测留待部署/压测阶段。
