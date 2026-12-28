# API 服务说明

本文说明当前已落地的 HTTP 接口与页面：FastAPI 启动骨架、配置加载、健康检查、
`POST /chat` SSE 流式问答（含逐字正文草稿 `reset` / `delta`）、请求守卫（参数校验、限流、超时与首次进度前重试）、
会话管理（`/sessions` 创建 / 列表 / 详情 / 删除、生命周期与 checkpointer 清理）、
账号认证与管理员用户管理、长期记忆、年报原文/下载以及 `/ui` 聊天页面。

相关代码与文档：

- 服务入口：[`app/main.py`](../app/main.py)
- SSE 流式接口：[`app/api/chat.py`](../app/api/chat.py)
- 请求守卫：[`app/api/guard.py`](../app/api/guard.py)
- 会话管理：[`app/api/sessions.py`](../app/api/sessions.py)
- 聊天页面：[`app/api/ui.py`](../app/api/ui.py) 与 [`app/api/static/`](../app/api/static/)
- 配置定义：[`app/config.py`](../app/config.py)
- 环境变量示例：[`.env.example`](../.env.example)
- 认证与管理：[`app/api/auth.py`](../app/api/auth.py)、[`app/api/admin.py`](../app/api/admin.py)、[`app/storage/app_db.py`](../app/storage/app_db.py)
- 年报原文与下载：[`app/api/reports.py`](../app/api/reports.py)
- 测试：[`tests/test_main.py`](../tests/test_main.py)、[`tests/test_chat.py`](../tests/test_chat.py)、[`tests/test_api_guard.py`](../tests/test_api_guard.py)、[`tests/test_sessions.py`](../tests/test_sessions.py)、[`tests/test_auth.py`](../tests/test_auth.py)、[`tests/test_reports.py`](../tests/test_reports.py)、[`tests/test_ui.py`](../tests/test_ui.py)

## 1. 启动方式

依赖与配置准备完成后（见根目录 `README.md` 的「快速开始」），有三种启动方式：

```bash
# 方式一：项目启动脚本（推荐，Git Bash / Linux / macOS）
bash scripts/run.sh --setup     # 首次创建 .venv 并安装依赖
bash scripts/run.sh --check     # 仅检查环境
bash scripts/run.sh             # 启动服务，默认 127.0.0.1:8000
bash scripts/run.sh --reload --port 8080

# 方式二：uvicorn 直接加载模块级 app（Windows PowerShell 等环境常用）
uvicorn app.main:app --host 127.0.0.1 --port 8000
# 开发时可加 --reload
uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload

# 方式三：python 模块入口，监听 APP_HOST / APP_PORT 配置
python -m app.main
```

- `scripts/run.sh` 自动定位项目根目录，优先使用 `.venv` 中的 Python；缺少 `.env`
  时会从 `.env.example` 复制并提示；`--host/--port` 未传时读取 `.env` 的
  `APP_HOST/APP_PORT`，未配置默认 `127.0.0.1:8000`；
- `uvicorn app.main:app` 直接使用模块级 `app = create_app()`；
- `python -m app.main` 调用 `main()`，从 `settings.app_host` / `settings.app_port`
  读取监听地址与端口（默认 `127.0.0.1:8000`）；
- 应用创建过程**不访问** LLM、Qdrant、Embedding 或 DuckDB，因此无密钥 / 离线
  环境也能启动并响应 `/health` 与 `/ui`；调用 `/chat` 时才会执行真实工作流；
- 首次打开 `/ui` 需注册/登录账号（数据保存在 `APP_DB_PATH`，默认 `data/app_state.db`），
  第一个注册的用户自动成为管理员。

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
| `session_ttl_seconds` | `SESSION_TTL_SECONDS` | `2592000` | 会话空闲过期时间（秒，> 0，默认 30 天） |
| `session_max_sessions` | `SESSION_MAX_SESSIONS` | `1000` | 每个用户最多保留的会话数量（>= 1） |
| `app_db_path` | `APP_DB_PATH` | `data/app_state.db` | 应用状态 SQLite 文件路径（用户 / 登录令牌 / 会话 / 消息状态） |
| `auth_token_ttl_seconds` | `AUTH_TOKEN_TTL_SECONDS` | `604800` | 登录 Cookie 令牌有效期（秒，> 0，默认 7 天） |
| `network_prefer_ipv4` | `NETWORK_PREFER_IPV4` | `false` | 本机 IPv6 出口异常时设为 `true`，项目内 Embedding / Rerank / LLM 的 HTTP 请求优先走 IPv4 |
| `trace_enabled` | `TRACE_ENABLED` | `true` | FastAPI 应用是否用 `TracedGraph` 构建图（覆盖流式 `/chat` 的 Trace 与 LLM 用量记录） |
| `trace_db_path` | `TRACE_DB_PATH` | 空 | Trace 持久化 DuckDB 路径；为空时使用默认主库 `data/research_lens.duckdb` |
| `query_transform_enabled` | `QUERY_TRANSFORM_ENABLED` | `true` | 是否启用检索前查询改写（规则改写） |
| `query_transform_llm_enabled` | `QUERY_TRANSFORM_LLM_ENABLED` | `false` | 是否对模糊/复合问题启用 LLM 改写（失败自动回退规则） |
| `query_transform_cache_size` | `QUERY_TRANSFORM_CACHE_SIZE` | `256` | 查询改写进程内缓存容量（条目数，>= 1） |
| `query_transform_cache_ttl_seconds` | `QUERY_TRANSFORM_CACHE_TTL_SECONDS` | `1800` | 查询改写缓存 TTL（秒，> 0） |
| `memory_enabled` | `MEMORY_ENABLED` | `true` | 是否启用跨会话长期记忆 |
| `memory_max_preferences` | `MEMORY_MAX_PREFERENCES` | `20` | 每用户偏好条数上限（>= 1） |
| `memory_max_analysis` | `MEMORY_MAX_ANALYSIS` | `50` | 每用户历史分析摘要条数上限（>= 1） |
| `memory_ttl_seconds` | `MEMORY_TTL_SECONDS` | `7776000` | 长期记忆过期时间（秒，默认 90 天，> 0） |

配置约定：

- `.env` 是唯一密钥位置，代码、日志与接口响应不输出 API Key 等敏感配置；错误文本与 SSE `error` 事件的 `message` 会经过统一脱敏（`sk-...`、Bearer、JWT、`api_key=...` 等替换为 `***`）；
- 提交前可运行 `python scripts/check_secrets.py` 扫描工作区是否疑似包含密钥，以及 `.env` / `.env.local` 是否被 Git 误跟踪；
- `APP_PORT` 超出 1-65535、`CHAT_*` 非正数、`API_*` 越界或
  `SESSION_TTL_SECONDS <= 0` / `SESSION_MAX_SESSIONS < 1` 时在创建 `Settings`
  阶段由 Pydantic 校验拒绝；
- `.env.example` 已补充 `APP_*`、`CHAT_*`、`API_*`、`SESSION_*`、`TRACE_*`、
  `MEMORY_*` 与 `QUERY_TRANSFORM_*` 示例值，可按需复制到 `.env` 修改；
- 若本机存在“DNS 返回 AAAA 记录但 IPv6 出口不通”（外部调用每次先等 IPv6
  超时再回退 IPv4，导致检索/LLM 很慢），可在 `.env` 设置
  `NETWORK_PREFER_IPV4=true`：只让本项目创建的 httpx 客户端绑定本地 IPv4
  地址 `0.0.0.0`，不修改操作系统网络配置，也不影响机器上其他程序；正常
  IPv6 环境保持默认 `false` 即可。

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
  "health": "/health",
  "sessions": "/sessions",
  "ui": "/ui"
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

- `question`：去除首尾空白后必须非空，最大长度 2000 字符；拒绝 NUL / DEL / C0/C1 控制字符（仅允许 `\t`、`\n`、`\r`），并拒绝零宽空格、双向覆盖控制符、BOM、私用区等不可见 Unicode 字符；正常中文、英文、标点与 emoji 允许；
- `thread_id`：可选，最长 128 字符，只允许 `[A-Za-z0-9_-]`；不传时服务端生成
  `chat-<12位十六进制>` 并在 `start` 事件中返回。会话 ID 即 `thread_id`：
  首次使用会自动注册会话，显式传入已有 `thread_id` 时续聊同一会话（复用
  checkpointer 历史）；会话的查询、列表与删除见 4.5 节；
- 请求体走字段白名单：`/chat`、`/sessions`、`/auth/*`、`/admin/users` 的请求模型均设置 `extra="forbid"`，传入未知字段直接 422；
- 请求体不合法（缺失、空白、超长、非法 `thread_id`、不可见字符、未知字段等）由 FastAPI/Pydantic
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
| `reset` | compose 开始生成正文（verify 重试时再次发送） | `{"scope":"answer"}`：客户端清空已显示的草稿文本 |
| `delta` | 模型每返回一块正文增量 | `{"seq":1,"text":"..."}`：每个 `reset` 后 `seq` 从 1 递增；只含结论正文，不含口径说明/引用/免责声明 |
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

event: reset
data: {"scope": "answer"}

event: delta
data: {"seq": 1, "text": "中国神华 2025 年 ROE 为 "}

event: delta
data: {"seq": 2, "text": "10.32% [1]。"}

event: answer
data: {"answer": "……", "citations": [{"doc_id": "1225114741", "page": 8}], "notices": [], "verify_passed": true, "retry_count": 0, "intent": "fact", "thread_id": "chat-ab12cd34ef56"}

event: done
data: {"status": "ok", "thread_id": "chat-ab12cd34ef56"}
```

行为约定：

- **答案只在最终状态发送一次**：`compose` 可能在 `verify` 失败后重试，进度事件
  只报告 `answer_length`，`delta` 只是未校验草稿；`answer` 事件统一从整张图
  结束后的最终状态读取，是权威结果，会替换之前展示的草稿并附带校验结果；
- **流式草稿与重置**：`reset` 表示新一轮正文生成开始（首次 compose 和 verify
  重试都会发送），客户端应清空旧草稿；`delta` 的 `seq` 在每次 `reset` 后从 1
  重新计数；`reset` / `delta` 不写入状态与历史消息，断连或超时后服务端不再
  入队新事件；
- **重试表现**：重试会产生重复的 `progress`（如 `act`、`answer`、`verify` 出现
  两次）以及 `prepare_retry` 事件，但 `answer` / `done` 只发送一次；重试期间的
  草稿通过新的 `reset` 清除；
- **长期记忆**：`MEMORY_ENABLED=true` 时，问题开头为显式“记住/忘记/清空记忆”
  指令会在路由层执行并由 `direct_reply=true` 返回固定回复（不进入 router / 检索 /
  工具）；普通投研问题每轮注入当前用户长期记忆上下文供 compose:v11 参考，成功且
  通过校验的回答自动保存分析摘要。详细行为与边界见 [memory.md](memory.md)；
- **心跳**：超过 `chat_heartbeat_seconds` 没有新事件时输出 `: keep-alive` 注释，
  防止代理/客户端把长时间运行的检索或 LLM 调用误判为连接卡死；
- **断连**：服务端在等待事件期间检查客户端是否断开；断连后停止向队列写入并
  结束生成器。后台线程是 daemon 线程，当前节点执行完后自行退出（Python 无法
  强制终止线程）；
- **超时**：超过 `chat_timeout_seconds` 时发送 `error`（`code="timeout"`）并
  关闭流；图执行异常时发送 `error`（`code="stream_error"`），错误信息截断到
  500 字符且不返回 traceback；
- **当前边界**：本接口不输出模型原始思维链 / reasoning，也不在流式阶段提供
  额外过程面板（研究过程仍由 `progress` 事件驱动）；默认 `TRACE_ENABLED=true`
  时 `create_app()` 使用 `TracedGraph`，流式 `graph.stream` 调用会记录节点 /
  工具 span 与 LLM 用量，`answer` 事件会附带 `trace_id`，可用
  `python -m app.observe.trace show <trace_id>` 查看；设置 `TRACE_ENABLED=false`
  可关闭。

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

- **语义层**（`ChatRequest` 等请求模型复用 guard 校验函数，失败由 Pydantic 返回 422）：
  - `question`：去首尾空白后长度 1~2000；拒绝 NUL / C0/C1 控制字符（允许 `\t`、`\n`、`\r`）以及零宽空格、双向覆盖控制符、BOM、私用区等不可见 Unicode 字符；
  - `thread_id`：可选；长度 1~128，只允许 `[A-Za-z0-9_-]`；
  - 所有 API 请求模型启用字段白名单（`extra="forbid"`），多余字段直接拒绝；
  - 异常文本与 SSE `error.message` 走 `redact_sensitive_text` 脱敏，避免密钥出现在响应或日志中。

#### 限流压测（离线可复现）

使用 `scripts/load_test.py` 在进程内注入假图与临时 SQLite，对 `/chat` 发起并发请求，不调用真实 LLM/Qdrant：

```bash
python scripts/load_test.py
python scripts/load_test.py --requests 60 --concurrency 10 --rate-limit 20 --delay-ms 10
python scripts/load_test.py --json-output result/load_test.json
```

默认配置（30 请求、并发 5、限流 10 次/60 秒）下的预期结论：允许的 10 个请求返回
200 SSE，其余 20 个请求返回 429 且全部带 `Retry-After`，无 5xx、无未捕获异常。
报告输出 QPS、延迟平均值/P50/P95/P99、状态码分布与检查结果；该结论仅适用于当前
单进程内存限流实现，多 worker/分布式限流仍需共享存储后另行压测。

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
  助手消息还会保存并返回当轮的 `citations / intent / direct_reply /
  verify_passed / retry_count`（保存在 `state_json` 每条消息的 `meta` 中，
  升级前的老会话会从答案正文的参考引用段解析恢复 `citations`），
  因此重新登录后打开历史会话仍可点击参考文献、正文 `[n]` 查看原文并下载 PDF。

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
- **过期**：默认空闲 30 天（`SESSION_TTL_SECONDS=2592000`）未使用即过期，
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

- 会话元数据与消息状态快照保存在本地 SQLite（`data/app_state.db`），进程重启后
  仍在；进程内 checkpointer 在重启后为空时，`/chat` 会自动从 SQLite 快照恢复
  多轮上下文（`messages / memory_summary / code / codes / time_scope`）；
- 所有 `/sessions` 与 `/chat` 接口都要求登录，会话按用户隔离：只能查看、删除、
  续聊自己的会话，访问他人会话统一返回 404；
- 本地单机演示定位，不处理多进程 / 多机共享（后续可替换为 Redis / PostgreSQL）。

### 4.6 用户认证与管理员用户管理（`/auth`、`/admin`）

`app/api/auth.py` 提供最小可用的本地账号体系（用户 / 令牌存于 `data/app_state.db`）：

| 方法 | 路径 | 说明 |
|---|---|---|
| `POST` | `/auth/register` | 注册并自动登录，body `{"username", "password"}`；用户名 3~32 位字母/数字/`_`/`-`，密码至少 6 位；重复返回 409 |
| `POST` | `/auth/login` | 账号密码登录；失败统一返回 401 `invalid_credentials` |
| `POST` | `/auth/logout` | 删除令牌并清除 Cookie |
| `GET` | `/auth/me` | 返回当前登录用户信息，未登录返回 401 |

- 密码使用 PBKDF2-HMAC-SHA256 + 随机盐哈希存储；登录成功后写入 HttpOnly、SameSite=Lax 的 Cookie `rl_session`，数据库只保存令牌的 SHA-256 哈希；
- 第一个注册的用户自动成为管理员（`is_admin=true`）；所有业务接口未登录返回 401 `unauthorized`。

管理员用户管理接口（仅管理员可调用，普通用户返回 403 `forbidden`，可配合 `/docs` 使用）：

| 方法 | 路径 | 说明 |
|---|---|---|
| `GET` | `/admin/users` | 用户列表 |
| `POST` | `/admin/users` | 新增用户，body `{"username", "password"}` |
| `PATCH` | `/admin/users/{user_id}` | 修改用户名或重置密码，body 至少提供 `username` 或 `password` |
| `DELETE` | `/admin/users/{user_id}` | 删除用户（级联删除其令牌与会话）；不能删除当前登录账号 |

### 4.7 年报原文与 PDF 下载（`/reports`）

`app/api/reports.py` 只读本机 `data/chunks` 与 `data/pdfs` 数据，不访问外部网络；三个接口均需登录（未登录返回 401）：

| 方法 | 路径 | 说明 |
|---|---|---|
| `GET` | `/reports/{doc_id}/pages/{page}` | 返回该页原文：`doc_id / title / company_name / report_year / page / page_count / section / chunks[{chunk_index, section, text}] / has_prev / has_next / prev_page / next_page`；`doc_id` 仅数字、`page` 为正整数，找不到返回 404 `source_not_found` |
| `GET` | `/reports/{doc_id}/pages/{page}/image` | 用 pypdfium2 将 PDF 对应页渲染为 PNG 原页图片（地图、复杂表格等页面保真展示）；页码越界返回 404 |
| `GET` | `/reports/{doc_id}/file` | 返回 PDF，`Content-Disposition: inline`（浏览器新标签预览） |
| `GET` | `/reports/{doc_id}/download` | 返回 PDF，`Content-Disposition: attachment`，文件名为年报标题（如 `中国神华2025年度报告.pdf`）；不存在返回 404 `report_not_found` |

- 上一页 / 下一页按切块数据中实际存在的相邻页计算（缺失页自动跳过）；
- `/ui` 中正文 `[n]` 角标与底部「参考引用」主文字为蓝色链接，点击在当前页弹出 `#source-modal` 原文悬浮弹窗（默认展示「原页图片」，可切换「提取文本」，支持 60%~200% 缩放、滚动、上一页/下一页、`Esc`/遮罩/`×` 关闭，不改变页面 URL）；引用下方按 `doc_id` 去重提供「下载 PDF」蓝色链接。

### 4.8 `/ui` 聊天页面

`/ui` 是一个聊天式交互页面（支持逐字流式草稿、最终 Markdown 渲染、正文引用角标、参考文献原文弹窗与 PDF 下载），参考 DeepSeek / ChatGPT / Claude 等 AI 网页版的简洁
两态布局；由 `app/api/ui.py` 返回 HTML，所有 CSS / JS / 图标都在 `/ui/static/`
下本地提供，不使用任何外部 CDN、字体或前端构建工具。

#### 页面两态

| 状态 | 触发 | 布局 |
|---|---|---|
| 首页态（默认） | 打开 `/ui` | 左上角 logo 与快捷图标（会话列表 / 搜索会话 / 新对话）；中间问候语“你好，我能帮什么忙吗？”与大圆角输入框（placeholder `给研镜发送消息`）；输入框下方为“仅支持 A 股财报、公告与投研分析类问题，不支持闲聊、写作、编程等非投研请求”提示与 4 张投研问题分类卡片（诊股分析 / 条件选股 / 公司对比 / 公告检索，点击仅将示例问题填入输入框，由用户修改后自行发送） |
| 工作台态 | 发送问题、点击历史会话、或 `/ui?session=<id>` | 左侧会话栏 + 中间消息列 + 底部悬浮输入区（placeholder `问点什么，一起探索`），下方免责声明“内容由 AI 生成，仅供参考，不构成投资建议” |

- 首页发送问题后立即切到工作台态：先渲染用户问题与“正在分析”的助手消息，再流式
  消费 `/chat` 的 SSE 事件；`start` 返回的 `thread_id` 即当前会话 ID，写入地址栏
  `?session=` 并刷新左侧会话列表；
- 工作台“开启新对话”回到首页态；“删除当前会话”也回到首页态；刷新页面带
  `?session=<id>` 可直接恢复该会话历史；
- 窄屏（≤ 768px）侧栏变为抽屉（遮罩 + Esc 关闭），首页与输入区自适应宽度。

#### 接入的现有能力

| 界面区域 | 说明 |
|---|---|
| 左侧会话栏 | 调用 `GET /sessions?limit=50` 按 `updated_at` 分组展示：今天 / 昨天 / 7 天内 / 30 天内 / 更早按 `YYYY-MM`；悬停 `⋯` 删除（`DELETE /sessions/{id}`，二次确认）；底部调用 `GET /health` 显示服务状态与版本 |
| 会话搜索弹窗 | 点击首页或侧栏的搜索图标打开居中弹窗：背景变暗并模糊（`backdrop-filter`），圆角搜索框 placeholder 为“搜索对话内容...”，右侧 `×` 关闭；输入关键词实时过滤会话（匹配标题与最近问题并高亮命中），点击结果直接进入对应会话；支持点击遮罩与 `Esc` 关闭 |
| 侧栏收起顶栏 | 桌面端点击侧栏收起按钮（或窄屏抽屉关闭）后，主区域顶部显示 logo 图标 + 胶囊三按钮（展开侧栏 / 搜索 / 新对话）+ 当前会话标题，与 DeepSeek 折叠侧栏样式一致；搜索弹窗与新建对话行为不变 |
| 多轮对话 | 同一会话后续问题自动携带 `thread_id`，复用 checkpointer 历史（如省略公司名的追问）；历史会话通过 `GET /sessions/{id}` 的 `messages` 还原用户 / 助手文本 |
| 研究过程卡片 | 消费 `/chat` 的 `progress` 事件，按节点展示中文步骤：准备对话、理解问题（意图标签）、规划步骤（工具中文名）、解析参数（股票代码 / 年份 / 报告期）、检索公告（片段数 / 引用数）、查询数据（工具名与成功 / 失败）、生成回答（字数）、校验答案（通过 / 错误数 / 重试目标）、调整重试（重试次数）；流式时展开，完成后折叠为摘要，可点击展开 |
| 答案展示 | 流式阶段消费 `reset` / `delta`，以纯文本逐字展示未校验正文草稿（带闪烁光标，不解析 Markdown）；收到 `answer` 后清空草稿并用安全 Markdown 渲染最终正文，同时展示意图标签、校验徽标（“已通过数字与引用校验”或“校验未通过” + 重试次数）、参考引用（`company_name` / `report_year` / `page` / `doc_id`）、`notices` 提示与复制按钮；异常/超时清空草稿，用户停止生成保留部分草稿并标记已停止；开启 Trace 时状态中存在 `trace_id`，前端显示 Trace 标签；范围/合规固定回复（`direct_reply=true`：寒暄 / 非投研问题 / 合规限制）只展示意图标签与固定文案，不显示校验徽标与引用区 |
| 请求守卫错误 | HTTP 错误体 `{status, code, message}` 映射为可读提示：429 展示 `Retry-After` 秒数，413 / 422 / 5xx 对应中文说明；SSE `error` 事件（`timeout` / `stream_error`）在消息内显示错误卡片并提供“重试”按钮 |
| 发送控制 | 输入框自动增高、2000 字计数、`Enter` 发送 / `Shift+Enter` 换行；发送中可点“停止”通过 `AbortController` 断开请求；请求进行中禁止重复发送 |

#### 安全与边界

- 所有来自接口 / 模型 / 会话列表的文本都通过 `textContent` 写入 DOM，不拼接
  HTML 字符串，不执行动态脚本；
- 页面对应的 `/ui` 与 `/ui/static/*` 不经过 `/chat` 的请求守卫中间件；
- 当前边界：文本聊天（支持逐字流式草稿与最终 Markdown 渲染），不支持模型原始
  思维链展示、附件 / 语音 / 多模态、模型切换；历史会话只还原文本消息，当轮的
  研究过程 / 引用 / 校验信息不落库；
- 范围/合规前置判定：router 会把寒暄、非投研请求、买卖建议/目标价/股价预测等
  合规红线路由到 `direct_reply` 固定回复（不进入检索、工具、compose、verify），
  固定回复的 `answer` 事件附带 `direct_reply: true`；合规文案不构成投资建议；
- `/ui` 不在 OpenAPI 中展示（`include_in_schema=False`）。

#### 手动打开

```bash
uvicorn app.main:app --host 127.0.0.1 --port 8000
# 浏览器打开：
#   http://127.0.0.1:8000/ui
```

页面本身不访问 LLM / Qdrant / DuckDB，离线也能打开并加载会话列表；发送问题后
才会执行真实工作流（需要外部服务可用）。

### 4.9 `/docs` 与 `/openapi.json`

FastAPI 自动提供 Swagger UI（`/docs`）与 OpenAPI 描述（`/openapi.json`），
标题与版本来自配置中的 `app_name` / `app_version`，`/health`、`/`、`/chat`
与会话管理路由均会自动出现在文档中。

### 4.10 长期记忆管理（`/memory`）

全部接口都需要登录（Cookie 鉴权），按当前登录用户 `user_id` 隔离；详细规则见
[memory.md](memory.md)。

| 方法与路径 | 请求体 | 说明 |
|---|---|---|
| `GET /memory` | — | 返回 `{"preferences": [...], "analysis": [...], "total": n}`；只返回当前用户未过期记忆 |
| `POST /memory/preferences` | `{"content": "...", "key": "可选"}` | 新增或更新偏好；`key` 不传时按规则自动分类；同 key 覆盖为最新内容（纠错）；返回记录 |
| `DELETE /memory/{memory_id}` | — | 删除当前用户一条记忆；不存在或属于其他用户返回 404 `memory_not_found` |
| `DELETE /memory` | — | 清空当前用户全部记忆，返回 `{"deleted": n}` |

请求示例：

```bash
curl -b cookies.txt -X POST http://127.0.0.1:8000/memory/preferences \
  -H "Content-Type: application/json" \
  -d '{"content": "回答先给结论，保持简洁"}'

curl -b cookies.txt http://127.0.0.1:8000/memory
```

行为约定：

- `PreferenceCreateRequest` 启用 `extra="forbid"`；`content` 去除空白后不能为空且
  最多 300 字；`key` 只允许 `[a-z0-9_:-]{1,64}`；
- 字段非法、空白、超长或非法 key 返回 422；`MEMORY_ENABLED=false` 时全部接口返回
  503 `memory_disabled`；存储未初始化返回 503 `memory_store_unavailable`；
- 记忆记录文本已清洗、截断并脱敏疑似密钥；分析摘要的 `citations` 只返回定位字段，
  不保存公告原文。

## 5. 启动流程

```text
uvicorn app.main:app / python -m app.main
        │
        ▼
加载 app.config.settings（.env + 环境变量）
        │
        ▼
create_app()：设置 title/version，构建图实例，安装会话存储（绑定 checkpointer
              清理回调）与请求守卫中间件，注册 /health、/、/chat、会话路由与
              /ui 页面及静态资源
        │
        ▼
监听 APP_HOST:APP_PORT（或 uvicorn 命令行参数）
        │
        ├── GET  /health      → 健康检查
        ├── GET  /            → 服务入口提示
        ├── GET  /docs        → Swagger UI
        ├── GET  /ui          → 聊天页面（/ui/static/* 本地静态资源，含 Markdown 渲染、引用原文弹窗与 PDF 下载）
        ├── POST /chat        → 先过守卫（Content-Type/大小/限流），再进入 SSE 流
        ├── /sessions*        → 会话创建 / 列表 / 详情 / 删除（会话 ID 即 thread_id）
        └── /memory*          → 长期记忆查看 / 偏好新增更新 / 删除 / 清空（按用户隔离）
```

## 6. 测试与验证

```bash
pytest tests/test_main.py tests/test_chat.py tests/test_api_guard.py tests/test_sessions.py tests/test_ui.py -q
pytest -q
```

`tests/test_main.py` 覆盖：模块级 `app` 的 `/health` 与 `/`、`create_app()`
默认配置与自定义配置注入、OpenAPI 标题/版本、`APP_*` 环境变量映射、非法端口
校验、`main()` 按配置调用 `uvicorn.run`。

`tests/test_chat.py` 覆盖：请求校验（422）、SSE 文本格式与安全摘要、成功事件
顺序与响应头、`thread_id` 生成/透传、重试重复 progress 但单次 answer、图异常
`error(stream_error)`、心跳注释、超时 `error(timeout)`、客户端断连提前结束、
OpenAPI 路由与真实 `build_graph` 流式集成；流式 `reset` / `delta` 与长期记忆
指令/上下文注入/分析摘要自动保存。

`tests/test_memory_api.py` 覆盖：`/memory` 未登录 401、偏好新增/自动分类/同 key
更新/删除/清空、分析摘要列表字段、过期过滤、请求校验 422、用户隔离、记忆禁用
503 与管理员删除用户级联清理。

`tests/test_api_guard.py` 覆盖：question / thread_id 语义校验（含不可见 Unicode、未知字段拒绝）、错误文本脱敏、RateLimiter
滑动窗口与并发安全、415/413/429 中间件行为、关闭限流与假时钟窗口恢复、
Deadline / RetryPolicy 规则、首次进度前重试与已有进度不重试、超时兜底、
新配置字段边界。`tests/test_load_test.py` 覆盖离线压测的分位数、并发限流
（200/429/Retry-After）、JSON 输出与 CLI 退出码。

`tests/test_sessions.py` 覆盖：会话文本工具、`SessionStore`（创建 / 续聊 /
分页 / 删除 / TTL 过期 / 容量淘汰 / 回调异常隔离 / 线程安全）、checkpointer
清理与消息历史转换、`/sessions` 接口与统一错误响应、`/chat` 自动注册会话与
删除后重建，以及真实 `build_graph`（假节点）多轮连续、会话隔离与删除后清空
历史。

`tests/test_ui.py` 覆盖：`/ui` 页面结构与文案（首页 / 工作台关键 id、placeholder、
免责声明、模板）、仅引用本地静态资源、CSS / JS / logo / favicon 资源访问与类型、
未知资源与路径穿越 404、脚本接口与 SSE 事件契约、节点 / 意图 / 工具中文映射、
安全渲染（`textContent`、无动态 HTML 拼接与动态脚本）、HTML 与 JS 的 id 一致性、
根路由 `ui` 入口与 OpenAPI / `/health` 回归。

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
# 浏览器打开聊天页面：
#   http://127.0.0.1:8000/ui
```

> `/chat` 与页面里的问答会调用真实的 LLM / 检索 / DuckDB，需要外部服务可用；
> 离线自动化测试使用假图，不访问外部服务。

## 7. 当前边界与已知限制

- 已实现：应用工厂、配置加载、`/health`、`/`、`/chat` SSE（`start / progress / reset / delta / answer / done / error`、逐字正文草稿、心跳/断连/超时/停止、首包前重试）、请求守卫（Content-Type / 请求体大小校验、按 IP 内存滑动窗口限流、`Deadline` 超时预算）、会话管理（`/sessions` 创建 / 列表 / 详情 / 删除、默认 30 天空闲过期与每用户 1000 上限 LRU 淘汰、删除 / 过期 / 淘汰联动清理 checkpointer、SQLite 持久化与重启恢复）、账号认证与管理员用户管理（`/auth`、`/admin/users`、PBKDF2 密码哈希、Cookie 与 SHA-256 令牌、用户隔离）、长期记忆（`/memory`）、年报原文与 PDF（`/reports`）、`/ui` 聊天页面（登录、首页/工作台、Markdown 渲染、参考文献原文弹窗、PDF 下载）、`scripts/run.sh` 启动脚本与 `uvicorn` / `python -m` 启动；
- 当前边界：单进程本地部署（SQLite + 本地 DuckDB + Qdrant Cloud），多进程/多机共享会话、分布式限流（Redis 等）与跨进程会话共享尚未实现；网页版可观测看板与独立用户/记忆管理前端尚未实现；本接口不输出模型原始思维链/reasoning。
