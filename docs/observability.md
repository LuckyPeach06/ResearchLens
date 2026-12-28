# 可观测性：Trace、工具审计、Token/成本与延迟统计

本文说明已落地的可观测能力：一次 Agent 请求的节点链路、工具调用、耗时、错误与
脱敏摘要如何持久化与查询，每次 LLM 调用的 Token/成本如何记录、聚合与配置单价，
以及最近请求的端到端 / 节点级延迟 P50 / P95 如何统计。可观测性看板/前端可视化目前未实现，不在本文范围内。

相关代码与文档：

- Trace 核心：[`app/observe/trace.py`](../app/observe/trace.py)
- Token/成本统计：[`app/observe/usage.py`](../app/observe/usage.py)
- 延迟统计：[`app/observe/latency.py`](../app/observe/latency.py)
- 建表 DDL：[`app/data/db.py`](../app/data/db.py)（`TRACE_SCHEMA_SQL` / `ensure_trace_schema`、`USAGE_SCHEMA_SQL` / `ensure_usage_schema`）
- 图入口：[`app/agent/graph.py`](../app/agent/graph.py)（`build_graph`）
- LLM 调用出口：[`app/llm.py`](../app/llm.py)（`invoke_llm` / `stream_llm` 调用 `record_llm_usage`）
- 工具守卫：[`app/tools/guard.py`](../app/tools/guard.py)（`tool_guard` 的审计入口）
- 演示 / 冒烟入口：[`scripts/demo/demo_chat.py`](../scripts/demo/demo_chat.py)、[`scripts/smoke/smoke_graph.py`](../scripts/smoke/smoke_graph.py)
- 测试：[`tests/observe/test_trace.py`](../tests/observe/test_trace.py)、[`tests/observe/test_usage.py`](../tests/observe/test_usage.py)、[`tests/observe/test_latency.py`](../tests/observe/test_latency.py)

## 1. 设计目标与边界

Trace 解决的问题：一次请求经过了哪些节点、每个节点和工具花了多久、哪一步
失败、最终校验是否通过，以及失败时已经执行到哪一步。Token/成本统计在此之上
回答：每次请求调用了哪些模型、消耗多少 token、花了多少钱、哪个节点成本最高，
以及最近请求的单次平均成本。延迟统计基于已落库的 Trace 耗时做只读聚合，回答
端到端与各节点的 P50 / P95 延迟，不新增埋点。记录内容面向排查与性能分析，
不保存完整公告原文、完整模型 Prompt 或 API Key。

核心约定：

1. **入口显式开启**：`build_graph()` 默认关闭 Trace，不写库、不向状态注入
   `trace_id`；只有显式传入 `trace_enabled=True`，或调用方主动进入
   `trace_session()` 上下文时才会记录。FastAPI 应用通过 `TRACE_ENABLED`
   （默认 `true`）在 `create_app()` 中构建 `TracedGraph`，因此线上 `/chat`
   流式请求默认记录 Trace；如需关闭可设置 `TRACE_ENABLED=false`。普通单测、
   检索评测与端到端评测不会产生 Trace 与 LLM 用量数据。
2. **主库 `logs` schema 存储**：Trace / 用量表与 `logs.data_load_log` 放在同一个
   `data/research_lens.duckdb` 的 `logs` schema 中；`reset_schema()` 只重建
   `main` 下的四张业务表，不删除 `logs` 下的日志、Trace 与用量记录。
3. **旁路观测**：Trace / 用量记录或持久化失败不能改变业务结果。工具 guard 的
   tool span 记录失败会被忽略；LLM 用量记录失败只写 warning；Trace 会话退出时
   持久化失败只写 logger warning，不覆盖正常返回值或原始异常。
4. **失败链路保留**：节点抛异常时该节点 span 记为 `error`；图执行异常时 run
   记为 `error` 并保存异常类型与信息，已收集到的 span 仍会落库。
5. **Token/成本随 Trace 采集**：每次成功返回的 LLM 调用在 Trace 会话内记录一条
   `logs.llm_usage`；未开启 Trace 的调用不写库（端到端评测仍使用结果中的
   `usage` 字段与评测 metrics 统计）。
6. **并发与保留**：`TraceSession` 内部使用可重入锁，并行分支 / 多线程工具调用
   可共享同一会话；`persist_trace()` 在进程内串行写入，避免多个并发流式请求
   同时写 DuckDB 触发 write-write conflict。历史 Trace 默认只追加，通过
   `cleanup` 命令显式清理，不自动删除。

## 2. 开启方式

### 2.1 通过图入口开启（推荐）

```python
from app.agent.graph import build_graph

graph = build_graph(trace_enabled=True)
result = graph.invoke(
    {"question": "中国神华 2025 年营业收入是多少？"},
    config={"configurable": {"thread_id": "demo-thread"}},
)
print(result["trace_id"])

# 同步流式调用：chunk 原样透传，迭代结束后同样落 Trace
for chunk in graph.stream(
    {"question": "中国神华 2025 年营业收入是多少？"},
    config={"configurable": {"thread_id": "demo-thread"}},
    stream_mode="updates",
):
    print(chunk)
```

- 开启后 `build_graph()` 返回 `TracedGraph` 代理：
  - 每次 `invoke()` / `stream()` / `astream()` / `ainvoke()` 生成（或沿用输入
    中的）`trace_id`，写入 `ResearchState.trace_id`；
  - 节点被 `trace_node()` 包装，记录 `kind=node` 的 span；
  - `config` 中的 `thread_id` 写入 `logs.trace_run.thread_id`；
  - 调用结束或流迭代结束后自动持久化 run 与 spans；流式调用会尝试从最终
    状态补充 `intent / verify_passed / retry_count`；
  - 流式消费者提前关闭迭代器（`break` / `close()` / `aclose()`）按正常结束
    处理，不标记 `error`，已收集的 span 仍会落库；
  - `get_state` / `checkpointer` 等其他属性透传到底层 `CompiledStateGraph`。
- 可选 `trace_db_path` 指定其他 DuckDB 文件；默认使用主库
  `data/research_lens.duckdb`（测试中可传 `tmp_path` 下的临时库）。
- 也可以显式传入 `trace_id`：`graph.invoke({"question": "...", "trace_id": "my-trace-1"}, ...)`，
  适合与外部请求 ID 关联。
- 并发安全：`TraceSession` 的 span / usage 收集加锁，`persist_trace()` 的落库
  阶段进程内串行；多个并发流式请求各自独立 Trace，不共享请求级状态。

### 2.2 手动开启 Trace 会话

需要手工记录 span 或验证工具守卫集成时使用：

```python
from app.observe.trace import trace_session, trace_node

wrapped = trace_node("act", my_node)
with trace_session(trace_id="manual-1", question="手动链路") as session:
    wrapped({"question": "手动链路"})
    session.record_result({"intent": "fact", "verify_passed": True, "retry_count": 0})
```

退出上下文时自动 `finish()` 并持久化；异常退出时自动把 run 标记为 `error`
并保留已产生的链路。

### 2.3 演示与冒烟入口

`scripts/demo/demo_chat.py` 与 `scripts/smoke/smoke_graph.py` 显式调用
`build_graph(trace_enabled=True)`，因此运行演示后会直接在主库留下 Trace，
可立即用命令行查看；`scripts/smoke/smoke_graph.py` 还会打印本次 `trace_id`。

### 2.4 FastAPI / `/chat` 入口（默认开启）

`app/main.py` 的 `create_app()` 在未注入 `graph_factory` 时按配置构建图：

- `TRACE_ENABLED`（环境变量 `TRACE_ENABLED`，默认 `true`）：是否启用
  `TracedGraph`；关闭时使用普通 `build_graph()`；
- `TRACE_DB_PATH`（环境变量 `TRACE_DB_PATH`，默认空字符串）：Trace 数据库
  路径；为空时使用默认主库 `data/research_lens.duckdb`。

因此本地启动服务后的真实 `/chat` 请求（后台线程消费 `graph.stream(...,
stream_mode="updates")`）会自动记录 run、节点 span、工具 span 与 LLM 用量；
SSE `answer` 事件中的 `trace_id` 可直接用于
`python -m app.observe.trace show <trace_id>` 查看完整链路。测试或调用方显式
传入 `graph_factory` 时按注入图原样使用，不受这两个配置影响。

## 3. 存储表结构

### 3.1 `logs.trace_run`（一次请求一行）

| 字段 | 类型 | 说明 |
|---|---|---|
| `trace_id` | `VARCHAR PRIMARY KEY` | 请求链路唯一 ID，格式 `YYYYMMDD_HHMMSS_<8位十六进制>` |
| `thread_id` | `VARCHAR` | LangGraph 会话 ID（`configurable.thread_id`），可为空 |
| `question` | `VARCHAR` | 本轮用户问题（超过 2000 字符截断） |
| `status` | `VARCHAR NOT NULL` | 执行状态：`ok` / `error` |
| `intent` | `VARCHAR` | 最终意图分类，未产生时为空 |
| `verify_passed` | `BOOLEAN` | 最终校验是否通过 |
| `retry_count` | `INTEGER` | 本轮重试次数 |
| `duration_ms` | `DOUBLE` | 端到端耗时（毫秒，`perf_counter` 计算） |
| `error_type` | `VARCHAR` | 执行异常类型 |
| `error_message` | `VARCHAR` | 执行异常信息（超过 2000 字符截断） |
| `started_at` | `TIMESTAMP NOT NULL` | 请求开始时间 |
| `finished_at` | `TIMESTAMP` | 请求结束时间 |
| `created_at` | `TIMESTAMP` | 记录写入时间 |

### 3.2 `logs.trace_span`（每个节点/工具调用一行）

| 字段 | 类型 | 说明 |
|---|---|---|
| `span_id` | `VARCHAR PRIMARY KEY` | span 唯一 ID（32 位十六进制） |
| `trace_id` | `VARCHAR NOT NULL` | 所属请求 |
| `seq` | `INTEGER NOT NULL` | 本次请求内的顺序号，从 1 开始；查询按它升序排列 |
| `parent_span_id` | `VARCHAR` | 父 span ID；顶层节点为空，工具 span 指向所属节点 |
| `kind` | `VARCHAR NOT NULL` | span 类型：`node` / `tool` |
| `name` | `VARCHAR NOT NULL` | 节点名或工具函数名 |
| `status` | `VARCHAR NOT NULL` | 节点：`ok` / `error`；工具：`ok` / `invalid_arguments` / `timeout` / `error` |
| `started_at` | `TIMESTAMP NOT NULL` | span 开始时间 |
| `finished_at` | `TIMESTAMP` | span 结束时间 |
| `duration_ms` | `DOUBLE` | span 耗时（毫秒） |
| `input_summary` | `VARCHAR` | 输入摘要（JSON 文本）：节点状态摘要或工具脱敏参数 |
| `output_summary` | `VARCHAR` | 输出摘要（JSON 文本）：节点增量摘要 |
| `error_type` | `VARCHAR` | 异常类型 |
| `error_message` | `VARCHAR` | 异常信息（超过 2000 字符截断） |
| `created_at` | `TIMESTAMP` | 记录写入时间 |

建表方式：

- `app.data.db.init_schema(conn)` 会同时创建业务表、`logs.data_load_log`、
  Trace 表与 LLM 用量表；
- 已有的主库无需重新初始化：`persist_trace()` 写入前会自动调用
  `ensure_trace_schema(conn)`，有用量事件时还会调用 `ensure_usage_schema(conn)`
  补建相关表；
- `reset_schema()` 不删除 `logs.trace_run` / `logs.trace_span` / `logs.llm_usage`。

### 3.3 `logs.llm_usage`（每次 LLM 调用一行）

| 字段 | 类型 | 说明 |
|---|---|---|
| `usage_id` | `VARCHAR PRIMARY KEY` | 单次 LLM 调用唯一 ID（32 位十六进制） |
| `trace_id` | `VARCHAR NOT NULL` | 所属请求的 trace_id |
| `seq` | `INTEGER NOT NULL` | 本次请求内第几次 LLM 调用，从 1 开始 |
| `span_id` | `VARCHAR` | 调用发生时所在的节点 span ID，可为空 |
| `node` | `VARCHAR` | 节点名（如 `router` / `compose` / `prepare_turn`），可为空 |
| `model` | `VARCHAR NOT NULL` | 实际模型名（取自 `LLMResponse.model`） |
| `prompt_tokens` | `BIGINT NOT NULL` | 输入 token 数 |
| `completion_tokens` | `BIGINT NOT NULL` | 输出 token 数 |
| `total_tokens` | `BIGINT NOT NULL` | 总 token 数 |
| `cost` | `DOUBLE NOT NULL` | 本次调用费用（元，按记录时单价计算） |
| `latency_ms` | `DOUBLE` | LLM 调用耗时（毫秒） |
| `created_at` | `TIMESTAMP` | 记录写入时间 |

`app/data/db.py` 中的 `USAGE_SCHEMA_SQL` 定义该表，`ensure_usage_schema()` 负责
幂等补建；`trace_id` / `span_id` 与 `logs.trace_run` / `logs.trace_span` 对应，
`seq` 与 span 的 `seq` 一样用于稳定排序。

## 4. 链路模型

一次成功调用（不带重试）通常产生如下节点 span，顺序与图节点一致：

```text
prepare_turn → router → plan → parse_params → retrieve → act → answer → verify
```

- 节点函数通过 `trace_node(name, node_fn)` 包装：
  - 输入摘要来自执行前状态（问题、意图、代码、时间口径、重试/校验状态、
    usage、计划工具列表、集合元素个数等）；
  - 输出摘要来自节点返回的增量（`answer` 只保留长度与 200 字符预览，
    `verify_passed / verify_errors / retry_target` 等小字段完整保留）；
  - 节点内抛出的异常记为 span `status=error` 并写入异常类型与信息，随后原样抛出。
- 重试路径：`verify` 失败后会出现 `prepare_retry` 以及新一轮 `retrieve` 或
  `act → answer → verify` 的节点 span；run 的 `retry_count` 记录最终重试次数。
- 工具调用：任何套了 `@tool_guard` 的工具在 Trace 会话内被调用时，会额外写入
  一条 `kind=tool` 的 span：
  - `parent_span_id` 指向当前正在执行的节点 span（例如 retrieve / act）；
  - `name` 为工具函数名；
  - `status` 复用工具守卫状态（`ok` / `invalid_arguments` / `timeout` / `error`）；
  - `input_summary` 保存 `{"arguments": 脱敏参数, "timeout_seconds": 超时上限}`；
  - 失败时 `error_type` / `error_message` 保存异常类型与截断后的信息。
- 不在 Trace 会话中的工具调用只写 logger 审计日志，不产生 span。

## 5. 摘要、脱敏与截断

Trace 只保存排查所需摘要，控制表体积并避免泄露敏感信息：

| 内容 | 规则 |
|---|---|
| 用户问题 | 最多 2000 字符，超出以 `...` 结尾 |
| 异常信息 | 最多 2000 字符，超出以 `...` 结尾 |
| 节点摘要中单个字符串 | 最多 200 字符 |
| 节点摘要中容器 | 最多保留 10 项、最多展开 2 层；更深层只保留类型与长度 |
| 引用/文档/工具结果集合 | 节点输入摘要只记录元素个数；工具结果等大字段由深度限制压缩 |
| 单条输入/输出摘要 JSON | 上限 4000 字符；超出改存 `{"truncated": true, "preview": "..."}`，仍是合法 JSON |
| 工具参数 | 复用工具守卫的脱敏结果：排除 `db_path`，字符串截断 200 字符，容器限 20 项、3 层 |

不记录：API Key / `.env` 内容、完整 Prompt、公告原文全文、完整工具返回 JSON、
`db_path` 等本机部署细节。LLM 用量表只记录模型名、token 数、费用与耗时，不记录
Prompt 或模型回复正文。

## 6. 故障隔离

- 工具守卫记录 tool span 失败：`record_tool_span()` 内部吞掉异常并返回 None，
  不影响工具返回值和审计日志；
- 审计 logger 写入失败与 Trace 记录互不阻塞（各自独立 `try/except`）；
- Trace 会话退出持久化失败：`app.observe.trace` logger 输出 warning，业务
  返回值或原始异常保持不变；
- LLM 用量记录失败：`record_llm_usage()` 内部吞掉异常并写 warning，不影响
  `invoke_llm()` 返回值；单价配置非法时费用按 0 记录，token 仍正常落库；
- 图节点异常 / 底层图异常：记录到 span 与 run 后原样抛出；
- 流式消费者提前关闭：`GeneratorExit` 视为正常结束，不写 `error_type`，已收集
  的 span 由 `finish()` 收尾为 `ok`；
- 并发 Trace 落库：`persist_trace()` 在进程内加锁串行写入；若持久化仍失败（如
  磁盘异常），只记录 warning，流式输出与业务结果不受影响。

## 7. 查询与排查

### 7.1 命令行

```bash
# 查看最近 20 条 Trace（状态、耗时、是否通过校验、重试次数、thread、问题摘要）
python -m app.observe.trace list

# 指定条数与数据库
python -m app.observe.trace list --limit 10 --db data/research_lens.duckdb

# 查看某次请求的 run 与全部 span（含输入/输出摘要、错误）
python -m app.observe.trace show <trace_id>

# 清理历史 Trace：先演练再删除（删除早于 N 天前的 run / span / LLM 用量）
python -m app.observe.trace cleanup --older-than-days 30 --dry-run
python -m app.observe.trace cleanup --older-than-days 30

# 只保留最新 200 条 Trace
python -m app.observe.trace cleanup --keep-latest 200
```

### 7.2 Python API

```python
from app.observe.trace import load_trace, list_recent_traces

traces = list_recent_traces(limit=20)               # 不创建不存在的数据库文件
detail = load_trace("20261225_101530_9f3a1c2b")      # None 表示未找到
run = detail["run"]
spans = detail["spans"]                              # 按 seq 升序
```

`load_trace` 会把 `input_summary` / `output_summary` 从 JSON 文本还原为 Python
对象；`list_recent_traces` 的 `limit` 必须为正整数。数据库文件或 Trace 表不存在时
两者分别返回 `[]` / `None`，不会创建空库文件。

### 7.3 常用 SQL

```sql
-- 最近失败请求
SELECT trace_id, thread_id, question, error_type, error_message, duration_ms
FROM logs.trace_run
WHERE status = 'error'
ORDER BY started_at DESC
LIMIT 20;

-- 某次请求中最慢的节点 / 工具
SELECT seq, kind, name, status, duration_ms, error_message
FROM logs.trace_span
WHERE trace_id = '<trace_id>'
ORDER BY seq;

-- 工具调用失败分布
SELECT name, status, count(*) AS cnt
FROM logs.trace_span
WHERE kind = 'tool'
GROUP BY name, status
ORDER BY cnt DESC;
```

### 7.4 清理历史 Trace（保留策略）

Trace / span / LLM 用量表默认只追加，不自动清理；需要控制数据库体积时显式调用：

```python
from app.observe.trace import cleanup_traces

result = cleanup_traces(older_than_days=30, dry_run=True)   # 先统计命中数量
result = cleanup_traces(older_than_days=30)                 # 真正删除
result = cleanup_traces(keep_latest=200)                    # 只保留最新 200 条
```

- `older_than_days` 与 `keep_latest` 必须且只能指定一个，均为正整数；
- 时间条件：删除 `started_at < now - older_than_days 天` 的记录；
- 条数条件：按 `started_at DESC, trace_id DESC` 排序，保留最新 N 条，其余删除；
- 删除在单个事务内按 `trace_span → llm_usage → trace_run` 顺序执行，清理后
  不留下被删 run 的孤儿 span / usage；异常时回滚；
- `dry_run=True` 只返回 `matched_runs / matched_spans / matched_usage`，三个
  `deleted_*` 为 0；
- 数据库文件或 `trace_run` 表不存在时返回全 0 结果，不创建新数据库文件；
- 清理只影响 `logs.trace_run` / `logs.trace_span` / `logs.llm_usage`，不影响
  `logs.data_load_log`、业务表与表结构；
- 命令行：`python -m app.observe.trace cleanup --older-than-days 30 [--dry-run]`
  或 `cleanup --keep-latest 200 [--dry-run]`（可用 `--db` 指定数据库）。

## 8. Token / 成本统计

### 8.1 记录链路与归属

- `app.llm.invoke_llm()` / `app.llm.stream_llm()` 成功拿到上游响应（流式在
  全部 chunk 消费、usage 汇总完成后）在返回前调用
  `app.observe.usage.record_llm_usage(model=actual_model, usage=usage,
  latency_ms=latency_ms)`；
- `record_llm_usage()` 只在当前存在 Trace 会话时工作：读取当前 `trace_id` 与
  当前节点 span 的 `span_id` / `node`（如 `router` / `compose` /
  `prepare_turn`），计算费用后追加到 `TraceSession.usage_events`；
- 请求结束时 `persist_trace()` 把 run、spans 与 usage 事件一并写入 DuckDB；
- 上游未返回 usage（三项 token 都为 0）的调用不写行；不在节点 span 内调用时
  `span_id` / `node` 为 NULL。

当前所有模型共用同一组单价；模型名仍会落库，便于后续扩展为按模型差异化定价。

### 8.2 单价配置与费用口径

单价在 `.env` / 环境变量中配置，单位：**元 / 百万 token**：

```dotenv
# 0 表示未配置，cost 记 0
LLM_INPUT_PRICE_PER_1M=0
LLM_OUTPUT_PRICE_PER_1M=0
```

对应 `app/config.py` 的 `llm_input_price_per_1m` / `llm_output_price_per_1m`；
需要时可在 `.env` 填入真实单价（不改 `.env.example` 中的 0 默认值）。

费用公式与精度：

```text
cost = (prompt_tokens * 输入单价 + completion_tokens * 输出单价) / 1_000_000
```

- 单位「元」，单次调用保留 6 位小数；
- 费用在记录时计算并落库，之后修改单价不会回算历史记录；
- 单价为负数、非有限数或非数值时只写 warning 并按 0 记录，不影响 LLM 返回；
- `total_tokens` 优先取上游值，为 0 或缺失时用 `prompt_tokens + completion_tokens`
  兜底；令牌拆分非法字段按 0 处理。

### 8.3 聚合口径

- **单次请求**（`get_trace_usage(trace_id)`）：
  - 汇总该 `trace_id` 全部 `llm_usage` 行的三类 token 与 `cost`；
  - `by_node` / `by_model` 按成本降序、总 token 降序、名称升序排列；
  - 请求存在但没有 LLM 用量（例如在调用 LLM 前失败）时返回全 0 汇总；请求与
    用量都不存在时返回 `None`；
- **最近请求汇总**（`summarize_usage(limit)`）：
  - 以最近 `limit` 条 `logs.trace_run` 为分母（默认 20，含没有 LLM 用量的请求，
    按 0 计入）；
  - `average_cost_per_request = 总成本 / 请求数`（元/次，保留 6 位小数）；
  - `average_cost_per_call = 总成本 / LLM 调用次数`（无调用时为 `None`）；
  - `average_tokens_per_request = 总 token / 请求数`（保留 2 位小数）；
  - `requests_with_usage` 表示其中有至少一条 `llm_usage` 记录的请求数；
  - 数据库文件或表不存在时返回空汇总 / `None` / `[]`，不创建空库文件。

### 8.4 命令行与 Python API

```bash
# 最近 20 条请求的 Token/成本汇总（总量、单次平均成本、按节点/模型）
python -m app.observe.usage summary

# 指定条数与数据库
python -m app.observe.usage summary --limit 10 --db data/research_lens.duckdb

# 单次请求的 Token/成本明细（按节点/模型 + 每次 LLM 调用）
python -m app.observe.usage show <trace_id>
```

```python
from app.observe.usage import (
    calculate_cost,
    get_model_pricing,
    get_trace_usage,
    load_usage_records,
    summarize_usage,
)

pricing = get_model_pricing()                  # 读取 env 单价
cost = calculate_cost(1000, 500)               # 按当前单价计算（元）
records = load_usage_records(trace_id)         # 某请求的 LLM 调用明细（按 seq）
detail = get_trace_usage(trace_id)             # 单次汇总；不存在返回 None
summary = summarize_usage(limit=20)            # 最近 N 条请求的均值统计
```

### 8.5 常用 SQL

```sql
-- 最近 20 条请求的单次成本明细
SELECT
    r.trace_id,
    coalesce(sum(u.prompt_tokens), 0) AS prompt_tokens,
    coalesce(sum(u.completion_tokens), 0) AS completion_tokens,
    coalesce(sum(u.total_tokens), 0) AS total_tokens,
    round(coalesce(sum(u.cost), 0), 6) AS cost
FROM (
    SELECT trace_id
    FROM logs.trace_run
    ORDER BY started_at DESC, trace_id DESC
    LIMIT 20
) r
LEFT JOIN logs.llm_usage u ON u.trace_id = r.trace_id
GROUP BY r.trace_id;

-- 按节点统计最近请求的 token 与费用
SELECT node, count(*) AS llm_calls, sum(total_tokens) AS tokens,
       round(sum(cost), 6) AS cost
FROM logs.llm_usage
GROUP BY node
ORDER BY cost DESC;
```

## 9. 延迟统计（P50 / P95）

### 9.1 数据来源与口径

延迟统计只读查询主库已落库的 Trace 数据，不新增表、不新增埋点：

- **端到端延迟**：`logs.trace_run.duration_ms`（一次请求从入口到结束的总耗时）；
- **节点级延迟**：`logs.trace_span` 中 `kind = 'node'` 的 span 耗时
  （`logs.trace_span.duration_ms`），按节点名分组；工具 span（`kind = 'tool'`）
  不参与节点级统计。

统计口径：

1. **统计窗口**：按 `started_at DESC, trace_id DESC` 取最近 N 条 `logs.trace_run`
   （默认 N=20），与 Trace / 用量查询窗口一致；
2. **端到端样本**：所选请求的 `duration_ms` 中非 bool、有限且 `>= 0` 的值；
   `status` 为 `ok` 或 `error` 的请求都计入，None / 负数 / NaN / Inf 跳过；
3. **节点级样本**：只取上述请求对应 `trace_id` 下 `kind = 'node'` 的 span；
   每次节点执行各算一个样本（重试产生的重复节点分别计入 `count`）；
4. **分位数算法**：与端到端评测 metrics 一致，使用线性插值：
   `rank = (n - 1) * p / 100`，在相邻排序值之间插值，保留 2 位小数；
   单样本时 P50 = P95 = 该值；没有有效样本时为 `None`；
5. **统计字段**：每组返回 `count / average_ms / p50_ms / p95_ms / min_ms / max_ms`；
6. **排序**：`by_node` 按 `p95_ms` 降序、`average_ms` 降序、节点名升序，慢节点
   排在前面；
7. **空数据**：数据库文件或表不存在时返回空结果，不创建空库文件；
   `limit` 必须为正整数（拒绝 bool），否则抛 `ValueError`。

`summarize_latency(limit, db_path=None)` 返回结构：

```python
{
    "request_count": 4,
    "end_to_end": {
        "count": 4,
        "average_ms": 250.0,
        "p50_ms": 250.0,
        "p95_ms": 385.0,
        "min_ms": 100.0,
        "max_ms": 400.0,
    },
    "by_node": [
        {
            "node": "compose",
            "count": 4,
            "average_ms": 70.0,
            "p50_ms": 70.0,
            "p95_ms": 97.0,
            "min_ms": 40.0,
            "max_ms": 100.0,
        },
        # ... 其它节点
    ],
}
```

### 9.2 命令行与 Python API

```bash
# 最近 20 条请求的端到端与节点级延迟（含 P50 / P95）
python -m app.observe.latency summary

# 指定条数与数据库
python -m app.observe.latency summary --limit 10 --db data/research_lens.duckdb
```

```python
from app.observe.latency import percentile, summarize_latency

summary = summarize_latency(limit=20)     # 端到端 + by_node P50/P95
p95 = percentile([100, 200, 300, 400], 95)  # 385.0
```

单次请求各节点 / 工具的耗时可直接用 `python -m app.observe.trace show <trace_id>`
查看；本模块只提供最近 N 条请求的汇总报告。

## 10. 与工具审计日志的关系

- `researchlens.tool_audit` logger：每次工具调用都输出单行 JSON（无论是否开启
  Trace），字段见 [tools.md](tools.md) 第 2.4 节；适合接文件/日志收集系统；
- Trace tool span：只在 Trace 会话开启时写入 DuckDB，除工具本身字段外还通过
  `parent_span_id` 与所属节点、`trace_id` 与整次请求关联，适合链路回溯；
- 两者是同一份工具调用数据的两个出口，都是旁路能力，互不影响工具主流程。

## 11. 测试与验证

```bash
pytest tests/observe/test_trace.py tests/observe/test_trace_stream.py tests/observe/test_trace_cleanup.py tests/observe/test_usage.py tests/observe/test_latency.py -q
pytest tests/tools/test_guard.py tests/agent/test_llm.py tests/agent/test_graph.py -q
pytest -q
```

`tests/observe/test_trace.py` 覆盖：Trace 表结构与 `reset_schema` 保留、会话自动
生成 trace_id/异常状态/文本截断、`trace_node` 摘要与错误、工具守卫四种状态 span
与父子关系、`TracedGraph` 注入/透传/异常/持久化失败隔离、图完整链路与重试链路、
查询 API 与 CLI。

`tests/observe/test_trace_stream.py` 覆盖：`TraceSession` 并发 span/用量 seq 与
父子关系；`TracedGraph.stream / astream / ainvoke` 注入 trace_id、chunk 透传、
结果字段记录、异常、提前关闭、持久化失败隔离；真实 `build_graph` 的
`stream(updates)` 全节点与工具 span；并发流式 Trace 隔离；`TRACE_ENABLED` /
`TRACE_DB_PATH` 配置、`create_app` 接入与真实 `TracedGraph + /chat` SSE 落库。

`tests/observe/test_trace_cleanup.py` 覆盖：按天数与保留最新条数清理（含时间边界
与 trace_id 并列排序）、span/usage 联动删除、dry-run、缺库/缺表不创建文件、
参数校验与事务回滚、CLI cleanup 与参数解析。

`tests/observe/test_usage.py` 覆盖：`logs.llm_usage` 建表与 `reset_schema` 保留、
单价 env 配置与费用公式/精度/非法值、`record_llm_usage` 归属与旁路容错、
`invoke_llm` 自动记录与记忆摘要归因、单次请求按节点/模型聚合、最近 N 条请求的
均值成本与无用量请求分母、缺库/缺表/CLI 行为。

`tests/observe/test_latency.py` 覆盖：线性插值分位数、最近 N 条请求窗口、
端到端与节点级聚合、重试重复节点计数、工具 span 排除、error 请求计入、非法耗时
过滤、缺库/缺表/缺 trace_span、真实 Trace 集成与 CLI。

## 12. 当前边界与可扩展方向

- **看板/日志汇总**：当前未实现，仅提供 Trace/Usage/Latency CLI 与评测报告；
- **工具 / LLM 调用级延迟**：`logs.llm_usage.latency_ms` 已落库，后续需要时
  可扩展调用级 P95 统计；
- **按模型差异化定价**：当前所有模型共用一组 env 单价，模型名已落库，后续可
  扩展为按模型配置单价表或从配置读取映射；
- **批量 / 异步 Trace 写入**：当前 `persist_trace()` 在进程内加锁串行写 DuckDB；
  并发量进一步增大时可评估批量缓冲或独立写线程；
- **多进程共享**：当前 Trace 落本地 DuckDB，多 worker 场景需另行设计共享存储
  或按 worker 分库。
