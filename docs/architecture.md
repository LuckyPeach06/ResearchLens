# 架构

> 当前已落地数据层、RAG、工具层、LangGraph 编排层（含 checkpointer 短期记忆、重试闭环、
> Prompt 模板版本化、会话内记忆压缩、多公司对比与因子/回测工具接入）与多轮对话 demo，端到端评测
>（23 题金标集：诊股/选股/公告/对比各 5 题 + 回测 3 题、LLM Judge、四项核心指标与报告），Trace 记录、工具审计持久化、
> Token/成本统计与 P95 延迟统计（主库 `logs` schema，显式开启），以及 FastAPI 服务
> 骨架、`/chat` SSE 流式接口、请求守卫（校验/限流/超时/重试）、会话管理
> （`/sessions`）与 `/ui` 纯文本聊天页面；看板属于后续阶段计划。编排层细节见
> [agent-orchestration.md](agent-orchestration.md)，可观测细节见
> [observability.md](observability.md)，API 服务见 [api.md](api.md)。

```text
UI / API（已实现 FastAPI 骨架 + /chat SSE + 请求守卫 + /sessions 会话管理 + /ui 聊天页面）
      │
      ▼
LangGraph 工作流（当前已实现）
  START
    → prepare_turn（历史压缩、重置本轮字段、追加 HumanMessage）
    → route_after_prepare_turn
         ├─ 显式长期记忆指令 → direct_reply（固定回复）→ END
         └─ 正常请求 → router（范围/合规 + 意图判定：规则优先 + LLM 兜底）
              ├─ chitchat / out_of_scope / restricted → direct_reply（固定回复）→ END
              └─ 投研意图 → plan（意图 → 工具计划；backtest 按问题动态选因子/回测工具）
    → parse_params（公司/时间/指标/筛选/因子/回测日期 → plan.args）
    → route_after_parse_params
         ├─ 计划包含 retrieve → retrieve（查询改写/子查询拆解 → search_disclosures：dense + BM25 + RRF + Rerank）
         └─ 回测/因子计划 → 跳过 retrieve 直接进入 act
    → act（工具执行：get_financials / calc_metrics / screen_stocks /
           calc_factors / calc_factor_panel / run_factor_backtest）
    → compose（Prompt v9 + LLM 正文 + 代码拼装答案结构；流式上下文存在时 stream_llm 逐块输出正文；回测/因子结果使用摘要，安全边界与长期记忆约束）
    → verify（数字回查 + 引用校验）
         ├─ pass / give_up → END
         └─ retry → prepare_retry → retrieve | act（最多 2 次重试）
      │
      ├── 工具层：财务查询 / 指标计算 / 条件筛选 / 公告检索 / Excel 导出
      │            （统一 tool_guard：参数校验、超时、异常归一、审计）
      │
      └── 数据层：
          DuckDB（行情、财务原始科目、加载日志、Trace/用量表）
          Qdrant（财报/公告 chunks 向量）
          BM25（jieba 分词稀疏检索）
      │
      ▼
端到端评测（已实现）：23 题金标集（含 3 条回测/因子题）/ runner / LLM Judge / 质量·延迟·Token·幻觉率 / 报告
可观测（W9）：Trace、工具审计、Token/成本与 P95 延迟统计已实现（显式开启）；看板计划中
```

## 编排层组成

- **状态**：`app/agent/state.py` 定义 `ResearchState` 与 reducer（`add_messages`、`append_list`、
  `merge_usage`）；节点只返回增量字段。
- **图**：`app/agent/graph.py` 定义 `build_graph()`、`prepare_turn`、`prepare_retry` 与路由纯函数
  （含 `route_after_parse_params` 按计划决定是否跳过检索）；默认接入 `InMemorySaver`，调用方以
  `thread_id` 区分会话。
- **节点**：`app/agent/nodes/` 下包含 `router / planner / params / retrieve / act / compose / verify`；
  `verify` 数字提取、依据匹配与引用校验拆在 `verify_numbers / verify_grounding / verify_citations` 三个模块中。
- **Prompt**：`app/agent/prompts/` 集中管理模板，支持版本注册、默认版本切换与版本 diff。
- **记忆**：`app/agent/memory.py` 实现会话内滚动摘要与混合上下文压缩，
  `app/agent/memory_context.py` 负责 token 预算、确定性截断与历史上下文格式化。

## 节点职责（当前实现）

| 节点 | 职责 | 失败处理 |
|---|---|---|
| `prepare_turn` | 压缩超预算历史、重置本轮临时字段、追加本轮 `HumanMessage` | 摘要失败由 memory 层确定性兜底 |
| `router` | 意图分类：事实 / 对比 / 分析 / 筛选 / 回测；前置拦截合规红线、Prompt 注入与越权请求 | 规则优先；LLM 异常或非法标签回退 `analyze` |
| `plan` | 意图 → 工具计划，选择真实工具名；backtest 按问题动态选 `run_factor_backtest` / `calc_factors` / `calc_factor_panel` | 确定性映射，不调用 LLM |
| `parse_params` | 解析公司、年份/报告期、指标、筛选条件、因子与回测日期并补齐 `plan.args` | 缺失字段保持缺失，由后续工具校验/降级 |
| `retrieve` | 检索前查询改写（规则补全/口语扩展/子查询拆解，可选 LLM 改写与缓存）；混合检索公告/年报，合并多查询结果并派生去重引用；回测/因子计划不包含 retrieve 步骤时由条件边跳过 | 子查询失败降级并告警；空结果不伪造文档，写 `notices` 提示；主查询异常上抛 |
| `act` | 顺序执行计划中的工具步骤，记录 `tool_results`（含因子与回测工具） | 单步失败记 `error` 并继续独立步骤，汇总提示 |
| `compose` | 渲染 Prompt v9、LLM 生成正文、拼装口径/提示/引用/免责声明；存在答案流上下文时用 `stream_llm` 逐块推送正文草稿（每次先 reset）；Prompt 注入长期记忆（仅作偏好/上下文，不作数字证据）；回测/因子结果向 LLM 提供精简摘要，Prompt 声明数据与指令安全边界 | LLM 异常向上抛出；正文与引用由最终 `answer` 及 verify 约束 |
| `verify` | 数字回查 + 引用校验，写入校验结果与重试目标 | 不通过按 `retry_target` 重试，最多 2 次 |

详细字段读写关系、Prompt 版本化、记忆压缩与演示脚本见 [agent-orchestration.md](agent-orchestration.md)。

## 数据模型（DuckDB）

- `stock(code, name, industry, list_date, total_shares)`
- `price_daily(code, trade_date, open, high, low, close, volume, amount)`
- `index_daily(index_code, trade_date, open, high, low, close, volume, amount)` — 基准指数日线（如沪深300 `000300`）
- `financial_report(code, period, revenue, net_profit, total_assets, total_liabilities, equity, minority_interest, operating_cash_flow, gross_profit, total_shares, income_missing, balance_missing)`
- `logs.data_load_log(...)` — 数据加载运行日志；字段、状态、重试机制见 [data-load-log.md](data-load-log.md)
- `logs.trace_run(...)` — Agent 请求运行摘要（问题、thread_id、状态、耗时、校验/重试、异常）
- `logs.trace_span(...)` — 请求内节点/工具 span（顺序号、父子关系、状态、耗时、JSON 摘要、异常）
- `logs.llm_usage(...)` — 请求内每次 LLM 调用明细（trace_id、节点、模型、prompt/completion/total token、费用、耗时）
- Trace / 用量表由 `init_schema` 创建，旧主库在首次持久化时也会自动补建；`reset_schema` 保留 logs schema 数据。延迟统计不落新表，直接读取 `trace_run.duration_ms` 与 `trace_span.duration_ms`。字段、费用口径与查询见 [observability.md](observability.md)

### 应用状态 SQLite（`data/app_state.db`）

`app/storage/app_db.py` 使用标准库 `sqlite3` 保存本地账号与会话状态，启动时由
`init_app_schema()` 幂等建表：

- `users(user_id, username, password_hash, created_at, is_admin)` — 本地用户；
- `auth_tokens(token_hash, user_id, created_at, expires_at)` — 登录令牌哈希；
- `sessions(session_id, user_id, title, last_question, turn_count, created_at, updated_at, state_json)` — 会话元数据与多轮上下文快照；
- `user_memories(memory_id, user_id, kind, memory_key, content, code, company_name, period, question, citations_json, trace_id, session_id, created_at, updated_at, expires_at)` — 跨会话长期记忆（见 [memory.md](memory.md)）。

指标不落物理表，由工具层 `calc_metrics` / `screen_stocks` 从原始表实时计算。

## 工具接口

```python
get_financials(code: str, periods: int = 4) -> dict
calc_metrics(code: str, metrics: list[str], period: str) -> dict
screen_stocks(filters: list[dict], limit: int = 20, *, period: str | None = None) -> list[dict]
search_disclosures(query: str, code: str | None = None, year: int | None = None, top_k: int = 5) -> list[dict]
export_excel(data: list[dict] | dict, filename: str, *, output_dir: str | Path | None = None) -> str
calc_factors(code: str, as_of: str | None = None, factors: list[str] | None = None, *, report_lag_days: int = 0, db_path=None) -> dict
calc_factor_panel(as_of: str | None = None, factors: list[str] | None = None, codes: list[str] | None = None, *, report_lag_days: int = 0, db_path=None) -> dict
run_factor_backtest(factor: str = "momentum", top_n: int = 3, start_date=None, end_date=None, *,
                    codes=None, transaction_cost: float = 0.001, report_lag_days: int = 90,
                    benchmark_index: str | None = "000300", risk_free_rate: float = 0.0, db_path=None) -> dict
```

所有已实现工具均由 `app/tools/guard.py` 的 `tool_guard` 统一包装，提供参数绑定校验、超时兜底、
异常归一和审计日志；在 Trace 会话内还会额外记录 `kind=tool` 的 span，挂到当前节点 span 下。
因子与回测工具已接入 Agent planner/act，支持聊天中的因子查询与回测问答（MCP 适配层暂未注册）。
工具参数、口径、返回结构、导出格式和测试说明见 [docs/tools.md](tools.md)，Trace 机制见
[observability.md](observability.md)。

## 当前实现与计划边界

| 能力 | 状态 |
|---|---|
| 数据层、年报 PDF 接入、混合 RAG、工具层 | 已实现 |
| 查询改写（规则改写、指代/简称补全、复合问题拆子查询、可选 LLM 改写、进程内缓存与对比评测） | 已实现；见 `docs/rag-optimization.md` 3.5 |
| LangGraph 节点链路、checkpointer、重试闭环、Prompt 版本化、会话内记忆压缩 | 已实现 |
| 跨会话长期记忆（用户偏好 + 历史分析摘要、显式记住/忘记指令、自动分析记忆、compose:v9 注入、`/memory` 管理 API） | 已实现；见 `docs/memory.md` |
| 多轮对话演示 `scripts/demo/demo_chat.py` | 已实现 |
| 端到端评测（金标集、runner、LLM Judge、四项指标与报告） | 已实现；说明见 `app/eval/e2e/README.md`，报告见 `app/eval/e2e/reports/report.md` |
| 多公司对比（按公司展开工具步骤、检索循环合并、compose:v4 对比差值） | 已实现 |
| Trace 记录与工具审计持久化（W9，RL-061） | 已实现；`build_graph(trace_enabled=True)` 显式开启，见 `docs/observability.md` |
| LLM Token/成本统计（W9，RL-062） | 已实现；`logs.llm_usage` 按请求/节点统计 token 与费用，`python -m app.observe.usage summary/show` 查询 |
| P95 延迟统计（W9，RL-063） | 已实现；基于 `logs.trace_run` / `logs.trace_span` 只读聚合端到端与节点级 P50/P95，`python -m app.observe.latency summary` 查询 |
| 看板（W9，RL-064） | 延后到 W10 页面阶段；见私有 BACKLOG EXT-007 |
| FastAPI 服务骨架（W10，RL-065） | 已实现；`create_app()` 工厂、配置加载、`/health` 与 `/`，`uvicorn app.main:app` 或 `python -m app.main` 启动，见 `docs/api.md` |
| `/chat` SSE 流式接口（W10，RL-066） | 已实现；`start / progress / reset / delta / answer / done / error` 事件（逐字正文草稿 + 最终 Markdown）+ 心跳/断连/超时，见 `docs/api.md` |
| 请求校验/限流/超时/重试守卫（W10，RL-067） | 已实现；Content-Type/请求体大小校验、按 IP 内存滑动窗口限流、SSE 首次进度前重试，见 `docs/api.md` |
| 会话管理（W10，RL-068） | 已实现；`app/api/sessions.py` 提供 `/sessions` 创建 / 列表 / 详情 / 删除，会话 ID 即 `thread_id`，默认 24h 空闲过期与 1000 上限 LRU 淘汰，删除 / 过期 / 淘汰联动清理 checkpointer，见 `docs/api.md` |
| 简单 UI（W10，RL-069） | 已实现；`app/api/ui.py` 与 `app/api/static/` 提供 `/ui` 纯文本聊天页面（首页态 + 工作台态、会话分组列表、研究过程、引用与校验展示、错误提示与停止生成），无外部 CDN 依赖，见 `docs/api.md` |
| 因子计算、因子回测与绩效指标（收益/回撤/Sharpe、沪深300基准对比）、Agent 因子/回测问答 | 已实现；工具层 `app/tools/factors.py`、`app/tools/backtest.py`，Agent 回测计划跳过公告检索；见 `docs/tools.md` 与 `docs/agent-orchestration.md` |
| 工具依赖级联跳过、多年度趋势展开、长期记忆前端管理页 | 后续扩展 |
