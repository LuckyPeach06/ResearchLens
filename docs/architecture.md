# 系统架构

ResearchLens 是面向 A 股投研分析的 LangGraph Agent 服务：底层整合 DuckDB 结构化数据与年报/公告混合检索，中层封装可审计的投研工具，上层通过 LangGraph 编排多轮问答、趋势分析与因子回测，并暴露 FastAPI SSE 服务与 `/ui` 聊天页面。

相关文档：
- 编排与 Prompt 细节：[agent-orchestration.md](agent-orchestration.md)
- 工具口径与接口：[tools.md](tools.md)
- 数据与 RAG 操作：[data-rag-operations.md](data-rag-operations.md)
- 长期记忆：[memory.md](memory.md)
- 可观测性：[observability.md](observability.md)
- API 服务：[api.md](api.md)
- 最终评测报告：[../app/eval/final_report.md](../app/eval/final_report.md)

## 1. 当前数据规模

| 项目 | 规模 |
|---|---:|
| 股票池 | 20 家 A 股公司（含中国铝业 `601600`） |
| 行情 `price_daily` | 33,705 行，2020-01-02 ~ 2026-12-25 |
| 财务 `financial_report` | 540 行，27 期/家，2020-03-31 ~ 2026-09-30 |
| 指数 `index_daily` | 1,693 行（沪深300 `000300`），2020-01-02 ~ 2026-12-25 |
| 年报 PDF | 120 份（20 家 × 2020~2025），约 613MB |
| Chunks | 120 个 JSONL，41,546 chunks，约 132MB |
| Qdrant 向量 | 41,546 points（1024 维 Cosine） |
| 应用状态 SQLite | `data/app_state.db`（用户 / 令牌 / 会话 / 长期记忆） |

## 2. 分层架构

```text
用户与接入层
  Web /ui（登录注册、首页/工作台、SSE 逐字输出、引用原文预览/PDF 下载）
  REST / OpenAPI 客户端（/docs）
  可选 MCP stdio 适配层（仅 get_financials / calc_metrics）
        │
        ▼
FastAPI 服务层（app/main.py、app/api/*）
  请求守卫与鉴权（Content-Type/大小校验、IP 滑窗限流、超时/重试、Cookie 会话、PBKDF2）
  /chat SSE（start / progress / reset / delta / answer / done / error；后台 worker、心跳、断连）
  /auth、/admin/users、/sessions、/memory、/reports、/ui、/health
        │
        ▼
LangGraph Agent 编排层（app/agent）
  START → prepare_turn → route_after_prepare_turn
       ├─ 显式长期记忆指令 → direct_reply → END
       └─ router（规则优先 + LLM 兜底；范围/合规拦截 → direct_reply → END）
            → plan → parse_params → route_after_parse_params
            ├─ 计划含 retrieve → retrieve
            └─ 无 retrieve（选股 / 回测 / 因子等）→ 直接 act
            → act → compose → verify
                 ├─ 通过 / 达到重试上限 → END
                 └─ 失败 → prepare_retry → retrieve（引用错）/ act（数字错），最多 2 次
        │
        ├── 工具层 app/tools：get_financials / calc_metrics / calc_metrics_series /
        │                    screen_stocks / search_disclosures / calc_factors /
        │                    calc_factor_panel / run_factor_backtest / export_excel
        ├── 检索层 app/rag：Query Transform + BM25 + Qdrant Dense + RRF + Rerank
        └── 数据层：DuckDB / SQLite / PDF + chunks JSONL / Qdrant
        │
        ▼
评测与可观测：40 题端到端评测（runner / Judge / metrics）、检索与查询改写评测、
              Trace（logs.trace_run / trace_span）、Token/成本、P50/P95 延迟
```

## 3. Agent 编排层

- **状态**：`app/agent/state.py` 定义 `ResearchState` 与 reducer（`add_messages`、`append_list`、`merge_usage`）；节点只返回增量字段。
- **图**：`app/agent/graph.py` 定义 `build_graph()`、`prepare_turn`、`prepare_retry` 与条件路由纯函数；默认接入 `InMemorySaver`，以 `thread_id` 区分会话。
- **节点目录**：`app/agent/nodes/` 包含 `router / planner / params / retrieve / act / compose / verify / direct_reply`；`verify` 的数字提取、依据匹配与引用校验拆在 `verify_numbers / verify_grounding / verify_citations`。
- **Prompt 注册表**：`app/agent/prompts/` 管理模板版本、默认版本和 diff；当前默认 `compose:v11`（保留 `compose:v1~v10`）、`router:v2`、`memory_summary:v1`。
- **记忆**：
  - 会话内：`memory.py` / `memory_context.py` 做滚动摘要、最近轮保留与 token 预算硬截断；`InMemorySaver` 保存 thread 状态，SQLite `sessions.state_json` 保存会话上下文快照用于重启恢复；
  - 跨会话：`long_term_memory.py` + `memory_store.py` 保存用户偏好与分析摘要到 `user_memories`，只作 compose 上下文，不作为数字/引用证据。
- **流式**：`streaming.py` 用 `AnswerStream` + `ContextVar` 捕获 `reset` / `delta`，compose 在流式上下文下调用 `stream_llm` 逐块输出正文草稿，最终 `answer` 仍由代码拼装。

### 节点职责

| 节点 | 职责 | 失败处理 |
|---|---|---|
| `prepare_turn` | 压缩超预算历史、重置本轮临时字段、追加本轮 `HumanMessage` | 摘要失败由 memory 层确定性兜底 |
| `route_after_prepare_turn` | 存在 `memory_command_reply` 时跳过 router 直达固定回复 | 纯路由函数 |
| `router` | 意图分类（fact/compare/analyze/screen/backtest）与范围/合规前置拦截 | 规则优先；LLM 异常或非法标签回退 `analyze` |
| `plan` | 意图→工具计划；选股为 `screen_stocks → compose`；趋势问题为 `retrieve → calc_metrics_series → compose`；回测按问题动态选 `run_factor_backtest` / `calc_factors` / `calc_factor_panel` | 确定性映射，不调用 LLM |
| `parse_params` | 解析公司/时间口径（显式年份/区间/近 N 年/上市以来/默认近 3 年）/指标/筛选/因子/回测日期；补 `plan.args`；多公司展开；追问沿用 `state.codes` | 缺失字段保持缺失，由工具校验/降级 |
| `retrieve` | 查询改写；单年/多年度/多公司混合检索；多年度按年升序 Top3、每年保底 1 条后剩余名额按 rerank 分数全局选择、总量≤8、调用预算≤12；低分过滤、notices、query_rewrite 元信息 | 子查询失败降级告警；空结果不伪造文档；主查询异常上抛 |
| `act` | 顺序执行计划工具，记录 `tool_results` | 单步失败记 `error` 并继续；汇总 notices |
| `compose` | 渲染默认 `compose:v11`、LLM/流式生成正文、拼装口径/提示/引用/免责声明；工具结果按体积摘要 | LLM 异常上抛；最终 answer 受 verify 约束 |
| `verify` | 数字回查（屏蔽日期/年份区间/表格年份/引用等）+ 引用校验 | 失败按 `retry_target` 重试，最多 2 次 |
| `direct_reply` | 长期记忆指令、寒暄/非投研/合规限制的固定回复 | 不检索、不调工具、不校验 |

## 4. 工具层

| 工具 | 作用 | 超时 |
|---|---|---:|
| `get_financials` | 查询单只股票最近 N 期财务原始科目 | 10s |
| `calc_metrics` | 计算单只股票单期 ROE/毛利率/同比/PE/PB | 10s |
| `calc_metrics_series` | 按多报告期计算指标序列、变化、方向、均值、高低点、CAGR（缺失不补 0） | 30s |
| `screen_stocks` | 按财务/估值条件筛选股票 | 10s |
| `search_disclosures` | 公告/年报混合检索（Qdrant + BM25 + RRF + Rerank） | 90s |
| `calc_factors` | 单股动量/价值/质量因子 | 10s |
| `calc_factor_panel` | 横截面因子与排名 | 10s |
| `run_factor_backtest` | 月度调仓因子回测、交易成本、沪深300基准 | 30s |
| `export_excel` | 导出结果为 Excel | 30s |

所有工具由 `app/tools/guard.py` 的 `tool_guard` 包装：参数绑定校验、超时、异常归一、审计日志（`researchlens.tool_audit`）与 Trace 工具 span。详细口径见 [tools.md](tools.md)。

## 5. 检索层（RAG）

- **切块与索引**：PDF 按页抽取 → 结构感知父子切块 → Chunk Header（公司/代码/年份/章节）拼入 `index_text` → `data/chunks/*.jsonl` → Embedding → Qdrant。
- **召回**：Dense（`text-embedding-v4`，1024 维，按 `code` / `report_year` payload 过滤）+ BM25（jieba 金融词典，进程级缓存）；
- **融合与重排**：RRF 融合与 DashScope text-rerank，低分过滤（`<0.10`）；
- **查询改写**：规则补全、口语术语扩展、多子查询拆解、可选 LLM 防漂移改写、LRU+TTL 缓存；清晰问题不改写；
- **多年度/多公司**：多年度按年循环召回，保持年份升序、每年 Top3、每年保底 1 条后剩余名额按 rerank 分数全局选择、总上限 8，空年份写 notices；多公司循环合并并按身份去重；多年度不展开子查询。

## 6. 数据模型与存储

### 6.1 DuckDB（`data/research_lens.duckdb`）

- `stock(code, name, industry, list_date, total_shares)`
- `price_daily(code, trade_date, open, high, low, close, volume, amount)`
- `index_daily(index_code, trade_date, open, high, low, close, volume, amount)`
- `financial_report(code, period, revenue, net_profit, total_assets, total_liabilities, equity, minority_interest, operating_cash_flow, gross_profit, total_shares, income_missing, balance_missing)`
- `logs.data_load_log`：数据加载批次、状态、耗时与告警
- `logs.trace_run / logs.trace_span`：请求与节点/工具 span（状态、耗时、摘要）
- `logs.llm_usage`：每次 LLM 调用的模型、token、费用与耗时

指标不落物理表，由 `calc_metrics` / `calc_metrics_series` / `screen_stocks` 从原始表实时计算。

### 6.2 SQLite（`data/app_state.db`）

- `users`：本地账号（PBKDF2 密码哈希、管理员标记）
- `auth_tokens`：登录令牌 SHA-256 哈希与过期时间
- `sessions`：会话元数据、`state_json` 多轮上下文快照
- `user_memories`：跨会话偏好与分析摘要（按 `user_id` 隔离、TTL、条数上限、脱敏）

### 6.3 文件与向量

- `data/pdfs/`：年报 PDF 与 sidecar 元数据（doc_id/code/company_name/report_year/title/页码等）
- `data/chunks/`：带 Chunk Header 与页码的 JSONL
- Qdrant `research_lens_docs`：41,546 points，payload 含 `doc_id/code/company_name/report_year/page/section/text/index_text`

## 7. 服务层与前端

- **FastAPI**：`create_app()` 工厂、配置加载、路由挂载与依赖注入；默认 `build_graph(trace_enabled=config.trace_enabled, ...)`；
- **SSE `/chat`**：后台 worker 执行 `graph.stream`，转发 `progress`、`reset`、`delta`；最终 `answer` 来自图的完整状态，`done` 结束；支持心跳、断连、超时、停止与首包前重试；
- **鉴权与用户**：`/auth/register|login|logout|me`，Cookie `rl_session`；首个注册用户为管理员；`/admin/users` 增删改查；
- **会话**：`/sessions` 创建/列表/详情/删除，用户隔离，删除/过期清理 checkpointer thread；
- **长期记忆**：`/memory` 列表/新增偏好/删除/清空；
- **报告原文**：`/reports/{doc_id}/pages/{page}` 文本、`.../image` 页面图像、`/file` 预览、`/download` 下载；
- **`/ui`**：本地静态页面（无外部 CDN），包含登录/注册、首页、工作台、会话列表、研究过程、Markdown 答案、引用角标、参考文献卡片与原文弹窗。

## 8. 评测与可观测

- **端到端 40 题**：诊股 14 / 选股 8 / 公告 7 / 对比 8 / 回测 3；runner 支持多轮同 thread；LLM Judge（正确性 50% + 完整性 30% + 引用 20%，含 `expected_periods` 与 `turns_context`）；metrics 输出质量/延迟/Token/幻觉率与 `by_category` 辅助统计；
- **检索评测**：全库开放检索压力测试（dense / BM25 / hybrid / rerank 的 Top1/Top3/MRR 与父块覆盖）；运行口径检索评测（`parse_params → retrieve`，28 条，解析正确率、单年 Top1/Top3/MRR、多年度/多公司覆盖）；查询改写 baseline / rewritten / merged 对比；
- **最终结果**：40/40 合格，平均加权总分 96.90，幻觉率 0%，详见 [../app/eval/final_report.md](../app/eval/final_report.md)；
- **可观测**：Trace、工具审计、Token/成本、P50/P95 延迟 CLI 与日志查询；看板/前端可视化尚未实现。

## 9. 当前边界

- 单进程本地部署：SQLite + 本地 DuckDB + Qdrant Cloud；多 worker/分布式共享、Redis 限流、分布式会话/记忆尚未实现；
- 工具步骤之间按相互独立调用处理，暂无依赖级联跳过；
- MCP 适配层仅注册 `get_financials`、`calc_metrics`；其余工具仅进程内可用；
- 可观测性看板/前端管理页面（用户管理、记忆管理）暂无独立页面，管理通过 API 使用；
- 检索评测：全库压测集仍为 10 条清晰查询；运行口径评测集已覆盖 28 条（20 家公司、2020~2025 年、多年度、多公司与模糊问法），简称公司解析和多年度个别年份漏检待优化。
