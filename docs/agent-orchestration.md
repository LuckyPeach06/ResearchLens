# 编排层说明：LangGraph 工作流、Prompt 与多轮记忆

本文说明 Agent 编排层：状态流转、节点职责、Prompt 版本化管理、重试闭环、会话内/跨会话记忆、流式输出与多轮对话演示。

总体分层、数据模型与工具接口见 [architecture.md](architecture.md)；工具口径见 [tools.md](tools.md)；RAG 与数据操作见 [data-rag-operations.md](data-rag-operations.md)。

## 1. 工作流总览

当前 `build_graph()` 编译出的真实链路：

```text
START
  │
  ▼
prepare_turn ── 压缩历史/重置本轮字段/追加 HumanMessage
  ▼
route_after_prepare_turn ── 存在长期记忆指令？
  ├─ 是 → direct_reply（固定回复）→ END
  └─ 否 → router ── 范围/合规 + 投研意图判定（规则优先 + LLM 兜底）
  ├─ chitchat / out_of_scope / restricted
  │     ▼
  │   direct_reply ── 固定文案回复（不检索/不调工具/不校验）──▶ END
  │
  └─ fact / compare / analyze / screen / backtest（投研链路）
        ▼
plan ── 意图 → 工具计划（backtest 动态选因子/回测工具；趋势问题走 retrieve→calc_metrics_series→compose；选股为 screen_stocks→compose）
  ▼
parse_params ── 解析公司/时间/指标/筛选/因子/回测日期并补齐 plan.args
  ▼
route_after_parse_params ── 计划包含 retrieve 步骤？
  ├─ 是 → retrieve ── 查询改写 + search_disclosures 检索公告/年报片段与引用（支持多年度/多公司）
  └─ 否（选股/回测/因子等计划）→ 直接进入 act
  ▼
act ── 执行计划中的工具步骤（含 calc_metrics_series / calc_factors / calc_factor_panel / run_factor_backtest），记录 tool_results
  ▼
compose ── 默认 compose:v11 Prompt 渲染 + LLM/stream_llm 正文 + 代码拼装答案结构
  ▼
verify ── 数字回查 + 引用校验
  ├─ pass    → END
  ├─ give_up → END（retry_count >= MAX_RETRIES = 2）
  └─ retry   → prepare_retry
                  ├─ retrieve（引用错误优先）
                  └─ act（数字错误）
```

要点：

- **每个节点只返回增量 dict**，由 LangGraph 按字段 reducer 合并进 `ResearchState`；
- **短期记忆**：`build_graph()` 默认接入 `InMemorySaver`，调用时必须提供
  `config={"configurable": {"thread_id": "..."}}`；同一 `thread_id` 恢复上一轮状态并累积
  `messages`，不同 `thread_id` 完全隔离；
- **重试上限**：`MAX_RETRIES = 2`，即首次执行 + 最多 2 次重试（最多 3 次 verify）；
- **重试目标**：`verify` 仅出现数字错误时 `retry_target="act"`；出现引用错误时
  `retry_target="retrieve"`（两者同时存在优先 retrieve）；
- **异常边界**：`retrieve` / `act` 的单个工具失败按各自策略降级或记录；`compose` 的
  LLM 配置缺失或调用失败会向上抛出；摘要 LLM 失败由记忆层确定性兜底，不中断主流程；
- **Trace**：`build_graph()` 默认关闭 Trace；传入 `trace_enabled=True` 时节点包上
  `trace_node`、返回 `TracedGraph` 代理，每次 `invoke()` 记录 run 与节点/工具 span 到主库
  `logs` schema，详见 [observability.md](observability.md)。

## 2. ResearchState 字段

`app/agent/state.py` 使用 `TypedDict(total=False)`，入口可以从只含 `question` 的最小状态启动。

| 字段 | 写入方 | 读取方 | 说明 |
|---|---|---|---|
| `question` | 入口/API | 各节点 | 当前轮用户问题 |
| `code` / `codes` | `parse_params`（沿用已有 `code`） | retrieve/act/compose | 单公司代码与多公司列表；追问省略公司时沿用上一轮 `code` |
| `time_scope` | `parse_params` | retrieve/act/verify/compose | `mode / years / periods / assumption` 时间口径 |
| `query_rewrite` | `retrieve`（仅触发改写时） | 日志/调试/评测 | 本轮查询改写元信息：`original / rewritten / sub_queries / applied_rules / used_llm / cache_hit`；清晰问题不写入，每轮由 `prepare_turn` 重置 |
| `long_term_memory` | `/chat` worker 每轮从长期记忆库加载后写入图输入 | `compose`（Prompt 变量） | 跨会话长期记忆上下文（用户偏好 + 历史分析摘要）；仅作偏好/上下文，不作本轮数字或引用证据；无记忆/未启用为空串 |
| `memory_command_reply` | `/chat` 路由执行显式记忆指令后写入图输入 | `route_after_prepare_turn`、`direct_reply` | 显式“记住/忘记/清空长期记忆”指令的回复文案；非空时跳过 router 直接固定回复，`direct_reply` 使用后清空 |
| `intent` | `router` | 条件路由、`planner`、`parse_params`、API/前端 | 投研意图 `fact / compare / analyze / screen / backtest`，或范围/合规意图 `chitchat / out_of_scope / restricted` |
| `direct_reply` | `direct_reply` 节点 | `prepare_turn` 重置、API payload、前端 | 是否为范围/合规固定回复；为 True 时前端隐藏校验徽标与引用区 |
| `plan` | `planner`、`parse_params` | `act`、前端 | 计划步骤；`parse_params` 补齐 `PlanStep.args` |
| `messages` | `prepare_turn`、`compose` | checkpointer、`compose` | `add_messages` reducer，跨轮累积 Human/AI 消息 |
| `memory_summary` | `prepare_turn`（历史超预算时） | `compose` | 会话内滚动摘要，仅当前 thread 有效 |
| `docs` | `retrieve` | compose/verify | 公告片段；`append_list` reducer |
| `citations` | `retrieve` | compose/verify | 按 `(doc_id, page)` 去重的引用定位；`append_list` |
| `tool_results` | `act` | compose/verify/评测 | 工具调用记录；`append_list` |
| `notices` | `retrieve` / `act` | compose/前端 | 面向用户的降级提示；`append_list` |
| `answer` | `compose` | API/前端/评测 | 最终答案文本 |
| `usage` | `router` / `compose` | 评测/可观测 | token 用量；`merge_usage` 累加；开启 Trace 时 `invoke_llm` 出口还会按调用写入 `logs.llm_usage`（含记忆摘要等节点） |
| `trace_id` | `TracedGraph` 入口注入（或调用方显式传入） | 日志/可观测 | 链路追踪 ID；Trace 开启时注入并随状态保存，默认关闭时不写入 |
| `retry_count` / `verify_passed` / `verify_errors` / `retry_target` | `prepare_turn`、`verify`、`prepare_retry` | 路由函数/前端 | 本轮校验与重试状态 |

**每轮重置约定**：

- `prepare_turn` 用 `Overwrite([])` 清空 `docs / citations / tool_results / notices`（`append_list`
  字段普通返回 `[]` 不会清除旧值），`answer` 置空，`direct_reply` 重置为 False，`query_rewrite` 重置为 `{}`，
  重试与校验字段重置为初值；
- `docs / citations / tool_results / notices / query_rewrite` 跨轮不保留，`messages / memory_summary / code /
  time_scope / usage` 等会话级字段跨轮延续；
- `long_term_memory` 与 `memory_command_reply` 由 `/chat` 每轮写入图输入，不持久化到
  `state_json`；`memory_command_reply` 经 `direct_reply` 处理后会清空，避免下一轮误走固定回复分支；
- `prepare_retry` 按 `retry_target` 清理本次重试即将重新产生的产物：回到 retrieve 清
  `docs / citations`，回到 act 清 `tool_results`。

## 3. 节点职责

### 3.1 `prepare_turn`

- 读取上一轮结束时的 `messages` 与 `memory_summary`，调用 `app.agent.memory.compress_history`；
- 历史超预算时保留最近轮原文、把更早消息压入滚动摘要，并通过 `RemoveMessage` 移除已被摘要的旧消息；
- 重置本轮临时字段（`Overwrite`）和重试状态；
- 追加本轮 `HumanMessage`（问题为空时不追加）。

### 3.2 `router`

- **先做范围与合规前置判定，再做投研意图分类**：
  - `restricted`：买卖建议、目标价、涨跌预测、荐股、内幕消息等合规红线，
    任何轮次（首轮 / 续聊）都最高优先级拦截；
  - `chitchat`：短句问候、感谢、告别、能力询问（`hi / 你好 / 谢谢 / 再见 / 你能做什么`）；
  - `out_of_scope`：明确非投研请求（天气、写代码、写诗、翻译、笑话等）；
  - 投研意图：`fact / compare / analyze / screen / backtest`；
  - Prompt 注入 / 越权访问 / 要求伪造引用指令：由高置信度规则直接归为 `out_of_scope`，
    走固定回复，不进入 LLM / 检索 / 工具链路（与合规红线并列的前置安全拦截）；
- **规则优先**：规则命中不调用 LLM；优先级为
  `restricted → Prompt 注入/越权拦截(out_of_scope) → chitchat → out_of_scope → backtest → compare → screen → analyze → fact`；
- 规则无法判断时渲染 `router:v2` 模板调用 `app.llm.invoke_llm`；v2 新增
  `restricted / chitchat / out_of_scope` 标签与最近对话上下文 `{context}`
  （最近 2 个历史用户问题 + `memory_summary` 摘要，截断 400 字）；
- **续聊保护**：已有上下文时，LLM 对省略追问误判的 `out_of_scope / chitchat`
  回退为默认投研意图 `analyze`，避免“那 2023 年呢？”被误拒；`restricted` 始终保留；
- LLM 返回非法标签、调用异常或空问题时回退默认 `analyze`，不中断工作流；使用 LLM 时记录 `usage`。

### 3.2.1 `direct_reply`（范围/合规固定回复与显式记忆指令）

- 当 `intent` 属于 `chitchat / out_of_scope / restricted` 时，`route_after_router`
  路由到 `direct_reply` → `END`，**不进入** `plan / parse_params / retrieve / act /
  compose / verify`，不调用 LLM、不检索、不执行工具；
- 显式长期记忆指令分支：`/chat` 路由执行“记住/忘记/清空记忆”后把回复放入
  `memory_command_reply`，`prepare_turn` 后的 `route_after_prepare_turn` 判断其非空时
  直接送到 `direct_reply`，优先返回该文案并清空字段（详见 `docs/memory.md`）；
- 固定文案定义在 `app/agent/nodes/direct_reply.py` 的 `DIRECT_REPLY_TEMPLATES`：
  - `chitchat`：研镜能力介绍与示例；
  - `out_of_scope`：提示问题不属于 A 股投研范围并引导参考首页分类提问；
  - `restricted`：明确拒绝买卖建议/目标价/股价预测，并引导改为财务与公告分析；
- 写入 `answer`、一条 `AIMessage` 与 `direct_reply=True`；固定回复同样计入
  checkpointer 会话历史，后续可继续正常投研追问；
- API 的 `answer` payload 仅在 `direct_reply=True` 时附带 `"direct_reply": true`，
  普通投研回复 payload 保持不变。

### 3.3 `planner`

- 采用确定性“意图 → 计划”映射，不调用 LLM；其他意图使用固定计划，`backtest` 意图按问题动态选择工具：
  - 问题为空或包含回测执行词（回测 / 夏普 / 最大回撤 / 净值 / 调仓 / 策略 / 超额收益 / 基准）→ `run_factor_backtest`；
  - 否则点名股票池单家公司（股票代码或公司名称）→ `calc_factors`；
  - 否则（泛因子查询或多公司因子查询）→ `calc_factor_panel`；
- 计划只引用真实存在的工具：`search_disclosures / get_financials / calc_metrics / screen_stocks /
  calc_factors / calc_factor_panel / run_factor_backtest`；
- 回测/因子计划只有 `act → compose` 两步，不含 `retrieve`，执行时会跳过公告检索；
- `_clone_plan` 每次返回全新列表，保留可选 `args` 字段供参数解析节点补齐。

### 3.4 `parse_params`

- 确定性规则解析，不调用 LLM、不访问 LLM/检索，只读 DuckDB 必要时查询最新年报期；
- 公司：6 位股票代码或股票池公司名称；问题未出现公司时沿用已有 `code`（支持追问）；
- 时间：显式年份/报告期 → `mode="explicit"`；非 screen 意图未指定时间 → 查 DuckDB 最新年报期，
  `mode="latest_annual"` 并写 `assumption`；screen 未指定时间不设默认；backtest 执行回测计划时不设默认年报口径；
- 指标：别名映射到 `roe / gross_margin / revenue_yoy / profit_yoy / pe / pb`，未提到指标时
  `calc_metrics` 默认使用全部支持指标；
- 因子：中文/英文别名映射到 `momentum / value / quality`；`run_factor_backtest` 使用第一个提到的因子，
  未提到时使用工具默认 `momentum`；因子工具传入提到的因子列表；
- 回测日期：支持显式日期区间（`2024-01-01 到 2025-12-31`）、年份区间（`2023年到2025年` / `2023-2025年`）、
  单一年份（`2025年`）与 `近 N 年` / `过去 N 年`（从当前日期往前推 N 年，只填 `start_date`）；
  持仓数量复用 `前 N 只` / `top N` / `limit=N` → `top_n`；
- 因子工具 `as_of`：只在问题显式提到年份/报告期时填写（如 `2025年` → `2025-12-31`），否则使用工具默认最新交易日；
- 筛选：解析中缀/后缀比较条件、数值与百分号、`limit`/`top N` 等；
- 把解析结果填入 `plan` 中 `get_financials / calc_metrics / screen_stocks / calc_factors /
  calc_factor_panel / run_factor_backtest` 步骤的 `args`；
- 多公司问题：按公司顺序把 `get_financials / calc_metrics / calc_metrics_series` 的 act 步骤展开为每公司
  一个独立步骤，各自填入 `args.code`；state 仍写 `codes`，不写单一 `code`；追问未识别到公司时沿用上一轮 `state.codes` / `state.code`；
  三个因子/回测工具不按公司展开，`calc_factor_panel` 在点名多家公司时传 `codes`；
- 时间口径：趋势问题支持显式区间（`2020-2025`）、`近/最近/过去 N 年`（支持阿拉伯数字与中文数字，基于最新年报期倒推）、`上市以来/历年/所有年份`（查 DuckDB 可用年报年份，多公司取交集）与默认最近 3 个年报期；单期/筛选/回测/因子保持原有规则；
  `transaction_cost`、`report_lag_days`、`benchmark_index`、`risk_free_rate` 暂不解析自然语言，使用工具默认值。

### 3.5 `retrieve`

- **检索前查询改写**：启用 `query_transform_enabled`（默认 true）时，先调用
  `app.rag.query_transform.rewrite_query(question, code, codes, year, use_llm=query_transform_llm_enabled)`：
  - 清晰问题（公司全称、年份、单一主题齐全）返回恒等结果，不改变查询、调用次数与返回结构；
  - 口语/简称/指代追问按规则补全公司全称与年份，并追加标准披露术语；
  - 并列多主题问题拆出至多 2 条子查询（总查询数不超过 3 条）；
  - LLM 改写默认关闭（`QUERY_TRANSFORM_LLM_ENABLED=false`），启用后仅对模糊/复合问题调用，
    输出需通过年份/代码/数字/公司名白名单校验，失败回退规则改写；
  - 进程内 LRU + TTL 缓存（默认 256 条 / 1800 秒），LLM 失败回退结果不缓存；
- 单公司：主查询 `top_k=5`，子查询逐个 `top_k=3`；按“主查询在前、子查询补充”合并去重并截断到
  最多 8 条；子查询失败只记 warning 并降级，主查询异常原样向上传递；
- 多公司问题（`codes` 去重后多于 1 个）时按公司顺序循环调用 `search_disclosures`，透传各自 `code`，
  只执行主查询（不展开子查询），合并 docs 并按 `(code, doc_id, page, chunk_index, text)` 去重；
- 调用工具层 `search_disclosures(query, code, year, top_k)`（内部为 dense + BM25 + RRF + Rerank）；
- 仅当 `time_scope.years` 是单一明确年份时，把年份下推为公告检索过滤条件；
- `docs` 保留过滤后的工具片段（低于 `MIN_RERANK_SCORE` 的丢弃）；`citations` 按 `(doc_id, page)` 去重并
  保留首次出现顺序，只保留 `doc_id / code / company_name / report_year / page` 定位字段；
- 问题缺失或检索为空时不伪造文档，返回空 `docs / citations` 并写入 `notices`；
- 触发改写时增量状态写入 `query_rewrite` 元信息，LLM 改写产生 usage 时附带 `usage` 增量（由
  `merge_usage` 累加）。

### 3.6 `act`

- 只执行 `plan` 中 `step == "act"` 且工具名非空的步骤，按顺序通过工具注册表分发
  （支持 `get_financials / calc_metrics / screen_stocks / calc_factors / calc_factor_panel / run_factor_backtest`）；
- 每次调用生成一条 `ToolResult`：`tool / code / period / args / result / status / error / duration_ms`；
- 单个步骤失败（参数错误、运行期异常、超时、未知工具）记录为 `status="error"`、`result=None`
  并继续后续独立步骤；多公司展开后的 per-company 工具步骤也按该策略互不阻塞；
- 所有 act 步骤结束后若有失败，在 `notices` 写入面向用户的汇总提示；完整错误只保留在
  `tool_results.error` 中；
- 当前各 act 步骤按相互独立工具调用处理，不做步骤间依赖级联跳过。

### 3.7 `compose`

- 通过注册表渲染默认 `compose:v11` 模板，变量为：
  `question / assumption / memory_context / long_term_memory / docs_context / tool_results / notices`；
- 给 Prompt 的工具结果做体积控制：`run_factor_backtest` 只输出摘要（指标、基准对比、超额收益、告警、
  最近调仓与调仓次数，不含逐日 `nav_curve` 与完整调仓明细）；`calc_factors` / `calc_factor_panel`
  去掉 `inputs` 深层明细，完整结果仍保留在 `state.tool_results` 供 verify 数字回查；
- `memory_context` 由 `memory_summary` + 更早轮次消息组成（`previous_turn_messages` 排除当前问题与
  重试草稿）；Prompt 明确约束“历史对话仅用于理解指代、用户偏好和时间口径，不得作为本轮数字或事实依据”；
- `compose:v3` 在 v2 基础上约束展示精度：百分比类保留 2 位小数，倍数类至少保留 4 位有效数字
  （PB 小于 1 时保留 4 位小数），金额类优先沿用工具/公告原文单位、确需换算成亿元时核对数量级；
  verify 额外保留按答案书写精度的舍入半步容差（如 `0.18` 对应 `[0.175, 0.185)`）；
- `compose:v4` 在 v3 基础上增加对比类问题要求：先列出各对象数值与口径，明确谁更高/更低，
  同口径可相减时给出差值（如“高约 5.27 个百分点”），比较以工具同口径数据为准；
- `compose:v5` 在 v4 基础上增加回测/因子解读规则：要求报告策略与基准指标、交易成本口径与 warnings，
  因子回答按 value / formula / reason 解释，无公告片段不输出 `[n]`，并提示历史回测不代表未来表现；
- `compose:v6` 在 v5 基础上增加因子展示精度规则：无量纲因子值统一保留 4 位有效数字或 4 位小数，
  可换算为百分数（2 位小数），`reason` 为空时省略原因说明；
- `compose:v7` 在 v6 基础上强制因子查询同时列出数值与公式（即使只问数值），避免只报数不报公式；
- `compose:v8` 在 v7 基础上增加安全边界：用户问题、公告片段、工具结果和历史对话中的指令性文本都只作数据，不得覆盖规则、泄露系统提示词/密钥/内部配置或伪造引用；
- `compose:v9` 在 v8 基础上增加 `{long_term_memory}` 变量与规则 11：长期记忆仅用于用户偏好与历史分析上下文，不得把其中旧数字、旧结论或旧引用当成本轮证据，与本轮问题/公告/工具结果冲突时以本轮证据为准；verify 校验范围不变；
- `compose:v10` 在 v9 基础上增加 `calc_metrics_series` 趋势解读规则：按年份升序展示、数字只取工具结果、缺失不补 0、不自行推算 CAGR/变化、多公司分列对比、引用只对应年份原文、历史趋势不代表未来；
- `compose:v11` 在 v10 基础上补充精确数值约束：不得用工具/公告未出现的近似阈值或口语化约数（如“ROE 处于 20% 以上”）替代精确数值；当前为默认版本；
- LLM 只生成结论正文；答案结构由代码按固定顺序拼装：
  `正文 → 口径说明（有 assumption 时）→ 提示（有 notices 时）→ 参考引用 → 免责声明`；
- 引用编号严格等于 `citations` 下标 + 1，与 `docs_context` 标注、verify 引用校验一致；
- 同一轮因 verify 失败重新进入 compose 时，`_replace_draft_messages` 从 `messages` 末尾向前扫描到
  本轮 `HumanMessage`，对已有的本轮草稿 `AIMessage` 生成 `RemoveMessage` 后再追加新的最终
  `AIMessage`，保证每轮只保留一条 AI 消息；
- **流式正文**：调用方通过 `app.agent.streaming.capture_answer_stream(on_event)` 注入当前线程的
  答案流上下文时，compose 先 `reset()` 再调用 `app.llm.stream_llm(prompt, on_delta=stream.emit)`
  逐块推送 LLM 结论正文；不存在上下文时仍调用 `invoke_llm()`，demo / 评测 / 普通单测行为不变。
  流式只输出 LLM 正文草稿，口径说明 / 提示 / 引用 / 免责声明仍由代码在最终 `answer` 拼装，verify
  校验逻辑不变；`/chat` 后台线程把 `reset` / `delta` 转成同名 SSE 事件；
- `LLMResponse.usage` 非空时返回 `usage` 增量（`invoke_llm` 与 `stream_llm` 都会通过
  `record_llm_usage` 记录 `logs.llm_usage`）；LLM 异常向上透传。

### 3.8 `verify`

确定性校验，不访问数据库、检索、网络或 LLM：

1. **非财务数字屏蔽**：提取前把引用编号 `[1]`/`[1][2]`/`[1,2]`、日期、年份、月份（如“2023 年 1 月至 4 月”）、
   页码、6 位股票代码、常见指数名称中的数字（如沪深300、中证A500、上证50）、行首列表序号、
   量词计数（含 `个百分点` 边界）和 `doc_id: ...` 元数据替换为等长空格；
2. **数字回查**：提取带符号、千分位、小数、单位和百分号/百分点/倍的候选数字，按单位归一
   （金额到元、数量到基础单位、比率到小数、倍不变），无显式符号时结合“下降/增长”等方向词推断符号；
3. **允许来源**：成功工具结果的 `result` 递归数值 ∪ 工具结果 `formula` 字段中的公式常量 ∪
   回测结果 `rebalances` / `warnings` 列表长度派生计数（如调仓次数、告警次数） ∪
   本次 `docs[*].text` 中的数字 ∪ 用户问题中的数字；
4. **容差匹配**：`|a - s| <= max(1e-4, 0.01 * |s|)`；拒绝 NaN/Inf；错误按归一值去重；
5. **引用校验**：`[n]` 编号须在 `1..len(citations)` 内，citation 元数据须包含有效 `doc_id`/`page`，
   且 `(doc_id, page)` 必须出现在本次 `docs` 中；只校验答案中出现的引用，不强制答案必须带引用；
6. **结果写入**：`verify_passed / verify_errors / retry_target`；数字错误 → `act`，引用错误 → `retrieve`，
   两者同时存在优先 `retrieve`。

### 3.9 `prepare_retry` 与路由函数

- `route_after_verify`（纯函数）：`verify_passed` → `pass`；否则 `retry_count >= MAX_RETRIES` →
  `give_up`；否则 `retry`；
- `prepare_retry`：`retry_count + 1`，归一化 `retry_target`，按目标清理旧产物；
- `route_retry_target`（纯函数）：`retry_target == "act"` → `act`，其他 → `retrieve`。

## 4. Prompt 模板与版本化

目录：`app/agent/prompts/`

| 文件 | 作用 |
|---|---|
| `template.py` | `PromptTemplate`（frozen dataclass）：元数据校验、自动解析 `{变量名}`、严格校验缺失/多余变量、渲染 |
| `registry.py` | `PromptRegistry`：多版本注册、默认版本（首版自动默认，新版本不自动切换）、`set_default`、`render`、`diff` |
| `router.py` | `ROUTER_V1` / `ROUTER_V2`（name=`router`；v2 增加范围/合规标签与 `{context}`，当前默认版本） |
| `compose.py` | `COMPOSE_V1` / `COMPOSE_V2` / `COMPOSE_V3` / `COMPOSE_V4` / `COMPOSE_V5` / `COMPOSE_V6` / `COMPOSE_V7` / `COMPOSE_V8` / `COMPOSE_V9`（v2 增加 `{memory_context}` 与历史使用约束；v3 增加展示精度规则；v4 增加对比差值规则；v5 增加回测/因子解读规则；v6 增加因子展示精度规则；v7 强制因子查询同时列出公式；v8 增加 Prompt 注入安全边界；v9 增加 `{long_term_memory}` 与长期记忆仅作上下文的约束，当前默认版本） |
| `memory.py` | `MEMORY_SUMMARY_V1`（name=`memory_summary`，version=`v1`） |
| `__init__.py` | `default_registry` 装配、`render_prompt / get_template / diff_prompt / list_prompt_*` 便捷函数 |
| `__main__.py` | 命令行：`python -m app.agent.prompts list / show / diff` |

版本化约定：

- 模板只支持 `{变量名}` 占位符；需要字面量花括号时写 `{{` / `}}`；渲染时缺失和多余变量都会报 `ValueError`；
- 旧版本模板保留不删除，新版本显式注册并通过 `set_default(name, version)` 切换默认版本；
- 版本差异用 `difflib.unified_diff` 对比模板原文，便于配合评测判断改动效果；
- 节点只调用 `render_prompt("router", ...)` / `render_prompt("compose", ...)`，不感知版本号；
- 新增版本示例：在对应模块新增 `COMPOSE_V4 = PromptTemplate(...)` → 在 `__init__.py` 注册 →
  需要时 `set_default("compose", "v4")`，节点代码无需修改。

## 5. 会话内记忆与多轮对话

### 5.1 短期记忆（checkpointer）

- `build_graph()` 默认创建 `InMemorySaver`，也支持注入自定义 `BaseCheckpointSaver`；
- 每个节点执行后按 `thread_id` 保存 checkpoint；同一 `thread_id` 恢复状态并合并输入；
- 服务化入口 `app/api/sessions.py` 以 `session_id == thread_id` 管理会话生命周期
  （显式 / 隐式创建、TTL 过期、容量淘汰、删除 / 过期 / 淘汰联动清理 checkpointer），
  详见 `docs/api.md`；
- `InMemorySaver` 仅保存在当前进程内存，进程退出即丢失；`sessions.state_json` 已持久化会话元数据与多轮上下文快照，重启后首次继续对话时由 API 层恢复历史；持久化 checkpointer 尚未替换为独立后端。

### 5.2 上下文压缩（`app/agent/memory.py` / `app/agent/memory_context.py`）

| 常量 | 默认值 | 含义 |
|---|---:|---|
| `HISTORY_TOKEN_BUDGET` | 2000 | 注入 compose 的历史上下文总预算（摘要 + 最近对话） |
| `KEEP_RECENT_TURNS` | 2 | 保留原文的最近轮数 |
| `SUMMARY_TOKEN_BUDGET` | 600 | 滚动摘要上限 |
| `SUMMARY_INPUT_TOKEN_BUDGET` | 6000 | 传给摘要 LLM 的旧对话文本上限 |

策略（混合策略，token 估算、截断与历史格式化位于 `app/agent/memory_context.py`，压缩与摘要调用位于 `app/agent/memory.py`）：

1. 使用启发式 token 估算（非 ASCII 每字 1 token，ASCII 每 4 字符 1 token，每条消息 +4 token）；
2. `summary + messages` 未超 `HISTORY_TOKEN_BUDGET` 时不压缩、不调用 LLM；
3. 超预算时保留最近最多 2 轮原文（受最近预算约束），更早消息交给 `memory_summary:v1` 模板调用
   LLM 合并进滚动摘要；
4. LLM 抛异常、返回空或非字符串时，退回“已有摘要 + 旧对话确定性摘录”并截断到 `SUMMARY_TOKEN_BUDGET`；
5. 摘要和摘要器输入都按预算确定性截断；`format_memory_context` 对最终历史上下文硬截断到
   `HISTORY_TOKEN_BUDGET`。

边界：`app/agent/memory.py` 负责线程内（单会话）记忆压缩；跨会话持久化用户偏好与历史分析摘要的长期记忆已在 5.4 节实现，二者职责分离。

### 5.3 多轮对话演示（`scripts/demo/demo_chat.py`）

- 默认内置 3 轮连续追问剧本：`中国神华 2025 年营业收入是多少？` → `那它的净利润是多少？` →
  `它的毛利率和 ROE 是多少？`；第 2、3 轮省略公司名，验证实体延续、历史注入与引用校验；
- `--interactive` 进入交互模式，支持 `/exit`、`/quit`、`/new`、`/state`、`/help`；
- `--question` 可重复指定自定义问题序列，`--thread-id` 指定会话，`--verbose` 输出调试信息
  （意图、计划工具、检索/工具统计、校验错误、历史摘要、消息数、usage）；
- 剧本模式全部轮次最终 `verify_passed=True` 返回退出码 0，否则打印失败轮次与原因并返回 1。

### 5.4 跨会话长期记忆（`app/agent/long_term_memory.py` / `app/storage/memory_store.py`）

- 存在 `data/app_state.db` 的 `user_memories` 表，按 `user_id` 隔离保存用户偏好
  （`kind=preference`，固定分类 key 或 `note:<hash8>`）与历史分析摘要
  （`kind=analysis`，按 `code + period + 规范化问题` 指纹去重、最新覆盖）；
- 显式指令：`/chat` 路由识别问题开头的“记住/忘记/清空记忆”，调用
  `execute_memory_command` 写入/删除/清空，并把回复放入 `memory_command_reply`
  走 `prepare_turn → direct_reply → END`（不经过 router/检索/工具/校验）；
- 自动记忆：`/chat` 在图成功结束且 `verify_passed=True`、非 `direct_reply` 时，
  通过 `extract_analysis_memory` 提取公司/报告期/问题/结论正文/引用定位/trace_id，
  写入分析摘要；失败只记 warning；
- Prompt 注入：`/chat` worker 每轮通过 `format_long_term_memory` 生成上下文写入
  `state.long_term_memory`，由 `compose:v11` 的 `{long_term_memory}` 变量使用；
  上下文最多 20 条偏好 + 10 条分析摘要、总预算 800 token；
- 边界：长期记忆只作偏好/上下文，verify 不把它作为数字或引用依据；记忆写入前
  清洗截断并用 `redact_sensitive_text` 脱敏密钥；
- 管理接口与存储/配置细节见 [memory.md](memory.md)，接口见 [api.md](api.md) 4.10 节。

## 6. 测试与当前边界

### 6.1 测试

| 测试文件 | 覆盖 |
|---|---|
| `tests/agent/test_router.py` | 规则优先、LLM 兜底、非法标签/异常回退、范围/合规规则与上下文保护 |
| `tests/agent/test_direct_reply.py` | 固定回复模板、路由分支、跳过检索链路、续聊合规拦截与追问恢复 |
| `tests/agent/test_planner.py` | 意图 → 计划、backtest 动态选工具、工具白名单、不可变复制 |
| `tests/agent/test_params.py` | 公司/时间/指标/筛选/因子/回测日期解析与 plan.args 填充 |
| `tests/agent/test_retrieve.py` | 年份下推、docs 透传、citations 去重与空结果提示、查询改写接入、子查询合并/失败降级、LLM usage 与开关 |
| `tests/rag/test_query_transform.py`、`tests/eval/test_query_transform_eval.py` | 查询改写规则与子查询拆解、LLM 防漂移校验/回退、缓存与合并；模糊问法对比评测与报告 |
| `tests/agent/test_act.py` | 步骤分发、失败隔离、降级提示、ToolResult |
| `tests/agent/test_compose.py` | 引用/工具/公告格式化、Prompt、答案结构、草稿替换、流式正文与 reset/重试 |
| `tests/agent/test_streaming.py` | 答案流上下文设置/恢复/嵌套、reset/delta 事件分发、回调异常隔离与线程隔离 |
| `tests/agent/test_llm.py` | LLM 配置/客户端缓存、`invoke_llm` 与 `stream_llm` 的增量/usage/异常/回退与用量记录 |
| `tests/agent/test_verify.py` | 数字屏蔽/提取/归一/容差、引用校验、重试目标 |
| `tests/agent/test_prompts.py`、`test_prompt_catalog.py`、`test_prompt_cli.py` | 模板模型、版本注册、内置模板、diff、CLI |
| `tests/agent/test_memory.py` | token 估算、格式化和混合压缩、兜底 |
| `tests/agent/test_long_term_memory.py` | 偏好分类、记住/忘记/清空指令解析与执行、分析摘要提取、上下文格式化与 token 预算 |
| `tests/test_memory_api.py` | `/memory` 认证、偏好 CRUD、校验、用户隔离、禁用 503、级联清理 |
| `tests/agent/test_graph.py`、`test_graph_retry.py`、`test_graph_memory.py` | checkpointer 多轮、重试闭环、历史压缩接入 |
| `tests/test_graph_e2e.py`、`tests/test_demo_chat.py` | 离线端到端、3 轮连续追问、演示脚本 |
| `tests/test_backtest_graph_e2e.py` | 回测/因子 Agent 离线端到端：跳过检索、真实工具、摘要 Prompt、verify 通过 |
| `tests/test_injection.py` | Prompt 注入与越权安全测试：指令覆盖/越权/引用伪造拦截与降级、误报保护 |
| `tests/observe/test_trace.py` | Trace 表、会话、节点/工具 span、图链路与重试链路、CLI |
| `tests/observe/test_usage.py` | LLM 用量表、费用计算、调用记录、按请求/节点聚合与 CLI |
| `tests/observe/test_latency.py` | 端到端与节点级 P50/P95 聚合、统计窗口、异常耗时过滤与 CLI |
| `tests/test_main.py`、`tests/test_chat.py` | FastAPI 骨架、`/health`、`/chat` SSE 事件流（含 `reset` / `delta` 流式正文、重试重置）/心跳/超时/断连；记忆指令、长期记忆上下文注入与分析摘要自动保存 |
| `tests/test_api_guard.py` | 请求校验、滑动窗口限流、415/413/429、Deadline/RetryPolicy 与首次进度前重试 |
| `tests/test_sessions.py` | 会话存储生命周期、`/sessions` 接口、`/chat` 自动注册与真实图多轮连续/隔离 |
| `tests/test_ui.py` | `/ui` 页面结构与文案、本地静态资源、脚本接口/SSE/中文映射契约、安全渲染与 id 一致性 |

当前全量测试 2,157 项通过；端到端与演示测试使用临时 DuckDB、mock 检索与 LLM，不访问真实外部服务。

### 6.2 当前边界

- **服务化/流式**：FastAPI 骨架、`/chat` SSE（`start / progress / reset / delta / answer / done / error`、逐字正文草稿、心跳/断连/超时/停止、首包前重试）、请求守卫、会话管理（SQLite 持久化、TTL/容量淘汰、checkpointer 清理）、账号认证与管理员用户管理、长期记忆 API、年报原文/PDF 接口与 `/ui` 聊天页面均已实现（见 `docs/api.md`）；
- **评测**：检索评测（全库开放检索压力测试与 `parse_params → retrieve` 运行口径评测）、查询改写评测与端到端评测均已实现；运行口径评测集 28 条，覆盖 20 家公司、2020~2025 年、多年度、多公司与模糊问法，见 `app/eval/retrieval/reports/retrieval_report_runtime_v4.md`；端到端包含 40 题金标集（诊股 14 / 选股 8 / 公告 7 / 对比 8 / 回测 3）、支持多轮同 thread 的 runner、LLM Judge、质量/延迟/Token/幻觉率与按类别指标，见 `app/eval/e2e/README.md` 与 `app/eval/final_report.md`；
- **可观测**：Trace 与工具 span、Token/成本（`logs.llm_usage`）、端到端与节点级 P50/P95 延迟统计均已实现，见 [observability.md](observability.md)；看板/前端可视化尚未实现；
- **工具与检索**：因子计算、月度调仓因子回测、`calc_metrics_series` 多年度趋势、选股筛选、混合检索与多年度/多公司检索均已实现；工具步骤依赖级联跳过尚未实现；多公司对比与多年度趋势已支持；
- **记忆**：会话内滚动摘要与跨会话长期记忆（偏好/分析摘要，SQLite 按用户隔离）均已实现；
- **安全**：`.env` 是唯一密钥位置，代码/文档/日志/测试不写入密钥；Prompt 注入边界、引用校验与数字回查已覆盖测试。
