# 研镜 ResearchLens 最终评测报告

- 报告日期：2026-12-27
- 报告类型：最终 benchmark
- 端到端最终版本：`e2e_results_v12.json` / `judge_results_v9.json` / `metrics_v9.json`
- 检索评测最终版本：`retrieval_report_v5.md`（全库压测）/ `retrieval_report_runtime_v4.md`（运行口径）/ `retrieval_report_query_transform_v3.md`
- 对应当前代码实现：Compose `v11`（默认）/ Router `v2` / Judge `v1`
- 数据范围：20 家 A 股公司、2020~2025 年年报、2020 年至今行情/财务

---

## 1. 执行摘要

### 1.1 端到端 40 题最终结果

| 指标 | 结果 |
|---|---:|
| 题目数 | 40 |
| 执行成功率 | 40 / 40（100%） |
| Judge 覆盖率 | 40 / 40（100%） |
| 平均加权总分（0-100） | **96.90** |
| 合格率（加权 ≥ 80 且正确性 ≥ 4） | **40 / 40（100%）** |
| 正确性平均分（0-5） | 4.90 |
| 完整性平均分（0-5） | 4.80 |
| 引用平均分（0-5） | 4.78 |
| 延迟：平均 / P50 / P95 | 23,531.25ms / 17,056.75ms / 66,920.21ms |
| Token 总量 / 每题平均 | 312,505 / 7,812.62 |
| 幻觉率（verify 未通过） | **0.0%（0 / 40）** |
| 引用硬门槛触发次数 | 0 |
| 低正确性题数（correctness ≤ 2） | 0 |
| 重试题数 | 1（e40，重试 1 次后通过） |

### 1.2 核心结论

- **质量稳定达标**：40 题全部执行成功、Judge 全部评分成功，平均加权总分 96.90，全部合格；正确性 4.90、完整性 4.80、引用 4.78。
- **新增 17 题表现优于原有 23 题**：新增 17 题覆盖多年度趋势、时间口径、20 家池筛选与多轮追问，平均分 98.59，全部合格；原有 23 题平均分 95.65，全部合格。
- **确定性校验全部通过**：40/40 `verify_passed=True`，幻觉率 0%，引用硬门槛 0 次。
- **检索扩展后的挑战已被量化和处理**：语料从 5 家公司 2025 年报扩展到 20 家 × 2020~2025（41,546 chunks）后，旧 10 题检索集更难；查询改写仍将模糊问法 Top1 从 16.7% 提升到 66.7%，Top3 从 25.0% 提升到 91.7%，MRR 从 21.5% 提升到 79.9%。
- **工程可复现**：端到端、检索、查询改写评测均为版本化产物，保留历史版本；全量测试 2,157 passed。

---

## 2. 数据与系统规模

### 2.1 数据规模（当前本地库实测）

| 项目 | 规模 |
|---|---:|
| 股票池公司 | 20 家（含中国铝业 601600，替代原紫金矿业） |
| 行情 `price_daily` | 33,705 行，2020-01-02 ~ 2026-12-25 |
| 财务 `financial_report` | 540 行，27 期/家，2020-03-31 ~ 2026-09-30 |
| 指数 `index_daily`（沪深300） | 1,693 行，2020-01-02 ~ 2026-12-25 |
| 年报 PDF | 120 份（20 家 × 2020~2025），约 613MB |
| 切块 chunks | 120 个 JSONL，41,546 chunks，约 132MB |
| Qdrant 向量 | 41,546 points（1024 维 Cosine，与 chunks 一一对应） |
| 应用状态 SQLite | `data/app_state.db`：用户 / 令牌 / 会话 / 长期记忆 |

### 2.2 系统架构概要

系统分为七层：

1. **用户与接入层**：`/ui` Web 聊天页面、REST/OpenAPI、可选 MCP stdio 适配、管理员/多用户访问。
2. **服务层 FastAPI**：`/chat` SSE（start/progress/reset/delta/answer/done/error，逐字流式草稿 + 最终答案）、`/auth`、`/admin`、`/sessions`、`/memory`、`/reports`、`/ui`、`/health`；统一请求守卫（校验、限流、超时、失败脱敏）。
3. **Agent 编排层 LangGraph**：`prepare_turn → route_after_prepare_turn → router → plan → parse_params → route_after_parse_params → retrieve → act → compose → verify`，包含长期记忆指令/范围合规 `direct_reply` 分支、无 retrieve 计划跳过分支、verify 失败重试闭环（≤2 次），以及会话内/跨会话记忆、Prompt 注册表、流式 AnswerStream。
4. **工具层**：`get_financials`、`calc_metrics`、`calc_metrics_series`、`screen_stocks`、`calc_factors`、`calc_factor_panel`、`run_factor_backtest`、`export_excel`；统一 `tool_guard`（参数绑定校验、超时、异常归一、审计日志、Trace span）。
5. **检索层 RAG**：规则+可选 LLM 查询改写（LRU/TTL 缓存）、BM25（jieba + 进程级索引缓存）、Qdrant Dense（text-embedding-v4 1024 维）、RRF 融合、DashScope Rerank、低分过滤、多年度/多公司检索预算控制、citations 页级去重。
6. **数据层**：DuckDB 业务表与 logs schema（`data_load_log / trace_run / trace_span / llm_usage`）、SQLite 应用状态库、年报 PDF/chunks 文件、采集/质检/索引脚本。
7. **基础设施与工程质量**：DeepSeek LLM（默认 deepseek-v4-flash，`invoke_llm` / `stream_llm`）、Qdrant Cloud、DashScope Embedding/Rerank、40 题端到端评测体系、Trace/工具审计/Token 与 P95 延迟统计、安全边界与长期记忆脱敏。

> 架构图 v2.0 已生成至企业文档目录：`C:\Users\Administrator\Desktop\work\ResearchLens-企业文档\ResearchLens-系统架构图-v2.0.png`。

---

## 3. 评测设计

### 3.1 端到端金标集（40 题）

| 类别 | 原有 23 题 | 新增 | 合计 | 说明 |
|---|---:|---:|---:|---|
| 诊股 | 5 | 9 | 14 | 单期盈利能力/成长性/估值 + 多年度趋势 + 时间口径 + 多轮诊股 |
| 选股 | 5 | 3 | 8 | 2025 条件筛选；新增覆盖 20 家公司池与中国铝业 |
| 公告 | 5 | 2 | 7 | 2020~2025 逐年公告引用题（e30 商品煤产量、e31 总发电量） |
| 对比 | 5 | 3 | 8 | 跨公司对比 + 多年度趋势对比 + 多轮对比 |
| 回测 | 3 | 0 | 3 | 动量回测、价值回测、单公司多因子查询 |
| **合计** | **23** | **17** | **40** | |

新增 17 题构成：
- 多年度趋势 8 题（e24~e31：单公司/跨公司指标趋势 6 题 + 逐年公告引用 2 题）；
- 时间口径边界 4 题（e32~e35：显式区间、近 5 年、默认近 3 年、上市以来）；
- 20 家公司池/新公司覆盖 3 题（e36~e38）；
- 多轮追问 2 题（e39 趋势延续、e40 跨公司指标切换，同一 thread 两轮）。

### 3.2 评测链路

```text
gold_set.json (40题)
   │
   ├─ runner.py ──▶ e2e_results_v12.json    （真实检索/工具/LLM/verify；多轮同 thread）
   │                     │
   │              judge.py（JUDGE_V1，expected_periods + turns_context）
   │                     ▼
   │              judge_results_v9.json
   │                     │
   │              metrics.py
   │                     ▼
   │              metrics_v9.json  （质量 / 延迟 / Token / 幻觉率 / 按类别统计）
   │
   └─ retrieval/runner.py ──▶ retrieval_report_v5.md          （全库压测）
      retrieval/runtime_runner.py ──▶ retrieval_report_runtime_v4.md（运行口径）
      retrieval/query_transform_eval.py ──▶ retrieval_report_query_transform_v3.md
```

### 3.3 评分口径

- **LLM Judge 三维加权**：correctness 50% + completeness 30% + citation 20%，每维 0-5，加权总分 `(c*0.5 + comp*0.3 + cit*0.2) / 5 * 100`。
- **引用硬门槛**：`citation_required=true` 时无有效 `[n]` 引用标记或结果 citations 与金标 reference_citations 无交集，则 citation 强制 0。
- **幻觉率**：有效答案（执行成功且答案非空）中 `verify_passed != True` 或 `verify_errors` 非空的占比。
- **Judge 口径补充**：工具计算结果不强制逐项标注公告引用；题目未要求的补充绝对额/代码不单独扣分；结论允许合理同义表达。

---

## 4. 端到端评测结果

### 4.1 总体与子集对比

| 子集 | 题数 | 平均分 | 合格率 | 正确性 | 完整性 | 引用 | 平均 Token | 平均延迟 | 幻觉率 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 原有 23 题 | 23 | 95.65 | 100% | 4.83 | 4.74 | 4.74 | 6,060.6 | 15.9 秒 | 0% |
| 新增 17 题 | 17 | 98.59 | 100% | 5.00 | 4.88 | 4.82 | 10,183.0 | 33.9 秒 | 0% |
| **全部 40 题** | **40** | **96.90** | **100%** | **4.90** | **4.80** | **4.78** | **7,812.6** | **23.5 秒** | **0%** |

### 4.2 按类别表现（metrics_v9）

| 类别 | 题数 | 平均分 | 合格率 | 幻觉率 | 平均 Token | 平均延迟 |
|---|---:|---:|---:|---:|---:|---:|
| 选股 | 8 | 100.00 | 100% | 0% | 2,845.00 | 2.40 秒 |
| 对比 | 8 | 97.25 | 100% | 0% | 10,619.62 | 28.15 秒 |
| 公告 | 7 | 97.14 | 100% | 0% | 7,028.14 | 13.50 秒 |
| 诊股 | 14 | 96.43 | 100% | 0% | 10,416.93 | 40.84 秒 |
| 回测 | 3 | 89.33 | 100% | 0% | 3,251.33 | 10.21 秒 |

说明：
- 选股题在去除无意义的 `retrieve` 步骤后，答案无无关引用，citation 分数满分，延迟也最低，本轮平均分达到 100.00；
- 诊股题包含多轮追问与多年度趋势，上下文更长、检索调用更多，平均 Token 与延迟最高；
- 回测题有 2 题 correctness 为 4（工具结果数字较多，Judge 在完整性上略保守），但均合格。

### 4.3 版本演进（不同版本题目数量不同，仅作趋势参考）

| 版本 | 数量 | 平均分 | 合格率 | P95 延迟 | 总 Token | 幻觉率 |
|---|---:|---:|---:|---:|---:|---:|
| metrics_v1（e2e v4） | 20 | 82.40 | 80.0% | 27.8 秒 | 98,978 | 0% |
| metrics_v2（e2e v5） | 20 | 92.70 | 95.0% | 24.4 秒 | 109,265 | 0% |
| metrics_v3（e2e v6） | 23 | 92.17 | 91.3% | 30.3 秒 | 118,528 | 0% |
| metrics_v4（e2e v7） | 40 | 90.05 | 90.0% | 104.7 秒 | 340,285 | 2.5%（误报） |
| metrics_v5（e2e v8） | 40 | 92.65 | 92.5% | 77.0 秒 | 365,627 | 2.5%（误报） |
| metrics_v6（e2e v9） | 40 | 97.90 | 100% | 96.5 秒 | 321,831 | 2.5%（误报） |
| metrics_v7（e2e v10） | 40 | 97.15 | 100% | 77.6 秒 | 295,085 | 0% |
| metrics_v8（e2e v11，收尾中间轮） | 40 | 94.60 | 97.5% | 62.7 秒 | 302,294 | 0% |
| **metrics_v9（e2e v12，最终）** | **40** | **96.90** | **100%** | **66.9 秒** | **312,505** | **0%** |

> 说明：40 题阶段不同轮次间存在 LLM 生成与 Judge 评分波动，最终以 `v12 + judge_v9 + metrics_v9` 为准；`metrics_v8` 是收尾重跑暴露 e12 回归时的中间轮，修复后重跑得到 `metrics_v9`。

### 4.4 评测过程中发现并修复的问题

1. **年报语料扩展与股票池替换**
   - 20 家 × 2020~2025 年报从约 1,625 chunks 扩至 41,546 chunks；
   - 紫金矿业 2022 年报存在 CID 编码解析失败，替换为中国铝业（601600）；修复年报筛选规则，避免说明会通知/独立意见等误选。
2. **多年度趋势与检索**
   - 新增 `calc_metrics_series`（逐年值、变化、均值、高低点、CAGR；缺失不补 0）；
   - 新增多年度检索（按年升序、每年 Top3、每年保底 1 条后剩余名额按 rerank 分数全局选择、总上限 8、多公司×多年份调用上限 12、空年份提示）；
   - BM25 增加进程级缓存，避免每次查询重建 41,546 chunks 索引。
3. **多轮上下文**
   - `parse_params` 支持从 `state.codes` 继承上一轮多公司实体；e40 从 26 分修复到 100 分。
4. **数字校验**
   - 屏蔽年份区间与 Markdown 表格年份单元格（如 `2023—2025 年`、`| 2020 |`），消除 e34/e27 的 verify 误报。
5. **金标与 Judge 口径**
   - e30 补齐同一年报中确实包含数据的可接受引用页；
   - e31 明确 2024 年发电量原披露 223.21 与 2025 年报重述 228.89 均可接受；
   - Judge 明确工具计算指标不强制逐项公告引用、未要求的补充绝对额不单独扣分；
   - 选股计划去掉无意义的 retrieve 步骤，避免引用无关公告。
6. **Prompt 精确数值约束**
   - `COMPOSE_V11` 禁止用未提供的近似阈值/口语化约数（如“ROE 处于 20% 以上”）替代精确数值，最终轮幻觉率降至 0%。
7. **产品限定问法被答案页提示误改写（e12）**
   - 收尾重跑 v11 时发现 e12「贵州茅台 2025 年茅台酒产品的营业收入是多少？」误取合并营业收入 85,303,562,214.34 元；
   - 原因是 `answer_hint_financial_summary` 规则过宽匹配了“……的营业收入”产品/分部限定问法，追加“主要会计数据/合并利润表”后检索偏离产品收入明细页；
   - 将正则收窄为 `(?<!的)营业收入\s*(?:是|为)?\s*多少` 并补充单测；e12 单题验证恢复为 146,499,906,480.49 元（引用第 10 页），最终 v12 重跑 40/40 合格。

---

## 5. 检索评测结果

### 5.1 检索方法对比（`retrieval_report_v5.md`）

- 评测集：`retrieval_set.json` 10 条查询（5 家公司 2025 年报口径，`code=None` 全库检索）；
- 参数：`top_k=5`，`candidate_k=20`；当前索引为 20 家 × 2020~2025、41,546 chunks；
- 命中：结果 `(doc_id, page)` 命中期望页集合。

| 方法 | Top1 | Top3 | MRR |
|---|---:|---:|---:|
| dense | 50.0% | 80.0% | 67.0% |
| bm25 | 20.0% | 40.0% | 32.8% |
| hybrid | 50.0% | 80.0% | 65.8% |
| **rerank** | **60.0%** | **100.0%** | **78.3%** |

父子回填（parent coverage）：

| 方法 | parent Top1 | parent Top3 | parent MRR | 平均父块页数 | 平均父块字符数 |
|---|---:|---:|---:|---:|---:|
| dense | 60.0% | 90.0% | 75.0% | 1.80 | 1,474 |
| bm25 | 20.0% | 50.0% | 36.2% | 1.74 | 1,501 |
| hybrid | 60.0% | 80.0% | 70.8% | 1.84 | 1,495 |
| rerank | 60.0% | 100.0% | 78.3% | 1.78 | 1,442 |

分析：
- rerank 仍是最优方案：Top3 100%，MRR 78.3%；rerank 无失败查询。
- 相比早期 5 家公司语料（v4 报告 rerank Top1 80% / Top3 100% / MRR 90%），扩展到 20 家 × 6 年后 Top1/MRR 下降，主要原因是跨公司、跨年份干扰显著增加；同时评测集仍是 2025 年 5 家公司口径的小样本（10 题），不能完全代表 20 家多年度场景。
- BM25 在长语料跨年份下的精确词项匹配优势被大量相似年份表格稀释；hybrid 等权 RRF 下与 dense 接近，后续可调权重/候选数。

### 5.2 查询改写对比（`retrieval_report_query_transform_v3.md`）

- 评测集：`fuzzy_set.json` 12 条模糊问法；按 `code` 过滤公司；规则改写模式；Top5，候选 20。

| 方法 | Top1 | Top3 | MRR |
|---|---:|---:|---:|
| baseline（原问题） | 16.7% | 25.0% | 21.5% |
| **rewritten（主改写查询）** | **66.7%** | **91.7%** | **79.9%** |
| merged（多查询合并，Top8） | 66.7% | 91.7% | 79.9% |

改写后相对基线：
- Top1：**+50.0 个百分点**；
- Top3：**+66.7 个百分点**；
- MRR：**+58.3 个百分点**。

分析：在 20 家 × 6 年语料下，模糊问法（简称、指代、口语、去年等）直接检索命中率明显下降；规则改写补全公司全称、年份与业务关键词后，Top3 达到 91.7%。多查询合并在本次 12 题上未进一步提升（与 rewritten 持平），后续可在多主题/子查询覆盖场景下继续评估。

### 5.3 运行口径检索评测（`retrieval_report_runtime_v4.md`）

- 评测集：`runtime_set.json` 28 条，覆盖 20 家公司、2020~2025 年、单公司显式年份/默认最新年报、多年度趋势、模糊问法和多公司对比；
- 链路：真实 `parse_params → retrieve`（公司/年份过滤、查询改写、多年度/多公司分支、Rerank）；解析结果与检索结果分开统计；
- 旧 10 条检索集在同一运行口径下的快速对照见 `retrieval_report_runtime_v1.md`（Top1 80.0% / Top3 100.0% / MRR 88.3%）；
- 金标核对：保留全部自然问法不变，补入同一份年报中直接披露答案的其他有效页面（合并利润表、营业收入附注、经营情况讨论、产销表等）；母公司报表、分部表、子公司业务附注等不纳入；`retrieval_report_runtime_v2.md`、v3 为历史版本。
- 评测前修复：补齐公司简称解析（“神华”“长电”等）；查询改写为通用“营业收入是多少”补充主要会计数据/合并利润表、为“主要业务是什么”补充报告期内公司从事的主要业务/主营业务；多年度单年候选由 Top2 调整为 Top3，剩余名额按 rerank 分数全局选择（总数上限仍 8 条）。

| 指标 | 结果 |
|---|---:|
| 公司代码解析正确率 / 年份解析正确率 / 两者均正确 | 100.0% / 100.0% / 100.0% |
| 单公司单年题（22 条）：Top1 / Top3 / MRR@5 / 检索通过率 | 86.4% / 100.0% / 92.4% / 100.0% |
| 多年度题（4 条）：逐年平均命中率 / 全部年份通过率 | 91.7% / 75.0% |
| 多公司题（2 条）：逐公司平均命中率 / 全部公司通过率 | 100.0% / 100.0% |
| 总体检索通过率 / 完整通过率 | 96.4% / 96.4% |

失败与观察：
- 28 题公司与年份解析全部正确，r25「神华去年卖了多少煤？」已通过；
- 单公司单年题剩余非 Top1 为 r03 第 2、r10 第 2、r11 第 3，检索均命中；
- 多年度题 r23「长江电力上市以来营业收入是多少？」2022、2023 年未命中（4/6），原因是答案页提示影响当年排序后被全局高分备选挤掉，保留为已知优化项；
- 运行口径与全库压测不可直接比较：前者按解析公司/年份过滤后衡量实际体验，后者保留为检索算法压力测试基线。

---

## 6. 工程与稳定性验证

### 6.1 自动化测试

- 全量测试：**2,157 passed**（约 83 秒）
- 关键新增/修复覆盖：
  - 40 题金标结构、引用页与 expected_periods 数据一致性；
  - 多轮 runner（同图同 thread、错误隔离、turns 记录）；
  - 多年度检索（按年召回、上限、空年份、去重、调用预算）；
  - `calc_metrics_series`（缺失不补 0、CAGR 条件、非法参数）；
  - BM25 缓存命中/文件变更失效/参数变化重建；
  - verify 年份区间与 Markdown 表格年份屏蔽；
  - COMPOSE v11 Prompt 版本与注册表；
  - 查询改写答案页提示规则（含产品限定营业收入问法不误触发）。

### 6.2 离线并发限流压测

脚本：`scripts/load_test.py`（进程内假图 + 临时 SQLite，不调用真实 LLM/Qdrant）

- 配置：requests=30，concurrency=5，rate_limit=10/60s，delay=10ms
- 结果：30 个请求，总耗时 289.96ms，QPS 103.46
- 状态码：200=10，429=20（带 Retry-After），5xx=0，异常=0
- 延迟：平均 41.81ms，P50 0.21ms，P95 159.59ms，P99 210.89ms
- 检查结论：全部通过

### 6.3 可观测与安全

- Trace：`logs.trace_run / trace_span` 记录请求、节点与工具 span；`TracedGraph` 支持同步/流式/异步入口，FastAPI `/chat` 默认开启；
- 用量与延迟：`logs.llm_usage` 记录每次 LLM 调用 token/费用；基于 Trace 统计 P50/P95；
- 数据与用户隔离：SQLite 用户/令牌/会话/长期记忆按 `user_id` 隔离，长期记忆脱敏；
- Prompt 注入边界、引用校验、数字回查（容差/单位换算）均已覆盖测试。

---

## 7. 复现命令

```bash
# 端到端 40 题最终评测（依次执行，版本号自动递增）
.venv/Scripts/python.exe -m app.eval.e2e.runner
.venv/Scripts/python.exe -m app.eval.e2e.judge
.venv/Scripts/python.exe -m app.eval.e2e.metrics

# 检索评测
.venv/Scripts/python.exe -m app.eval.retrieval.runner
.venv/Scripts/python.exe -m app.eval.retrieval.runtime_runner
.venv/Scripts/python.exe -m app.eval.retrieval.query_transform_eval

# 全量测试 / 并发限流离线压测
.venv/Scripts/python.exe -m pytest -q
.venv/Scripts/python.exe scripts/load_test.py
```

主要产物：
- `app/eval/e2e/results/e2e_results_v12.json`
- `app/eval/e2e/results/judge_results_v9.json`
- `app/eval/e2e/results/metrics_v9.json`
- `app/eval/retrieval/reports/retrieval_report_v5.md`
- `app/eval/retrieval/reports/retrieval_report_runtime_v1.md`
- `app/eval/retrieval/reports/retrieval_report_runtime_v2.md`
- `app/eval/retrieval/reports/retrieval_report_runtime_v3.md`
- `app/eval/retrieval/reports/retrieval_report_runtime_v4.md`
- `app/eval/retrieval/reports/retrieval_report_query_transform_v3.md`

---

## 8. 局限与后续计划

1. **检索评测集仍可继续扩充**：运行口径评测已新增 28 条（20 家公司、2020~2025 年、多年度/多公司/模糊问法），全库压测仍为 10 条清晰问法；简称解析与单公司排序已改善，剩余已知短板为 r23 多年度题的 2022、2023 年漏检，后续可继续优化。
2. **BM25 冷启动**：首次构建 41,546 chunks 约 50 秒，缓存命中后单次检索约 9~11 秒；可在服务启动时预热或持久化索引，进一步降低首问延迟。
3. **端到端评测成本与方差**：40 题需约 31.3 万生成 token + 13.1 万 Judge token，运行约 16 分钟；单轮结果受 LLM 随机性与 Judge 口径影响，面试展示建议以版本化产物与复现命令为准。
4. **检索/精排成本**：多年度趋势问题会触发按年多次检索与 Rerank，P95 延迟约 66.9 秒；后续可引入检索结果缓存、按年份并行召回或自适应 TopK。
5. **生产化能力**：当前为单机 SQLite + 本地 DuckDB + Qdrant Cloud 免费层；限流/会话/长期记忆为单进程设计，多 worker/分布式扩展可作为后续工程化方向。
