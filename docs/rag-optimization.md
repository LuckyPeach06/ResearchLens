# RAG 检索优化记录

> 记录时间：2026-12-18（2026-12-26 补充 3.5 查询改写的实现与实测对比）
> 历史评测语料：5 家 A 股公司 2025 年年报，共 1625 个 chunk（本文 v1~v4 与查询改写 v1 的对比基于该历史语料）
> 当前生产语料已扩展为 20 家公司 2020~2025 年报，共 41,546 个 chunks；最新检索评测见 retrieval_report_v5.md（全库开放检索压力测试）、retrieval_report_runtime_v1.md ~ retrieval_report_runtime_v4.md（运行口径）、retrieval_report_query_transform_v3.md 与 app/eval/final_report.md
> 相关文档：[RAG 方案选型](rag-selection.md)、[系统架构](architecture.md)

本文记录 ResearchLens 检索链路从第一版 baseline 到当前版本的优化过程、实现方法和评测结论。方案选型背景见 [rag-selection.md](rag-selection.md)，完整运行、重建和校验步骤见 [data-rag-operations.md](data-rag-operations.md)，本文只记录实际落地和评测驱动的优化。

## 1. 背景与评测设置

### 1.1 数据与检索链路

语料覆盖 5 家公司：

| 股票代码 | 公司 | 2025 年报 chunk 数 |
|---|---|---:|
| 601088 | 中国神华 | 409 |
| 600519 | 贵州茅台 | 221 |
| 300750 | 宁德时代 | 309 |
| 600900 | 长江电力 | 366 |
| 688981 | 中芯国际 | 320 |
| 合计 | | 1625 |

初始检索链路：

```text
PDF 结构感知切块
  -> Chunk Header（初始只有章节标题）
  -> DashScope text-embedding-v4 生成 1024 维向量 -> Qdrant
  -> jieba + BM25
  -> RRF 融合 dense + BM25
  -> Rerank 重排
```

### 1.2 评测集与参数

- 评测集：`app/eval/retrieval/retrieval_set.json`，共 10 条查询，覆盖 5 家公司、经营数据/财务指标/业务介绍/研发投入/分红/专利等类别；
- 每条查询标注期望的 `doc_id + page` 列表，同一答案在年报多页重复出现时全部列入 `expected`；
- 评测参数：`top_k=5`、`candidate_k=20`、`code=None`（全库检索，测试跨公司干扰）；
- 对比方法：dense、BM25、hybrid、rerank；
- 评测报告由 `app/eval/retrieval/runner.py` 生成，按版本增量写入 `app/eval/retrieval/reports/retrieval_report_vN.md`，不覆盖历史版本；
- 说明：1.1~1.2 的语料与 `code=None` 口径对应历史 v1~v4；当前 20 家公司 2020~2025 语料下的全库压测结果见 v5，按 Agent 实际运行链路（公司/年份过滤、多年度/多公司分支）的评测见 3.6。

### 1.3 指标口径

- **Top1**：第 1 条结果 `(doc_id, page)` 命中期望页面的查询比例；
- **Top3**：前 3 条结果中至少一条命中期望页面的查询比例；
- **MRR**：每条查询首次命中排名的倒数（未命中记 0）的平均值；
- **Hit@5**：前 5 条结果中是否出现命中，用于观察给 RAG 上下文的覆盖率；
- **父块覆盖口径**：把命中的 child 回填为父块后，用父块 `parent_pages` 是否包含期望页重新计算 Top1/Top3/MRR。

## 2. 基线问题分析（v1）

### 2.1 基线指标

| 方法 | Top1 | Top3 | MRR | Hit@5 |
|---|---:|---:|---:|---:|
| dense | 50.0% | 50.0% | 50.0% | 50% |
| bm25 | 40.0% | 80.0% | 56.7% | 80% |
| hybrid | 40.0% | 40.0% | 45.0% | 60% |
| rerank | 40.0% | 50.0% | 49.5% | 70% |

基线表现没有达到预期，尤其是 dense Hit@5 只有 50%，hybrid 低于单路 BM25。

### 2.2 问题定位

#### 问题一：Chunk Header 缺少公司名、代码、年份

初始 `index_text` 只有：

```text
【第三节 管理层讨论与分析】
正文...
```

大量年报页面的正文只写“公司”“本公司”，不出现公司简称。例如 q05 期望页 page 14 正文没有“宁德时代”，查询中的公司名无法参与匹配。离线检查 BM25 索引时，多个查询期望页的 BM25 排名在 `candidate_k=20` 之外：

```text
q03 贵州茅台主要业务：期望页排名 498
q04 茅台酒营业收入：期望页排名 180 / 52 / 370
q05 宁德时代主要业务：期望页排名 41
q06 宁德时代研发投入：期望页排名 383
```

因此候选集根本没有包含正确答案，hybrid 和 rerank 再强也无法补回。

#### 问题二：等权 RRF 会丢掉单路的第一名

当前 RRF 公式：

```text
RRF(d) = dense_weight / (k + dense_rank) + bm25_weight / (k + bm25_rank)
```

默认 `dense_weight=1.0`、`bm25_weight=1.0`、`k=60`。当 dense 第 1 名命中、BM25 没有召回该页时：

```text
dense 单独第 1 名得分 = 1 / (60 + 1) = 0.0164
两路都排第 15 名得分 = 1/75 + 1/75 = 0.0267
```

q03 就是典型：dense 第 1 名命中 page 8，BM25 未召回，hybrid 未命中。最终 rerank 能从 hybrid 的 Top20 候选里找回它，但 hybrid 自身的 Top5 指标偏低。

#### 问题三：Rerank 只看到裸 `text`

第一版 reranker 发送给 rerank API 的文档是候选的 `text`，没有带 `index_text` 的 Chunk Header。dense/BM25 已经能利用公司名、年份、章节标题，但 rerank 看不到，导致 metadata 增强后 rerank 反而落后于 hybrid（v2 中 rerank MRR 52.0% vs hybrid 67.0%）。

#### 问题四：整节父块回填不可用

原始 `parent_id = doc_id:sec:section_index` 表示整个章节。直接回填整节时，父块平均规模达到：

```text
42~55 页 / 4.1 万~5.2 万字符
```

覆盖指标看起来接近 100%，但这是因为整个章节几乎必然包含期望页，属于虚高覆盖，无法直接喂给大模型。

## 3. 优化措施

### 3.1 Chunk Header 增强（v1 -> v2）

#### 方案

把 `index_text` 的 Chunk Header 从：

```text
【章节标题】
```

改为：

```text
【公司名 股票代码 年份 章节标题】
```

示例：

```text
【宁德时代 300750 2025年 第三节 管理层讨论与分析】
```

原始 `text` 保持不变，继续用于展示和引用；只有用于 embedding 和 BM25 的 `index_text` 带完整 Header。

#### 实现

- `app/rag/chunk_store.py`：新增 `build_chunk_header(chunk)` 统一生成完整 Header，`build_index_text()` 复用它；`REQUIRED_CHUNK_FIELDS` 增加 `company_name`、`report_year`；
- `app/rag/chunker.py`：`build_chunks()` 要求 metadata 包含 `company_name`、`report_year`，并把它们写入每个 chunk；
- `app/data/annual_reports.py`：`find_annual_report()` 返回公司简称和年报年度；
- `app/data/disclosures.py`、`scripts/build_chunks.py`、`scripts/download_disclosure.py`：下载流程和 sidecar JSON 注入 `company_name`、`report_year`；
- `app/rag/indexer.py`：`_validate_chunk_for_index()` 严格校验 `index_text` 首行必须与 `build_chunk_header(chunk)` 完全一致，不允许缺公司名、代码、年份或章节；
- 现有 1625 个 chunk 和 5 个 PDF sidecar 已同步补齐字段；重新用新的 `index_text` 生成 embedding 并 upsert 覆盖 Qdrant（沿用 UUID5 point id，不需要清空集合），BM25 从新的 JSONL 重新构建；
- `app/eval/retrieval/runner.py`：评测报告改为版本化输出 `retrieval_report_v1.md`、`v2`...，不再覆盖历史报告。

#### 效果（v2）

| 方法 | Top1 | Top3 | MRR | Hit@5 |
|---|---:|---:|---:|---:|
| dense | 70.0% | 80.0% | 77.5% | 90% |
| bm25 | 40.0% | 90.0% | 65.0% | 90% |
| hybrid | 50.0% | 80.0% | 67.0% | 90% |
| rerank | 40.0% | 60.0% | 52.0% | 70% |

q05、q06 等“正文没有公司名”的查询被直接修复：q05 dense 从未命中变为第 1，hybrid 从漏召回变为第 1；q06 dense/hybrid 均变为第 1。dense MRR 从 50.0% 提升到 77.5%。

### 3.2 Rerank 使用 `index_text`（v2 -> v3）

#### 方案

让 `index_text` 从检索结果一路透传到 rerank，reranker 优先使用带 Header 的 `index_text` 作为重排文档，`index_text` 缺失时才回退到 `text`。

#### 实现

- `app/rag/retriever.py`：dense 结果增加 `index_text`；
- `app/rag/bm25.py`：BM25 结果增加 `index_text`；
- `app/rag/hybrid.py`：`rrf_fuse` 融合结果保留 `index_text`；
- `app/rag/reranker.py`：候选优先取 `index_text` 作为 rerank 文档文本，缺失/为空时回退 `text`，两者都为空才跳过；结果保留原有字段并写入 `rerank_score`、`original_rank`。

#### 效果（v3）

| 方法 | Top1 | Top3 | MRR | Hit@5 |
|---|---:|---:|---:|---:|
| dense | 70.0% | 80.0% | 77.5% | 90% |
| bm25 | 40.0% | 90.0% | 65.0% | 90% |
| hybrid | 50.0% | 80.0% | 67.0% | 90% |
| rerank | **80.0%** | **100.0%** | **90.0%** | **100%** |

rerank 相对 hybrid：

```text
Top1 +30.0 个百分点
Top3 +20.0 个百分点
MRR  +23.0 个百分点
```

v3 中 10 条查询全部在前 5 条命中，其中 8 条第 1 名，2 条第 2 名：

- q03：dense 第 1 命中但 hybrid 未命中，rerank 从 hybrid Top20 候选中把它排到第 1；
- q02、q04、q05 之前 rerank 未命中，修复后分别排第 1、第 2、第 1。

### 3.3 父子回填局部窗口（v3 -> v4）

#### 方案

不再把整节作为父块直接回填，而是在同一 `parent_id` 章节内，以命中的 child 为锚点，在其相邻 child 中左右扩展，选择连续的局部父块窗口：

- 默认最多 2 页；
- 默认正文不超过 2000 字符；
- 只按整块 child 选择和排除，不对文本做字符级截断，不会把某个 chunk 的句子切一半；
- 保持检索结果排序不变，只扩展上下文。

#### 实现

`app/rag/parent.py`（评测 runner 调用）：

- `build_parent_map()` 保留每个 `parent_id` 下按 `chunk_index` 排序的 child 列表；
- 新增 `_select_parent_window()`，从命中 child 开始交替尝试向左右扩展，满足字符数和页数上限才加入；
- `backfill_results()` 返回局部窗口的 `parent_text`、`parent_pages`、`parent_chunk_count`、`parent_chunk_indices`；找不到父块或命中 child 时用 child 自身兜底；
- 父子回填纯逻辑已从 `app/eval/retrieval/runner.py` 下沉到 `app/rag/parent.py`，供后续 Agent 检索工具复用。

#### 父子回填对比（v4）

| 方法 | child Top1 | child Top3 | child MRR | parent 覆盖 Top1 | parent 覆盖 Top3 | parent 覆盖 MRR | 平均父块页数 | 平均父块字符数 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| dense | 70.0% | 80.0% | 77.5% | 80.0% | 90.0% | 85.0% | 1.82 | 1469 |
| bm25 | 40.0% | 90.0% | 65.0% | 50.0% | 90.0% | 70.0% | 1.88 | 1556 |
| hybrid | 50.0% | 80.0% | 67.0% | 70.0% | 80.0% | 77.0% | 1.86 | 1510 |
| rerank | 80.0% | 100.0% | 90.0% | 80.0% | 100.0% | 90.0% | 1.84 | 1488 |

对比 v3 的整节父块：

```text
v3 平均父块：42~55 页 / 4.1 万~5.2 万字符
v4 平均父块：1.82~1.88 页 / 1469~1556 字符
```

规模降低约 97%，从不可用变为可实际放入上下文。结论：

- 对 dense、BM25、hybrid，局部窗口带来约 5~10 个百分点的覆盖收益；
- 对 rerank 没有额外排序收益（child Top3 已经是 100%），价值在于为 LLM 补充邻近上下文，而不是提升命中排名；
- 之前整节父块接近 100% 的覆盖是虚高口径，不能作为有效结论。

### 3.4 暂未做的优化

以下方向已验证过思路，但本次没有继续调整：

- **hybrid 权重 / k / candidate_k**：当前保持默认 `dense_weight=1.0`、`bm25_weight=1.0`、`k=60`、`candidate_k=20`。hybrid 单路在 10 条样本上低于 dense，主要原因是等权 RRF 会奖励双路同时出现的中等排名候选；曾评估过调大 dense 权重、降低 k、增大 candidate_k 的方向，但样本只有 10 条，容易过拟合，且最终链路以 rerank 结果为准，暂不为了报告好看而调权；
- **更小的固定 parent_id 粒度**：目前局部窗口已下沉到 `app/rag/parent.py`，但仍是在回填时按命中 child 动态截取，`parent_id` 仍表示整节；后续如有需要再考虑更小的持久化父块粒度。

### 3.5 查询改写（Query Transformation）

#### 方案

查询改写位于 `app/rag/query_transform.py`，在 retrieve 节点调用 `search_disclosures` 之前执行，目标是修复口语化、省略指代、简称公司和复合问题的召回问题：

- **清晰问题不改写**：已包含公司全称、明确年份与单一标准主题的问题直接返回原文，不改变原有检索 query 与调用次数；
- **规则改写（默认启用）**：上下文补全（`code -> STOCK_POOL` 公司全称、问题缺失年份时补充 `time_scope` 年份）、口语词扩展到披露标准术语（赚钱/卖了多少/分红/研发/发电/专利等）、指代词（它/这家公司）沿用已解析公司；
- **复合问题拆子查询**：问题识别到多个主题且主题间存在连接词/分隔符时，拆出 `公司 年份 标准主题` 形式子查询，单次最多 1 条主查询 + 2 条子查询；
- **可选 LLM 改写**：`QUERY_TRANSFORM_LLM_ENABLED=true` 时对模糊/复合问题调用一次 LLM 输出 1~3 条查询；校验输出不能引入原问题与上下文之外的年份、股票代码、数字或股票池公司名，任何失败回退规则改写；
- **进程内缓存**：`QueryRewriteCache` 按问题 + `code/codes` + `year` + LLM 开关做 LRU + TTL 缓存（默认 256 条 / 1800 秒），LLM 失败回退结果不缓存，命中不重复计费；
- **检索预算**：单公司主查询 Top5，每条子查询 Top3，合并去重后最多 8 条；多公司问题每家只执行主查询，不展开子查询；子查询失败只记告警并降级。

#### 改写前后对比（v5，模糊问法评测集）

评测集：`app/eval/retrieval/fuzzy_set.json`，12 条模糊问法（10 条单主题 + 2 条双主题复合问题），沿用 `retrieval_set.json` 已验证的期望页；带评测项 `code` 公司过滤，与 Agent 运行时一致；规则改写模式（LLM 默认关闭）。评测脚本：`app/eval/retrieval/query_transform_eval.py`，报告：`app/eval/retrieval/reports/retrieval_report_query_transform_v3.md`（v1/v2 为历史版本）。

| 方法 | Top1 | Top3 | MRR |
|---|---:|---:|---:|
| baseline（原问题，Top5） | 58.3% | 75.0% | 68.8% |
| rewritten（主改写查询，Top5） | 58.3% | 100.0% | 77.8% |
| merged（多查询合并，Top8） | 58.3% | 100.0% | 77.8% |

逐条变化（首次命中排名，越小越好）：

- f07「长电去年发了多少电？」：未命中 → 第 1 名（简称补全 + 发电量术语扩展）；
- f10「中芯国际去年卖了多少钱？」：未命中 → 第 1 名（“卖了多少”扩展为营业收入）；
- f04「茅台酒去年卖了多少？」：第 4 名 → 第 3 名；
- f02「神华去年赚钱能力怎么样？」：保持第 1 名（“赚钱能力”最初扩展 4 个术语时曾掉到未命中，收窄为“净利润 + 加权平均净资产收益率”后恢复）；
- f08「长电分红每10股给多少钱？」：第 1 名 → 第 2 名（轻微回退，术语仍命中 Top3）；
- f11、f12 为复合问题，拆出 2 条子查询并完成合并；当前模糊集 Top1 已基本命中，merged 与 rewritten 首次命中排名一致。

结论：规则改写把模糊问法集的 Top3 从 75.0% 提升到 100.0%（+25.0 个百分点），MRR 从 68.8% 提升到 77.8%（+9.0 个百分点），Top1 持平（58.3%）。改写对缺失公司名/口语术语的问题收益明显，但术语数量与顺序会影响 rerank 排序（f02、f08），后续扩展需配合对比评测避免过拟合。

### 3.6 运行口径检索评测（当前项目）

全库压测 `retrieval_report_v5.md` 使用 `code=None`、`year=None`，在 20 家公司、2020~2025 共 41,546 个 chunk 中测试四种检索方法的排序能力，属于算法压力测试，不代表 Agent 实际运行效果。Agent 实际运行会先由 `parse_params` 解析公司代码、年份或时间范围，再由 `retrieve` 按公司/年份过滤，并进入多年度、多公司分支和查询改写链路，因此新增一套运行口径评测：

- 评测集：`app/eval/retrieval/runtime_set.json`，共 28 条，覆盖 20 家公司、2020~2025 年、单公司显式年份、默认最新年报、多年度趋势（显式区间、近 3 年、上市以来、默认趋势）、模糊问法和多公司对比；
- 执行器：`app/eval/retrieval/runtime_runner.py`，按真实 `parse_params → retrieve` 链路执行，不把金标代码/年份强行注入检索；解析规则默认开启、LLM 改写默认关闭，只消耗 DashScope Embedding / Rerank 与 Qdrant；
- 报告：`app/eval/retrieval/reports/retrieval_report_runtime_v4.md`（28 条最终评测，包含金标补全、简称解析、答案页提示和多年度 Top3/全局名额分配）；`retrieval_report_runtime_v3.md` 为金标核对后版本，`retrieval_report_runtime_v2.md` 为初版金标结果，`retrieval_report_runtime_v1.md` 为旧 10 条检索集在同一运行口径下的快速对照（Top1 80.0%、Top3 100.0%、MRR 88.3%）；
- 金标核对：保留全部 28 条自然问法不变，逐题核对返回页面，将同一份年报中直接披露答案的其他有效页面（合并利润表、营业收入附注、经营情况讨论、产销表等）补入 `expected`；母公司报表、分部表、子公司业务附注等不能直接回答问题的页面不纳入金标。

正式运行口径结果（28 条）：

| 指标 | 结果 |
|---|---:|
| 公司代码解析正确率 / 年份解析正确率 / 两者均正确 | 100.0% / 100.0% / 100.0% |
| 单公司单年题（22 条）：Top1 / Top3 / MRR@5 / 检索通过率 | 86.4% / 100.0% / 92.4% / 100.0% |
| 多年度题（4 条）：逐年平均命中率 / 全部年份通过率 | 91.7% / 75.0% |
| 多公司题（2 条）：逐公司平均命中率 / 全部公司通过率 | 100.0% / 100.0% |
| 总体检索通过率 / 完整通过率（解析正确且检索通过） | 96.4% / 96.4% |

失败与观察：

- 简称解析（“神华”“长电”等受控别名）已补齐，28 题公司与年份解析正确率均为 100%；r25 解析和检索均通过；
- 单公司单年题由答案页口径提示（通用“营业收入是多少”补充主要会计数据/合并利润表；“主要业务是什么”补充报告期内公司从事的主要业务/主营业务）与金标补全共同提升到 Top1 86.4%、Top3 100.0%、MRR 92.4%；剩余 3 道非 Top1 题目为 r03 第 2、r10 第 2、r11 第 3，检索均命中；
- 多年度题 r23「长江电力上市以来营业收入是多少？」在 2022、2023 两个年份未在逐年检索结果中命中期望页（4/6）；原因是答案页提示词改变了当年排序，期望页排到第 3 后被更高分的全局备选页挤掉；其余三题多年度全部年份通过；
- 多年度检索已调整为每年 Top3 候选，并在每年保底 1 条后按 rerank 分数全局选择剩余名额（总数上限仍为 8 条）；r23 保留为已知优化项，不为单题增加额外分支；
- 运行口径与全库压测指标不可直接对比：前者按解析公司和年份过滤后衡量实际体验，后者保留为检索算法压力测试基线；
- 全库压测与运行口径评测分开维护：压测保留 `retrieval_report_v{N}.md`，运行口径使用 `retrieval_report_runtime_v{N}.md`。

## 4. 优化结果总览

| 版本 | 优化内容 | 方法 | Top1 | Top3 | MRR | Hit@5 |
|---|---|---|---:|---:|---:|---:|
| v1 | 基线 | dense | 50.0% | 50.0% | 50.0% | 50% |
| v1 | 基线 | bm25 | 40.0% | 80.0% | 56.7% | 80% |
| v1 | 基线 | hybrid | 40.0% | 40.0% | 45.0% | 60% |
| v1 | 基线 | rerank | 40.0% | 50.0% | 49.5% | 70% |
| v2 | Chunk Header 增强 | dense | 70.0% | 80.0% | 77.5% | 90% |
| v2 | Chunk Header 增强 | bm25 | 40.0% | 90.0% | 65.0% | 90% |
| v2 | Chunk Header 增强 | hybrid | 50.0% | 80.0% | 67.0% | 90% |
| v2 | Chunk Header 增强 | rerank | 40.0% | 60.0% | 52.0% | 70% |
| v3 | rerank 使用 index_text | dense | 70.0% | 80.0% | 77.5% | 90% |
| v3 | rerank 使用 index_text | bm25 | 40.0% | 90.0% | 65.0% | 90% |
| v3 | rerank 使用 index_text | hybrid | 50.0% | 80.0% | 67.0% | 90% |
| v3 | rerank 使用 index_text | rerank | **80.0%** | **100.0%** | **90.0%** | **100%** |
| v4 | 局部父块回填窗口 | dense | 70.0% | 80.0% | 77.5% | 90% |
| v4 | 局部父块回填窗口 | bm25 | 40.0% | 90.0% | 65.0% | 90% |
| v4 | 局部父块回填窗口 | hybrid | 50.0% | 80.0% | 67.0% | 90% |
| v4 | 局部父块回填窗口 | rerank | 80.0% | 100.0% | 90.0% | 100% |
| v5 | 查询改写（模糊问法集，规则） | baseline | 58.3% | 75.0% | 68.8% | — |
| v5 | 查询改写（模糊问法集，规则） | rewritten | 58.3% | 100.0% | 77.8% | — |
| v5 | 查询改写（模糊问法集，规则） | merged | 58.3% | 100.0% | 77.8% | — |

v3/v4 的 child-only 指标一致，v4 只改变父子回填的上下文窗口和覆盖口径。v5 使用独立的 12 条模糊问法评测集与 `code` 公司过滤口径，指标不与 v1~v4（10 条清晰评测集、`code=None` 全库检索）直接跨集比较。

## 5. 结论与经验

1. **Chunk Header 是当前投入产出比最高的优化**。把公司名、股票代码、年份、章节标题拼进 `index_text`，不增加复杂的模型或算法，就修复了“正文没有公司名导致召不回”的问题，dense MRR 从 50.0% 提升到 77.5%，hybrid Hit@5 从 60% 提升到 90%。
2. **索引文本的收益取决于是否重建索引**。只改代码里的 `build_index_text` 不会自动改变 Qdrant 向量；必须确保 embedding 和 BM25 都使用新的 `index_text`，否则召回路和重排路的数据口径不一致。
3. **Rerank 的输入质量非常关键**。dense/BM25 已经看到 Header，而 rerank 只看裸 `text` 时，重排结果会变差；把 `index_text` 透传到 rerank 后，rerank 从 40%/60%/52% 提升到 80%/100%/90%。
4. **RRF 需要针对数据调参，但不能在小样本上过拟合**。等权 RRF 在 dense 更强时会压低单路第一名；后续如果继续优化 hybrid，应同时考虑权重、`k`、候选集并集等方案，并在更大评测集上验证。
5. **父子回填是上下文补充手段，不是排序优化手段**。整节回填覆盖虚高且长度不可用；局部窗口（约 1.8 页 / 1500 字符）对弱召回方法有有限覆盖收益，对已经达到 Top3 100% 的 rerank 没有额外排序收益。
6. **评测集仍偏小**。当前 10 条清晰查询 + 12 条模糊问法，单条查询会让 Top1/Top3 明显变化；后续应继续扩展并在扩展集上复核优化结论。
7. **查询改写对模糊问法收益明显，但要控制扩词规模**。规则改写让模糊问法集 Top3 从 75.0% 提升到 100.0%、MRR 提升 9.0 个百分点；扩词过多或顺序不当会稀释关键术语（f02 首轮 4 个术语反而掉出 Top5，收窄后才恢复），因此改写规则需要配套对比评测验证。

## 6. 后续可选优化

- 运行口径评测集已扩充到 28 条；全库压测的 10 条清晰查询仍可继续扩充，覆盖更多问题类型和困难否定/对比查询；
- 针对运行口径仍存在的 r23 长江电力多年度 2022、2023 年漏检问题，评估多年度问题的答案页提示策略；简称解析已补齐；
- 评估 `dense_weight`、`bm25_weight`、`k`、`candidate_k`，或让 rerank 直接重排 `dense topN ∪ BM25 topN` 候选，解决 hybrid 丢掉单路第一名的问题；
- Agent 拼接上下文时，对多个命中结果回填的局部父块按 `parent_id`/窗口去重，减少重复上下文；
- 在更多模糊问法样本上评估 `QUERY_TRANSFORM_LLM_ENABLED=true` 的 LLM 改写效果，并与规则改写做对比。

## 7. 相关文件与复现

### 相关文件

- 检索核心：`app/rag/retriever.py`、`app/rag/bm25.py`、`app/rag/hybrid.py`、`app/rag/reranker.py`、`app/rag/parent.py`、`app/rag/query_transform.py`、`app/rag/chunk_store.py`、`app/rag/chunker.py`、`app/rag/indexer.py`
- 查询改写接入：`app/agent/nodes/retrieve.py`、`app/agent/state.py`、`app/agent/graph.py`、`app/config.py`
- 元数据与下载：`app/data/annual_reports.py`、`app/data/disclosures.py`、`scripts/build_chunks.py`、`scripts/export_chunks.py`、`scripts/download_disclosure.py`
- 评测与报告：`app/eval/retrieval/retrieval_set.json`、`app/eval/retrieval/runner.py`、`app/eval/retrieval/runtime_set.json`、`app/eval/retrieval/runtime_runner.py`、`app/eval/retrieval/fuzzy_set.json`、`app/eval/retrieval/query_transform_eval.py`、`app/eval/retrieval/reports/retrieval_report_v1.md` ~ `app/eval/retrieval/reports/retrieval_report_v5.md`、`app/eval/retrieval/reports/retrieval_report_runtime_v1.md` ~ `retrieval_report_runtime_v4.md`、`app/eval/retrieval/reports/retrieval_report_query_transform_v1.md` ~ `retrieval_report_query_transform_v3.md`
- 单元测试：`tests/rag/test_rag_chunk.py`、`tests/rag/test_retriever.py`、`tests/rag/test_reranker.py`、`tests/rag/test_indexer.py`、`tests/rag/test_bm25.py`、`tests/rag/test_hybrid.py`、`tests/rag/test_parent.py`、`tests/rag/test_query_transform.py`、`tests/eval/test_retrieval_runner.py`、`tests/eval/test_runtime_retrieval_runner.py`、`tests/eval/test_query_transform_eval.py`

### 复现命令

运行完整检索评测（会调用 DashScope embedding / rerank 并生成下一个版本报告，不覆盖旧报告）：

```bash
python -m app.eval.retrieval.runner
```

运行口径检索评测（走真实 parse_params → retrieve 链路，会调用 DashScope embedding / rerank 并生成新的 runtime 版本报告）：

```bash
python -m app.eval.retrieval.runtime_runner
# 用旧 10 条检索集做运行口径快速对照：
python -m app.eval.retrieval.runtime_runner --set app/eval/retrieval/retrieval_set.json
```

运行查询改写对比评测（模糊问法集，会调用 DashScope embedding / rerank 并生成下一个版本报告）：

```bash
python -m app.eval.retrieval.query_transform_eval
python -m app.eval.retrieval.query_transform_eval --use-llm   # 可选：启用 LLM 改写对比
```

运行单元测试：

```bash
python -m pytest -q
```

更完整的索引重建、数据导出和排错命令见 [data-rag-operations.md](data-rag-operations.md)。
