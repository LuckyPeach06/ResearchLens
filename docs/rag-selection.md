# RAG 方案选型

本文说明研镜 ResearchLens 为什么采用当前的 RAG 组合，以及为什么暂时不采用其他常见方案。实际优化过程、评测数据和结论见 [rag-optimization.md](rag-optimization.md)。

相关文档：

- 系统架构：[architecture.md](architecture.md)
- 数据源与 PDF 口径：[data-notes.md](data-notes.md)
- RAG 优化记录：[rag-optimization.md](rag-optimization.md)
- 数据层到 RAG 操作手册：[data-rag-operations.md](data-rag-operations.md)

## 1. 结论

当前采用：

> **结构感知 + 递归切块 + 完整 Chunk Header（公司名/代码/年份/章节标题） + dense 检索 + BM25/RRF 混合检索 + Rerank + 页码引用 + 局部父块回填。**

暂不启用：

- Query Transformation：已实现规则改写（公司全称/年份补全、口语术语扩展、子查询拆解）、可选 LLM 改写防漂移、进程内缓存，并完成模糊问法对比评测；更大规模评测集仍可继续扩充；
- Semantic Chunking、Knowledge Graph、Self-RAG、CRAG、Feedback Loop 等更重的方案。

一句话：

> **先把“可解释、可评测、能回溯页码”的主链路跑通，再按评测结果加增强项。**

## 2. 项目约束

- 5–30 家 A 股公司，每家约 3 年年报；
- 单份年报约 300 页，当前 601088 年报 310 页、约 409 个 chunk；
- 语料规模较小，当前 20 家公司 2020~2025 年报共 41,546 个 chunk，不是百万级文档；
- 需要页码引用，回答必须能回溯到原文；
- 项目目标：可解释、可复现、可演示，不追求过度工程；
- 已有技术栈：pdfplumber、DuckDB、Qdrant、BM25、LangGraph、DeepSeek、DashScope embedding / rerank。

## 3. 采用的方案

| 层 | 采用方案 | 为什么 |
|---|---|---|
| PDF 解析 | pdfplumber 按页抽取 | 文本型年报足够；能保留页码；不引入 OCR 复杂度 |
| 切块 | 结构感知 + 递归切块 | 年报有 `第X节` 结构；按页保留引用；长段落递归拆到 1000 字符 |
| 块增强 | 完整 Chunk Header | 把公司名、股票代码、年份和 `section` 标题拼到 `index_text` 前，低成本提升召回 |
| 向量检索 | text-embedding-v4 + Qdrant | 语义召回；1024 维；与项目现有栈一致 |
| 关键词检索 | jieba + BM25 | 抓代码、专有名词、财务科目等精确词 |
| 融合 | RRF | 不用调分数，直接把两路排名融合；当前等权、`k=60` |
| 重排 | Rerank（gte-rerank-v2） | 对 `candidate_k` 候选精排，使用 `index_text` 保留 Header 语义，提升 Top1/Top3 |
| 引用 | `doc_id + code + page + chunk_index` | 每个 chunk 可回溯到原文页码 |
| 校验 | verify 数字/引用 | 防止编造数字和无效引用（已实现：verify 节点数字回查 + 引用校验） |
| 父子回填 | 章节内局部父块窗口 | 以命中 child 为锚点，最多 2 页 / 2000 字符，避免整节回填过长 |
| 查询改写 | 已实现 | 规则补全/术语扩展/子查询拆解/可选 LLM/缓存；见 rag-optimization.md 3.5 |

### 3.1 切块策略

```text
PDF 页文本
  → 去页眉页脚/目录
  → 按第X节识别 section
  → 页内按段落 → 行 → 字符递归切
  → chunk 不跨页，单块 ≤ 1000 字符
```

每个 chunk 保留：

```text
doc_id / code / company_name / report_year /
page / chunk_index / section / parent_id / text / index_text
```

`parent_id` 用于标记所属章节；父子回填时在章节内按命中 child 截取局部窗口，不直接返回整节。

### 3.2 Chunk Header

入库和向量化时使用：

```text
【中国神华 601088 2025年 第四节 管理层讨论与分析】
...chunk 正文...
```

完整 Header 按“公司名 股票代码 年份 章节标题”的顺序生成，由 `app/rag/chunk_store.py` 的 `build_chunk_header()` 统一维护；`indexer` 会校验 `index_text` 首行与 chunk 元数据生成的 Header 完全一致。

原始 `text` 仍保留正文，引用时展示正文；`section`、`company_name`、`report_year` 单独存储，便于：
- 向量化时补充公司、年份和章节语义；
- BM25 时增加公司名、代码、年份和章节关键词；
- 回答时展示“第几节、第几页”。

### 3.3 为什么页码优先

年报问答经常需要“这句话在哪一页”。如果 chunk 跨页，页码引用会变成范围，难以精确回溯。因此当前策略是：

- 结构可以跨页，但 chunk 不跨页；
- `page` 是硬字段；
- 局部父块窗口可能跨页，回填时保留 `parent_pages` 列表，引用仍以命中 child 的页码为准。

### 3.4 BM25 分词方案

BM25 的索引文本直接使用 chunk 的 `index_text`（含完整 Chunk Header），这样公司名、股票代码、年份和章节标题也参与关键词匹配。

分词流程：

```text
chunk.index_text
  -> jieba.load_userdict(app/rag/finance_dict.txt)
  -> jieba.lcut_for_search()
  -> 过滤空白、纯标点和停用词
  -> tokens
```

- **自定义词典**：使用项目自建的 `app/rag/finance_dict.txt`，覆盖公司名、股票代码、年报高频财务科目和业务关键词，控制在约 100–300 词；不直接加载搜狗、CaCl2 等大型外部词库，避免噪声、许可证和维护问题。
- **停用词**：使用轻量的 `app/rag/stopwords.txt`，主要过滤“的、了、和、是”等通用虚词、疑问词以及标点/空白；年份、股票代码、财务科目、业务术语和公司名保留。
- **BM25 参数**：使用 `BM25Okapi(k1=1.5, b=0.75)`；后续通过检索评测再调整。
- **维护方式**：根据检索评测中漏召回的查询补充词典；词表变化后重新构建索引。外部大型词库只作为候选词参考，不直接整包进入项目。

## 4. 方案取舍

| # | 方案 | 判断 | 原因 |
|---|---|---|---|
| 1 | Simple RAG（固定长度） | 不用 | 当前结构切块已优于它；固定硬切会切断表格和句子 |
| 2 | Semantic Chunking | 暂不用 | 年报表格多，语义边界不稳定；LLM/Embedding 切块成本和不确定性高 |
| 3 | Small-to-Big | 采用（局部窗口） | 评测发现整节父块过长，改为章节内 2 页 / 2000 字符局部窗口 |
| 4 | Context Enriched | 备选 | 邻居扩展成本低；当前局部父块窗口已覆盖该思路 |
| 5 | Chunk Header | 采用 | 成本最低、收益直接；和公司名、代码、年份、`section` 元数据天然匹配 |
| 6 | Document Augmentation | 暂不用 | 每个 chunk 生成问题，LLM 成本高、索引膨胀 |
| 7 | Query Transformation | 已实现 | 对口语化/简称/多主题问题有效，已配缓存与模糊问法对比评测 |
| 8 | Rerank | 采用 | 企业落地高性价比；初筛后精排，直接提升 TopK |
| 9 | Sentence Window | 暂不用 | 和 #3/#4 重叠，当前不需要多套上下文扩展 |
| 10 | Context Compression | 暂不用 | 多一次 LLM 调用；财务数字有被压缩丢失的风险 |
| 11 | Feedback Loop | 不适用 | 没有真实用户和反馈数据 |
| 12 | Self-RAG | 暂不用 | 自反思链路复杂；先保证基础检索和评测可复现 |
| 13 | Knowledge Graph RAG | 暂不用 | 实体/关系抽取成本高；5–30 家公司不值得建图 |
| 14 | Hierarchical Index | 暂不用 | 面向百万级文档；当前语料只有几千 chunk |
| 15 | HyDE | 备选 | 能缓解词汇不匹配；但会引入假设答案和额外 LLM 成本 |
| 16 | Hybrid Search | 采用 | 向量 + BM25 互补；RRF 融合是当前主线 |
| 17 | CRAG | 暂不用 | 需要外部 web 搜索和纠错链路；项目没有 web 检索工具 |

## 5. 为什么不做“全家桶”

每加一层都会带来：

- 额外 LLM 调用和延迟；
- 额外存储和索引；
- 更多评测维度；
- 更难解释的失败原因。

当前实现优先保证：

1. 检索能返回正确页码；
2. 回答能引用原文；
3. 评测能复现；
4. 方案能清楚解释、维护和复现。

第一轮检索评测后的实际取舍和指标变化见 [rag-optimization.md](rag-optimization.md)。

## 6. 落地顺序

| 顺序 | 阶段 | 内容 |
|---|---|---|
| 1 | 文档解析与切块 | 结构感知清洗 + 递归切块，写入 `section/parent_id` |
| 2 | chunk 落库 | JSONL/结构化存储，带公司名、年份、`section/parent_id` |
| 3 | 向量化 | 完整 Chunk Header 拼入 `index_text` 后 embedding |
| 4 | dense 检索 baseline | child-only 检索，返回页码 |
| 5 | 混合检索与重排 | BM25 + RRF + Rerank（透传 `index_text`） |
| 6 | 检索评测与父子回填 | 评测 Top1/Top3/MRR；对比 child-only 与局部父块窗口 |
| 7 | 查询改写（待评估） | Query Transformation（查询改写/子问题拆解） |

## 7. 评测口径

- 检索集：10 条 query + 期望 `doc/page`；
- 指标：Top1、Top3、MRR、Hit@5；父子回填另有父块覆盖口径；
- 对比：dense / BM25 / hybrid / rerank / 父子回填；
- 评测报告：全库压测 `app/eval/retrieval/reports/retrieval_report_vN.md`、运行口径 `app/eval/retrieval/reports/retrieval_report_runtime_vN.md`（按版本增量生成，不覆盖历史版本）；
- Query Transformation 已对比“改写前/改写后/多查询合并”，结果见 rag-optimization.md 3.5 与 retrieval reports；
- 详细评测口径和当前结论见 [rag-optimization.md](rag-optimization.md)，操作步骤见 [data-rag-operations.md](data-rag-operations.md)。

## 8. 已知风险

- 页脚格式不同：目前已兼容纯数字、“第X页”、“X/Y”、“Page X of Y”等格式；换新公司后仍需抽样验证。
- 目录页：当前用“目录 + 点线行”识别；换公司后要验证。
- 表格：pdfplumber 抽的是文本行，复杂表格结构可能丢失；后续可单独做表格解析。
- 父子回填：局部窗口默认最多 2 页 / 2000 字符，可能漏掉窗口外相邻上下文；窗口边界按整块 child 选择，不做字符级截断。
- Chunk Header：加入公司名、代码、年份、章节标题后索引文本变长，需关注索引成本和语义稀释。
- RRF 融合：当前等权 `k=60`，在部分查询上会压低单路第一名；后续可在更大评测集上调整权重或候选集策略。
