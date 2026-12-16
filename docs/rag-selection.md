# RAG 方案选型

本文说明研镜 ResearchLens 为什么采用当前的 RAG 组合，以及为什么暂时不采用其他常见方案。

相关文档：

- 系统架构：[architecture.md](architecture.md)
- 数据源与 PDF 口径：[data-notes.md](data-notes.md)

## 1. 结论

当前采用：

> **结构感知 + 递归切块 + Chunk Header + dense 检索 + BM25/RRF 混合检索 + Rerank + 页码引用。**

暂不启用：

- 父子分块回填（Small-to-Big）：先预留 `parent_id`，等 baseline 评测后再决定；
- Query Transformation：先做 dense + hybrid + rerank，再决定是否加查询改写；
- Semantic Chunking、Knowledge Graph、Self-RAG、CRAG、Feedback Loop 等更重的方案。

一句话：

> **先把“可解释、可评测、能回溯页码”的主链路跑通，再按评测结果加增强项。**

## 2. 项目约束

- 5–30 家 A 股公司，每家约 3 年年报；
- 单份年报约 300 页，当前 601088 年报 310 页、约 410 个 chunk；
- 语料规模小，不是百万级文档；
- 需要页码引用，回答必须能回溯到原文；
- 项目目标：可解释、可复现、可演示，不追求过度工程；
- 已有技术栈：pdfplumber、DuckDB、Qdrant、BM25、LangGraph、DeepSeek。

## 3. 采用的方案

| 层 | 采用方案 | 为什么 |
|---|---|---|
| PDF 解析 | pdfplumber 按页抽取 | 文本型年报足够；能保留页码；不引入 OCR 复杂度 |
| 切块 | 结构感知 + 递归切块 | 年报有 `第X节` 结构；按页保留引用；长段落递归拆到 1000 字符 |
| 块增强 | Chunk Header | 把 `section` 标题拼到入库/向量化文本前，低成本提升召回 |
| 向量检索 | text-embedding-v4 + Qdrant | 语义召回；1024 维；与项目现有栈一致 |
| 关键词检索 | jieba + BM25 | 抓代码、专有名词、财务科目等精确词 |
| 融合 | RRF | 不用调分数，直接把两路排名融合 |
| 重排 | Rerank | 初筛 Top50 后精排，提升 Top1/Top3 |
| 引用 | `doc_id + code + page + chunk_index` | 每个 chunk 可回溯到原文页码 |
| 校验 | verify 数字/引用 | 防止编造数字和无效引用 |
| 父子回填 | 预留 `parent_id`，暂不实现 | 先用评测证明是否需要；避免提前增加存储和引用复杂度 |
| 查询改写 | 暂不实现 | 先用原问题跑 baseline；等检索评测后再评估 |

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
doc_id / code / page / chunk_index / section / parent_id / text
```

`parent_id` 当前只用于标记所属章节，不做父块回填。

### 3.2 Chunk Header

入库和向量化时使用：

```text
【第四节 管理层讨论与分析】
...chunk 正文...
```

原始 `text` 仍保留正文，引用时展示正文；`section` 单独存储，便于：
- 向量化时补充章节语义；
- BM25 时增加章节关键词；
- 回答时展示“第几节、第几页”。

### 3.3 为什么页码优先

年报问答经常需要“这句话在哪一页”。如果 chunk 跨页，页码引用会变成范围，难以精确回溯。因此当前策略是：

- 结构可以跨页，但 chunk 不跨页；
- `page` 是硬字段；
- 父子回填以后如果需要跨页父块，再单独记录 `page_start/page_end`。

### 3.4 BM25 分词方案

BM25 的索引文本直接使用 chunk 的 `index_text`（含 Chunk Header），这样章节标题也参与关键词匹配。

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
| 3 | Small-to-Big | 评测后再用 | 方向正确；先预留 `parent_id`，等检索评测证明收益 |
| 4 | Context Enriched | 备选 | 邻居扩展成本低；如果父子回填不做，可用它替代 |
| 5 | Chunk Header | 采用 | 成本最低、收益直接；和 `section` 元数据天然匹配 |
| 6 | Document Augmentation | 暂不用 | 每个 chunk 生成问题，LLM 成本高、索引膨胀 |
| 7 | Query Transformation | 评测后再用 | 对口语化问题有效；需要缓存和评测，等 baseline 后评估 |
| 8 | Rerank | 采用 | 企业落地高性价比；初筛后精排，直接提升 TopK |
| 9 | Sentence Window | 暂不用 | 和 #4/#3 重叠，当前不需要三套上下文扩展 |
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

当前阶段优先保证：

1. 检索能返回正确页码；
2. 回答能引用原文；
3. 评测能复现；
4. 方案能清楚解释、维护和复现。

等检索评测完成，再决定：

- 是否启用父子回填；
- 是否加 Query Transformation；
- 是否需要 Context Compression。

## 6. 落地顺序

| 顺序 | 阶段 | 内容 |
|---|---|---|
| 1 | 文档解析与切块 | 结构感知清洗 + 递归切块，预留 `section/parent_id` |
| 2 | chunk 落库 | JSONL/结构化存储，带 `section/parent_id` |
| 3 | 向量化 | Chunk Header 拼入 embedding 文本 |
| 4 | dense 检索 baseline | child-only 检索，返回页码 |
| 5 | 混合检索与重排 | BM25 + RRF + Rerank |
| 6 | 检索评测与父子回填 | 评测 Top1/Top3/MRR；对比 child-only 与 parent 回填 |
| 7 | 查询改写 | Query Transformation（查询改写/子问题拆解） |

## 7. 评测口径

- 检索集：10 条 query + 期望 `doc/page`；
- 指标：Top1、Top3、MRR；
- 对比：dense / hybrid / rerank / 父子回填；
- Query Transformation 单独对比“改写前/改写后”；
- 结论写进 `eval/retrieval_report.md`，能解释收益来源。

## 8. 已知风险

- 页脚格式不同：当前只支持纯数字页码；其他公司可能是“第X页”“X/Y”“Page X of Y”，多公司批量接入时要参数化，必要时用 pdfplumber 坐标判断页面底部。
- 目录页：当前用“目录 + 点线行”识别；换公司后要验证。
- 表格：pdfplumber 抽的是文本行，复杂表格结构可能丢失；后续可单独做表格解析。
- 父子回填：父块可能跨页、可能超上下文，必须用评测控制。
- Chunk Header：章节标题过长会稀释正文语义，后续可限制标题长度。
