# 数据层到 RAG 操作手册

本文是 ResearchLens 从数据层到 RAG 检索层的完整操作手册，覆盖：

- 运行环境与 `.env` 配置；
- DuckDB 行情/财务数据下载、质检和补数；
- 巨潮年报 PDF 下载、切块和 Chunk JSONL 导出；
- BM25 索引与 Qdrant 向量索引构建；
- dense 检索 demo、检索评测与父子回填；
- 常见变更场景的操作顺序和排错方法。

相关文档：

- [系统架构](architecture.md)
- [数据源与口径](data-notes.md)
- [数据加载日志与重试](data-load-log.md)
- [RAG 方案选型](rag-selection.md)
- [RAG 优化记录](rag-optimization.md)
- [脚本说明](../scripts/README.md)

## 1. 环境准备

### 1.1 Python 与依赖

项目要求 Python 3.12+，依赖统一记录在 `requirements.txt`：

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

所有命令默认在项目根目录 `D:\Work\ResearchLens` 下执行。

### 1.2 配置 `.env`

复制示例文件并填写本地密钥：

```bash
copy .env.example .env
```

关键配置项：

| 变量 | 用途 | 是否必填 |
|---|---|---|
| `LLM_API_KEY` | DeepSeek 或其他 OpenAI 兼容 LLM Key | 编排层需要（router 兜底、compose 答案生成、memory 摘要；运行完整图或 `demo_chat.py` 时必须） |
| `LLM_BASE_URL` | LLM 接口地址，默认 DeepSeek | 否 |
| `LLM_MODEL_ID` | 默认模型 | 否 |
| `EMBED_API_KEY` | DashScope Embedding Key | RAG 向量化/检索需要 |
| `EMBED_BASE_URL` | DashScope OpenAI 兼容端点地址 | RAG 需要 |
| `EMBED_MODEL` | 默认 `text-embedding-v4` | 否 |
| `QDRANT_URL` | Qdrant Cloud 地址 | RAG 需要 |
| `QDRANT_API_KEY` | Qdrant API Key | RAG 需要 |
| `QDRANT_COLLECTION` | 集合名，默认 `research_lens_docs` | 否 |
| `RERANK_API_KEY` | DashScope Rerank Key，可留空 | 否；为空回退 `EMBED_API_KEY` |
| `RERANK_BASE_URL` | DashScope text-rerank 完整地址 | 否 |
| `RERANK_MODEL` | 默认 `gte-rerank-v2` | 否 |

约束：

- `.env` 是唯一密钥位置，不提交 Git，不写进代码、文档或日志；
- `data/` 目录整体不进入 Git，包括 DuckDB、PDF、chunk JSONL 和 sidecar。

### 1.3 运行前基线检查

不依赖网络的测试：

```bash
python -m pytest -q
```

当前预期全部通过（具体数量以 pytest 输出为准）。

冒烟与演示脚本：

```bash
python scripts/smoke/smoke_graph.py   # LangGraph 真实图流程，需要 .env、DuckDB、Qdrant/Embedding 与 LLM
python scripts/smoke/smoke_llm.py     # LLM 连通性测试，需要 LLM Key
python scripts/demo/demo_chat.py --verbose  # 3 轮连续追问 demo，依赖同类外部服务
```

## 2. 目录与数据产物

```text
data/
├── research_lens.duckdb              # DuckDB：main 三表 + logs.data_load_log
├── pdfs/
│   ├── <code>_<publish_date>_<doc_id>.pdf
│   └── <code>_<publish_date>_<doc_id>.json   # sidecar 元数据
└── chunks/
    ├── <code>_<publish_date>_<doc_id>.jsonl  # 每行一个 chunk
    └── failures.json                          # 批量切块失败清单
```

DuckDB 表：

```text
main.stock
main.price_daily
main.financial_report
logs.data_load_log
```

Chunk JSONL 必填字段：

```text
doc_id / code / company_name / report_year /
page / section / section_index / parent_id / chunk_index /
text / index_text
```

其中：

- `text`：原始正文，用于展示和引用；
- `index_text`：用于 embedding 和 BM25 的索引文本，首行为完整 Chunk Header：

```text
【公司名 股票代码 年份 章节标题】
正文...
```

示例：

```text
【宁德时代 300750 2025年 第三节 管理层讨论与分析】
```

## 3. 全流程总览

```text
准备 .env 与依赖
  ↓
download_data.py       下载行情/财务 -> DuckDB
  ↓
check_data.py          质检财务数据
  ↓
backfill_stock_info.py 补齐 stock 缺失字段
  ↓
build_chunks.py        查询巨潮年报 -> 下载 PDF -> 切块 -> data/chunks/*.jsonl
  ↓
离线校验 JSONL（index_text / 必填字段 / Header）
  ↓
index_jsonl_files()    重新 embedding -> upsert Qdrant
  ↓
BM25                   首次检索时按 chunk JSONL 构建，进程级缓存复用（文件变化自动失效）
  ↓
demo_retrieval.py / 评测 runner 验证 dense / hybrid / rerank / 父子回填
```

## 4. 数据层操作

### 4.1 下载行情与财务数据

常用命令：

```bash
# 默认取股票池前 5 家（完整股票池可用 --limit 0）
python scripts/download_data.py

# 20 家 2020 年至今全量（含行情历史回补）
python scripts/download_data.py --limit 0 --price-start 20200101 --price-full --financial-start 20200101 --skip-eastmoney --sleep 0.2

# 指定股票代码（逗号分隔）
python scripts/download_data.py --codes 601088,600519,000858

# 本地东财持续限流时跳过东财股票信息接口
python scripts/download_data.py --codes 601088 --skip-eastmoney --sleep 0

# 只跑一家，便于调试
python scripts/download_data.py --codes 601088 --limit 1 --sleep 0
```

主要参数见 [scripts/README.md](../scripts/README.md)。

口径：

- 默认行情起点为 `20200101`，后续只补最后交易日之后的区间；`--price-full` 可用于已有公司回补 2020 年起的行情；
- 财务默认从 `20200101` 开始（覆盖 2020 年以来年度与季度报告期）；
- 单只股票失败不中断整批；
- 每次加载都会写入 `logs.data_load_log`。

### 4.2 数据质检

```bash
python scripts/check_data.py
python scripts/check_data.py --db data/research_lens.duckdb
```

检查内容：

- `financial_report` 总行数和每家公司报告期数量；
- 会计恒等式：`资产 = 负债 + 归母权益 + 少数股东权益`（容差 10,000 元）；
- 毛利率硬区间 `[-1, 1]`，负毛利单独提示但不阻断；
- 返回码：`0` 通过，`1` 数据异常或无数据，`2` 数据库/查询失败。

### 4.3 补齐 stock 缺失字段

```bash
# 补齐所有股票
python scripts/backfill_stock_info.py --all

# 只补指定股票
python scripts/backfill_stock_info.py --codes 601088,600519

# 只查看会补什么，不写库
python scripts/backfill_stock_info.py --all --dry-run
```

规则：

- 只补 `NULL` / 空字符串，不覆盖已有值；
- 不访问东财；
- 可重复运行；
- 每次补数写入 `logs.data_load_log`，`task_type='backfill_stock'`。

### 4.4 查看数据加载日志

```bash
python -c "
import duckdb
con = duckdb.connect('data/research_lens.duckdb', read_only=True)
rows = con.execute('''
    SELECT batch_id, task_type, code, status, warnings, error_message, started_at, finished_at
    FROM logs.data_load_log
    ORDER BY created_at DESC
    LIMIT 20
''').fetchall()
for row in rows:
    print(row)
con.close()
"
```

更多字段和重跑约定见 [data-load-log.md](data-load-log.md)。

## 5. 年报 PDF 与切块操作

### 5.1 单份公告 PDF 下载（可选）

一般批量切块由 `build_chunks.py` 自动查询并下载；需要手动下载单份公告时使用：

```bash
python scripts/download_disclosure.py \
  --url "http://static.cninfo.com.cn/finalpage/2026-03-31/1225064293.PDF" \
  --code 601088 \
  --title "中国神华2025年度报告" \
  --publish-date 2026-03-31 \
  --doc-id 1225064293 \
  --company-name 中国神华 \
  --report-year 2025
```

- `--company-name`、`--report-year` 为可选参数，但后续切块会要求 sidecar 包含这两个字段；建议下载年报时一并传入；
- 已存在且校验通过的 PDF 会跳过下载，`--force` 可强制重新下载；
- 输出文件为 `data/pdfs/<code>_<publish_date>_<doc_id>.pdf` 和同名 `.json` sidecar。

### 5.2 批量下载年报并导出 chunk JSONL

```bash
# 默认处理 5 家公司（代码用空格分隔）
python scripts/build_chunks.py

# 指定公司和年度（示例：20 家股票池 2020~2025 年需按年度循环）
python scripts/build_chunks.py --codes 601088 600519 --year 2025

# 20 家 × 2020~2025 年报批量生成（Bash 示例）
CODES="600519 000858 600887 300750 601012 002594 600276 000333 000651 600900 601600 600028 601857 002415 600050 601088 600309 002475 688981 000725"
for year in 2020 2021 2022 2023 2024 2025; do
  python scripts/build_chunks.py --codes $CODES --year $year
done
```

主要参数见 [scripts/README.md](../scripts/README.md)。

流程：

```text
find_annual_report()
  -> download_annual_report_pdf()（下载 PDF + 写 sidecar）
  -> extract_pages()（pdfplumber 按页抽取）
  -> build_chunks()（结构感知 + 递归切块）
  -> add_index_text()（生成完整 Chunk Header）
  -> write_chunks_jsonl()（原子写入 JSONL）
```

- 单家公司失败不会中断其他公司；
- 失败信息写入 `data/chunks/failures.json`，包含代码、阶段和错误；
- 重跑时已有 PDF 会跳过，失败公司会重新尝试。

### 5.3 从已有 PDF 重新导出单份 chunk

```bash
python scripts/export_chunks.py \
  --pdf data/pdfs/601088_2026-03-31_1225064293.pdf
```

- 默认读取 PDF 同 stem 的 `.json` sidecar；
- 默认输出到 `data/chunks/<pdf_stem>.jsonl`；
- sidecar 必须包含 `doc_id`、`code`、`company_name`、`report_year`，否则 `build_chunks()` 会报错；
- 该脚本只做本地解析和切块，不调用 embedding、不写 Qdrant、不写 DuckDB。

### 5.4 导出后离线校验

检查所有 chunk JSONL 的字段、Header 与 indexer 写入要求：

```bash
python -c "
from app.rag.chunk_store import CHUNKS_DIR, build_chunk_header, load_chunks_jsonl
from app.rag.indexer import _validate_chunk_for_index

paths = sorted(p for p in CHUNKS_DIR.glob('*.jsonl') if p.name != 'failures.json')
total = 0
for path in paths:
    chunks = load_chunks_jsonl(path)
    for idx, chunk in enumerate(chunks):
        assert chunk['index_text'].splitlines()[0].strip() == build_chunk_header(chunk)
        _validate_chunk_for_index(chunk, idx)
    total += len(chunks)
    print(path.name, len(chunks))
print('validated chunks:', total)
"
```

当前 20 家公司 2020~2025 年报共 41,546 个 chunk（120 个 JSONL），预期全部通过。

## 6. RAG 索引操作

### 6.1 BM25 索引

BM25 没有单独的持久化索引文件，但使用进程级缓存：

- `app/rag/bm25.py` 的 `load_bm25_index()` 首次调用读取 `data/chunks/*.jsonl`，用 `index_text` 分词并构建 `BM25Okapi`，之后相同文件集合（路径、mtime、大小）和参数在进程内复用缓存；文件变化会自动失效重建；
- 修改 chunk JSONL 或 `finance_dict.txt` / `stopwords.txt` 后，不需要单独的“重建 BM25”脚本，下一次 BM25 / hybrid / rerank 检索会重建并使用新数据；
- 分词使用 `app/rag/finance_dict.txt` 和 `app/rag/stopwords.txt`；需要手动清缓存时可调用 `clear_bm25_cache()`。

离线验证 BM25：

```bash
python -c "
from app.rag.bm25 import load_bm25_index
index = load_bm25_index()
print('chunks:', len(index.chunks))
for item in index.search('商品煤产量', top_k=3):
    print(item['code'], item['page'], round(item['score'], 4))
"
```

### 6.2 向量化并写入 Qdrant

前置条件：

- `.env` 已配置 `EMBED_API_KEY`、`EMBED_BASE_URL`、`QDRANT_URL`、`QDRANT_API_KEY`；
- `data/chunks/*.jsonl` 已通过上节校验；
- DashScope 账户有足够额度（当前 41,546 chunks 全量 embedding 成本以实际账单为准，建议先小批量验证配置）。

执行：

```bash
python -c "
from app.rag.indexer import index_jsonl_files
print(index_jsonl_files())
"
```

行为说明：

- 集合名取 `QDRANT_COLLECTION`，默认 `research_lens_docs`；
- 集合配置由 `ensure_collection()` 自动检查/创建：1024 维、Cosine、`code` keyword payload index；
- 按 `batch_size=10` 分批，用 `index_text` 调 DashScope `text-embedding-v4`；
- point id 由 `(doc_id, chunk_index)` 生成确定性 UUID5：

  ```text
  uuid5(NAMESPACE_URL, "research-lens:{doc_id}:{chunk_index}")
  ```

- 使用 `upsert(wait=True)` 写入，同一 chunk 重跑会覆盖同一个点，不需要清空集合；
- 返回结果包含 `collection / chunks / batches / points / files / count_matches`，正常情况下 `chunks == points` 且 `count_matches == True`。

修改了 `index_text`、Chunk Header 或切块结果后，必须重新执行该步骤，否则 Qdrant 中的向量和 payload 仍然是旧版本；BM25 会自动用新 JSONL，但 Qdrant 不会。

### 6.3 检查 Qdrant 数据

查看点数：

```bash
python -c "
from app.config import settings
from app.rag.vector_store import get_qdrant_client

client = get_qdrant_client()
result = client.count(collection_name=settings.qdrant_collection, exact=True)
print('points:', result.count)
"
```

抽查某条 point 的 payload：

```bash
python -c "
from app.config import settings
from app.rag.vector_store import get_qdrant_client
from app.rag.indexer import build_point_id

client = get_qdrant_client()
point_id = build_point_id('1225002214', 14)
records = client.retrieve(
    collection_name=settings.qdrant_collection,
    ids=[point_id],
    with_payload=True,
    with_vectors=False,
)
payload = records[0].payload
print('code:', payload['code'], 'page:', payload['page'])
print('index_text:', payload['index_text'].splitlines()[0])
"
```

## 7. 检索、评测与父子回填操作

### 7.1 dense 检索 demo

```bash
python scripts/demo/demo_retrieval.py
python scripts/demo/demo_retrieval.py --top-k 3
```

- 使用 `dense_retrieve()` 查询 Qdrant，只读不修改索引；
- 5 条样例覆盖 5 家公司，检查期望页码是否在 Top-K 中；
- 全部命中返回退出码 0，否则返回 1。

### 7.2 各检索接口快速调用

```bash
python -c "
from app.rag.retriever import dense_retrieve
from app.rag.bm25 import bm25_retrieve
from app.rag.hybrid import hybrid_retrieve
from app.rag.reranker import rerank_retrieve

query = '宁德时代主要从事哪些业务？'
print('dense:', [(r['page'], r['score']) for r in dense_retrieve(query, top_k=3)])
print('bm25 :', [(r['page'], r['score']) for r in bm25_retrieve(query, top_k=3)])
print('hybrid:', [(r['page'], r['score']) for r in hybrid_retrieve(query, top_k=3)])
print('rerank:', [(r['page'], r['rerank_score']) for r in rerank_retrieve(query, top_k=3)])
"
```

说明：

- `retrieve` / `bm25` / `hybrid` / `rerank` 返回字段对齐；
- `rerank` 结果额外带 `rerank_score` 和 `original_rank`；
- dense / BM25 / hybrid 结果都保留 `index_text`，供 rerank 使用完整 Header。

### 7.3 检索评测

评测集：`app/eval/retrieval/retrieval_set.json`（10 条查询 + 期望 `doc_id/page`）。

运行：

```bash
python -m app.eval.retrieval.runner
```

行为：

- 调用 dense、BM25、hybrid、rerank 对 10 条查询评测；
- 计算 Top1、Top3、MRR、Hit@5 和父子回填覆盖指标；
- 每次运行生成新的版本化报告 `app/eval/retrieval/reports/retrieval_report_vN.md`，不覆盖历史版本；
- 报告说明中的语料规模由实际 `data/chunks/*.jsonl` 动态统计；该口径为 `code=None`、`year=None` 的全库开放检索压力测试，不代表 Agent 实际运行效果；
- 各版本优化内容、指标对比和结论见 [rag-optimization.md](rag-optimization.md)。

运行口径检索评测（按 Agent 实际链路）：

评测集 `app/eval/retrieval/runtime_set.json`（28 条查询，覆盖 20 家公司、2020~2025 年、单公司显式年份/默认最新年报、多年度趋势、模糊问法与多公司对比）。

运行：

```bash
python -m app.eval.retrieval.runtime_runner
# 用旧 10 条检索集做运行口径快速对照：
python -m app.eval.retrieval.runtime_runner --set app/eval/retrieval/retrieval_set.json
```

行为：

- 走真实 `parse_params → retrieve` 链路，使用实际解析出的公司代码与年份检索，不注入金标代码/年份；
- 统计解析正确率、单公司单年 Top1/Top3/MRR@5、多年度逐年覆盖率、多公司覆盖率与总体通过率；
- 每次运行生成新的版本化报告 `app/eval/retrieval/reports/retrieval_report_runtime_vN.md`，不覆盖历史版本；
- 口径说明、当前结果和失败观察见 [rag-optimization.md](rag-optimization.md) 3.6。

查询改写对比评测（模糊问法集）：

评测集 `app/eval/retrieval/fuzzy_set.json`（12 条模糊问法，沿用上面 10 条清晰查询已验证的期望页）。

运行：

```bash
python -m app.eval.retrieval.query_transform_eval
python -m app.eval.retrieval.query_transform_eval --use-llm
```

行为：

- 对比原问题、改写后主查询、多查询合并（主查询 + 子查询）的 Top1/Top3/MRR；
- 每次运行生成新的版本化报告 `app/eval/retrieval/reports/retrieval_report_query_transform_vN.md`，不覆盖历史版本；
- 规则、缓存、LLM 改写与结果说明见 [rag-optimization.md](rag-optimization.md) 3.5。

### 7.4 父子回填

父子回填逻辑位于 `app/rag/parent.py`：

- `build_parent_map()`：读取 `data/chunks/*.jsonl`，按 `parent_id` 聚合同章节 child；
- `backfill_results()`：以命中的 child 为锚点，在相邻 child 中截取局部窗口；
- 默认窗口上限：2 页 / 2000 字符；
- 只选择和排除完整 child，不对文本做字符级截断；
- 输出字段：`parent_text`、`parent_pages`、`parent_chunk_count`、`parent_chunk_indices`；
- 不改变检索排序，只补充上下文。

示例：

```bash
python -c "
from app.rag.parent import build_parent_map, backfill_results
from app.rag.hybrid import hybrid_retrieve

parent_map = build_parent_map()
results = hybrid_retrieve('商品煤产量', top_k=3)
for item in backfill_results(results, parent_map):
    print(item['page'], item['parent_pages'], item['parent_chunk_count'], len(item['parent_text']))
"
```

## 8. 常见变更场景操作清单

### 8.1 修改了 Chunk Header / 切块策略 / 公司名或年份注入

1. 修改对应代码（`chunker.py`、`chunk_store.py`、`indexer.py`）并跑单元测试；
2. 重新导出 chunk JSONL：

   ```bash
   python scripts/build_chunks.py --force
   # 或对已有单份 PDF：
   python scripts/export_chunks.py --pdf data/pdfs/<文件名>.pdf
   ```

3. 执行离线校验（见 5.4）；
4. 重新 embedding 并 upsert Qdrant（见 6.2）；
5. 重新运行检索评测（见 7.3），生成新版本报告对比。

### 8.2 只修改 BM25 词典或停用词

- 修改 `app/rag/finance_dict.txt` 或 `app/rag/stopwords.txt`；
- 不需要重写 Qdrant；
- 下一次 BM25 / hybrid / rerank 检索会自动重新读取 JSONL 构建 BM25；
- 跑评测生成新版本报告对比。

### 8.3 只修改 Rerank 模型或 Rerank 逻辑

- 修改 `.env` 中的 `RERANK_MODEL` 或 `app/rag/reranker.py`；
- 不需要重建 Qdrant / BM25；
- 重新运行 `python -m app.eval.retrieval.runner` 对比新版本报告。

### 8.4 修改 Embedding 模型或向量维度

- 当前集合固定 1024 维、Cosine；
- 更换模型/维度需要同步修改 `embedding.py` 的 `EMBEDDING_DIMENSION` 和 `vector_store.py` 的 `VECTOR_SIZE`；
- 现有 collection 维度不匹配时需要重建 collection（谨慎使用 `ensure_collection(recreate=True)`），并重新执行 `index_jsonl_files()`；
- 不要只改 `.env` 而不检查维度，否则 Qdrant 会拒绝写入或查询。

### 8.5 修改评测集

- 修改 `app/eval/retrieval/retrieval_set.json`（全库压测）或 `app/eval/retrieval/runtime_set.json`（运行口径）；
- 分别运行 `python -m app.eval.retrieval.runner` 或 `python -m app.eval.retrieval.runtime_runner` 生成新版本报告；
- 全库压测默认 `code=None`、`year=None`；运行口径按 `parse_params` 解析出的公司/年份过滤。

## 9. 常见问题排查

| 现象 | 可能原因 | 处理 |
|---|---|---|
| `未配置 embed_api_key` / embedding 请求失败 | `.env` 缺少 `EMBED_API_KEY` 或 Key 无效 | 检查 `.env`，不要提交密钥 |
| DashScope 返回 403/insufficient_quota | Embedding 余额/额度不足 | 充值或等待额度恢复；查询类任务只消耗单条 query 向量 |
| `未配置 rerank_api_key` | `RERANK_API_KEY` 和 `EMBED_API_KEY` 都为空 | 配置其中之一；默认回退 `EMBED_API_KEY` |
| `Index required but not found for "code"` | Qdrant 缺少 `code` keyword payload index | 重新调用 `ensure_collection()` 或再运行索引脚本 |
| Qdrant 写入超时 | 网络慢或批量写入耗时 | 客户端 timeout 已设为 60s；直接重跑 `index_jsonl_files()`（point id 幂等覆盖） |
| chunk 校验报 `Header 与元数据不一致` | `index_text` 不是由当前 `company_name/code/report_year/section` 生成 | 用 `build_chunk_header()` 重新生成 `index_text`，或重新导出 chunk |
| `build_chunks` 报缺少 `company_name/report_year` | sidecar 是旧版本，或导出脚本没有注入 | 补 sidecar 字段，或用 `download_disclosure.py` 重新下载并传入 `--company-name`、`--report-year` |
| 向量数量与 chunk 数量不一致 | 有新增/失败 chunk，或索引未重跑 | 查看 `data/chunks/failures.json`，重新运行 `index_jsonl_files()`，检查 `count_matches` |
| 检索结果没有命中期望页 | 可能是召回不足、RRF 排序或 rerank 输入问题 | 先看评测报告失败案例，再检查 `index_text`、BM25 排名、dense 候选和父子回填窗口 |
| 中文输出乱码 | Windows 终端编码问题 | 脚本已自动 `reconfigure(encoding="utf-8")`；也可设置 `PYTHONIOENCODING=utf-8` |

## 10. 命令速查

```bash
# 1. 测试
python -m pytest -q

# 2. 数据下载 / 质检 / 补数
python scripts/download_data.py --skip-eastmoney
python scripts/check_data.py
python scripts/backfill_stock_info.py --all

# 3. 年报 PDF 与切块
python scripts/build_chunks.py
python scripts/export_chunks.py --pdf data/pdfs/<文件名>.pdf

# 4. 向量化并写入 Qdrant
python -c "from app.rag.indexer import index_jsonl_files; print(index_jsonl_files())"

# 5. dense 检索 demo
python scripts/demo/demo_retrieval.py --top-k 5

# 6. 完整检索评测（生成新的版本报告）
python -m app.eval.retrieval.runner
python -m app.eval.retrieval.runtime_runner
```
