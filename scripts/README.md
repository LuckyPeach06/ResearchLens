# 脚本说明

## 生产入口

| 脚本 | 用途 |
|---|---|
| `download_data.py` | 批量下载行情与财务，写 `stock` / `price_daily` / `financial_report`，并写 `logs.data_load_log` |
| `check_data.py` | 数据质检：会计恒等式、毛利率硬区间、负毛利提示 |
| `backfill_stock_info.py` | 补齐 `stock` 缺失字段：交易所上市日期、财报总股本、股票池名称/行业 |
| `download_disclosure.py` | 下载单份公告 PDF，校验文件并写同名 JSON 元数据；支持补充公司简称、年报年度 |
| `build_chunks.py` | 批量查询巨潮年报、下载 PDF、结构感知切块，输出 `data/chunks/*.jsonl`；失败隔离写入 `failures.json` |
| `export_chunks.py` | 从单份 PDF 和 sidecar 元数据重新导出 chunk JSONL |
| `demo_retrieval.py` | 5 家公司年报 dense 检索 demo，按期望页码校验 Top-K，只读不修改索引 |
| `backfill_qdrant_payload.py` | 为已有 Qdrant point 回填 `company_name` / `report_year` payload（不重算向量）；支持 `--dry-run` |
| `smoke_graph.py` | LangGraph 冒烟测试，不依赖网络 |
| `smoke_llm.py` | LLM 连通性冒烟测试，需要 `.env` 中的 Key |
| `run_mcp_server.py` | 可选 MCP 适配层 stdio 启动入口；普通项目运行不需要启动 MCP，需先安装 `requirements-mcp.txt` |

常用命令：

```bash
python scripts/download_data.py --skip-eastmoney
python scripts/check_data.py
python scripts/backfill_stock_info.py --all
python scripts/build_chunks.py
python scripts/demo_retrieval.py --top-k 5
```

## 主要参数

### download_data.py

| 参数 | 说明 |
|---|---|
| `--codes` | 逗号分隔的股票代码，如 `601088,600519` |
| `--limit` | 未指定 `--codes` 时取股票池前 N 家；`<=0` 表示全部 |
| `--price-start` / `--financial-start` / `--end` | 行情/财务起始日期和结束日期 |
| `--db` | DuckDB 路径，默认 `data/research_lens.duckdb` |
| `--sleep` | 每只股票请求间隔秒数 |
| `--skip-eastmoney` | 跳过东财股票信息接口 |

### check_data.py

- `--db`：DuckDB 路径，默认 `data/research_lens.duckdb`。

### backfill_stock_info.py

- `--all` 或 `--codes`：指定补齐全部或部分股票；
- `--dry-run`：只打印补数计划，不写库；
- `--db`：DuckDB 路径。

### download_disclosure.py

- 必填：`--url`、`--code`、`--title`、`--publish-date`、`--doc-id`；
- 可选：`--output-dir`、`--force`、`--company-name`、`--report-year`。

### build_chunks.py

- `--codes`：空格分隔的股票代码，默认 5 家公司；
- `--year`：年报年度，默认 2025；
- `--max-chars`：单块最大字符数，默认 1000；
- `--pdf-dir`：PDF 输出目录，默认 `data/pdfs`；
- `--output-dir`：chunk 输出目录，默认 `data/chunks`；
- `--force`：已有 PDF 也重新下载。

### export_chunks.py

- 必填：`--pdf`；
- 可选：`--metadata`（默认 PDF 同 stem 的 sidecar）、`--output-dir`、`--max-chars`。

### demo_retrieval.py

- `--top-k`：返回条数，默认 5。

完整的端到端操作步骤见 [docs/data-rag-operations.md](../docs/data-rag-operations.md)。

## 调试脚本

| 脚本 | 用途 |
|---|---|
| `debug/load_financials.py` | 只加载单公司财务，便于排查财务字段问题；生产批量下载请用 `download_data.py` |

## 一次性探测脚本

| 脚本 | 用途 |
|---|---|
| `probes/probe_price.py` | 探测腾讯行情接口字段与成交量单位 |
| `probes/probe_financial.py` | 探测 abstract / 利润表 / 资产负债表字段 |
| `probes/probe_cninfo.py` | 探测巨潮公告查询参数、返回字段与年报 PDF 链接规则 |

探测脚本只用于确认数据源结构，可能随接口变化而过期，不作为生产入口。

## 维护约定

- 新增生产脚本放在 `scripts/` 顶层，并在本页登记。
- 单公司调试脚本放 `scripts/debug/`。
- 一次性数据源探测脚本放 `scripts/probes/`。
