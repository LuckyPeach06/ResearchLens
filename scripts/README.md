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
| `smoke_graph.py` | LangGraph 冒烟测试，不依赖网络 |
| `smoke_llm.py` | LLM 连通性冒烟测试，需要 `.env` 中的 Key |

常用命令：

```bash
python scripts/download_data.py --skip-eastmoney
python scripts/check_data.py
python scripts/backfill_stock_info.py --all
python scripts/build_chunks.py
python scripts/demo_retrieval.py --top-k 5
```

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
