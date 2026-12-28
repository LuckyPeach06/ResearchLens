# 数据源备忘

## AkShare

当前版本：`1.20.70`（Windows venv）。

### 行情

函数已改名：

```python
# 旧名：ak.stock_zh_a_hist(...) 会报错
df = ak.stock_zh_a_hist_em(
    symbol="600519",
    period="daily",
    start_date="20260101",
    end_date="20261129",
    adjust="qfq",
)
```

返回列：

```text
日期、股票代码、开盘、收盘、最高、最低、成交量、成交额、振幅、涨跌幅、涨跌额、换手率
```

已验证：600519 返回 218 行（2026 年）。

### 指数行情（沪深300）

> 注：以上 `stock_zh_a_hist_em` 为早期探测记录；当前生产股票行情走腾讯
> `ak.stock_zh_a_hist_tx`（`app/data/prices.py`），指数行情同样走腾讯源。

回测基准使用沪深300（指数代码 `000300`，腾讯代码 `sh000300`），
通过 `app/data/index_prices.py` 抓取并写入独立表 `index_daily`：

```python
df = ak.index_zh_daily_tx(
    symbol="sh000300",
    start_date="20200101",
    end_date="20261211",
)
```

- 原始字段：`date / open / close / high / low / volume / turnover / amount`；
- 入库字段：`index_code / trade_date / open / high / low / close / volume / amount`，
  主键 `(index_code, trade_date)`，按主键幂等 upsert；
- 单位：`volume` 为股，`amount` 为元；不保存 `turnover`（指数换手率）；
- 当前本地已补录 `2023-01-03 ~ 2026-12-11` 共 955 个交易日，与
  `price_daily` 交易日历完全对齐（缺失 0 天、多余 0 天）；
- 指数表与 `stock` / `price_daily` 隔离，不进入股票池和因子计算；
- 东方财富指数接口（`index_zh_hist_em`）在当前本地环境被限流，不作为数据源。

补录与增量命令：

```bash
# 首次补录（本地无数据时从默认起点 20200101 开始）
python scripts/download_index.py --index-code 000300 --end 20261211

# 后续增量：自动从本地最新交易日的下一天开始，已最新则跳过
python scripts/download_index.py

# 忽略本地数据，从 --start 全量重抓（幂等 upsert）
python scripts/download_index.py --full
```

### 财务数据

AkShare `1.20.70` 的正确签名：

```python
abstract = ak.stock_financial_abstract(symbol="601088")
income = ak.stock_financial_report_sina(
    symbol="sh601088", indicator="利润表"
)
balance = ak.stock_financial_report_sina(
    symbol="sh601088", indicator="资产负债表"
)
```

注意是 `symbol=` / `indicator=`，不是 `stock=`。

字段来源与缺失处理：

| 目标列 | 来源 | 缺失时 |
|---|---|---|
| `revenue` | 利润表 `营业收入` | 回退 abstract `营业总收入` |
| `net_profit` | 利润表 `归属于母公司所有者的净利润` | 回退 abstract `归母净利润` |
| `gross_profit` | 利润表 `营业收入 − 营业成本` | 成本缺失则 NULL |
| `operating_cash_flow` | abstract `经营现金流量净额` | NULL |
| `total_assets` / `total_liabilities` | 资产负债表 `资产总计` / `负债合计` | 整表缺失时回退 abstract `总资产` / `总负债` |
| `equity` | `归属于母公司股东权益合计` | 缺失时用 `所有者权益合计 − 少数股东权益`；两者不齐则 NULL |
| `minority_interest` | 资产负债表 `少数股东权益` | NULL |
| `total_shares` | 资产负债表 `实收资本(或股本)` | NULL |

**成本陷阱：** abstract 的“营业成本”实际是**营业总成本**（含税金及附加、销售/管理/研发/财务费用），不能用于毛利率。毛利率必须用利润表口径。

例：中国神华 2025 年报

```text
abstract 营业总成本   = 223,649,000,000
利润表 营业成本       = 191,465,000,000
利润表 营业收入       = 294,916,000,000
gross_profit          = 103,451,000,000
毛利率                = 35.0781%
```

**口径：**

- 利润表、现金流量表为年初至今累计值（YTD），不还原单季；
- 数据从 2022 年开始下载，2022 年作为 2023 年同比的基期；
- 会计恒等式：`资产总计 = 负债合计 + 归母权益 + 少数股东权益`，
  容差 10,000 元（部分数据源按千元/百元取整）。

**增量加载：**

- 行情：`latest_trade_date` + `compute_price_window`，只请求最后交易日之后；
  已最新时跳过请求，返回 `price_up_to_date`；
- 财务：`latest_financial_period` + `compute_financial_start`，未显式指定起点时
  从最新报告期开始重处理；财务接口仍返回全部报告期，所以这是处理层增量，
  不是网络请求增量；
- 全量重跑：`--financial-start 20200101`；
- 增量状态写入 `logs.data_load_log`，见 [data-load-log.md](data-load-log.md)。

**缺失值约定：**

- 金额、比率、股数、日期取不到时一律写 `NULL`，不写 0、-1、空串或默认日期；
- `financial_report.income_missing = TRUE`：当期利润表缺失，收入/利润可能来自 abstract；
- `financial_report.balance_missing = TRUE`：当期资产负债表缺失，权益/少数股东权益不可用；
- 利润表缺失时毛利保持 NULL，绝不用 abstract 的营业成本补算；
- 摘要、利润表、资产负债表三源都无有效数据时，该期不写行；
- 接口异常先重试 3 次，仍失败则记录 warning 并降级，不静默当成“公司无数据”。

**加载命令：** 批量下载、单公司调试和增量重跑命令见 [data-rag-operations.md](data-rag-operations.md)；脚本参数见 [scripts/README.md](../scripts/README.md)。

## 东财限流与替代方案

东财 `stock_individual_info_em` 在当前本地环境持续限流。东财只用于 `stock`
基础信息，不影响腾讯行情和新浪/abstract 财务主链路。

处理原则：**主源 + 降级 + 独立补数任务**，不靠高频重试或代理绕过。

字段来源：

| 字段 | 来源 |
|---|---|
| `name` / `industry` | 已有值 → 股票池 |
| `total_shares` | 已有值 → 最新 `financial_report.total_shares` → 交易所官方总股本（深/北） |
| `list_date` | 已有值 → 上交所/深交所/北交所官方接口 |

补数原则：只补 NULL / 空字符串，不覆盖已有值；可重复运行。

补数任务写入 `logs.data_load_log`，`task_type='backfill_stock'`、
`stock_info_source='backfill'`。状态、失败查询和重跑方式见
[data-load-log.md](data-load-log.md)；具体命令见
[data-rag-operations.md](data-rag-operations.md)；定时重试、告警、死信队列当前未实现。

## Qdrant

- 已使用项目 `.env` 连接 Qdrant Cloud；
- 项目 collection：`research_lens_docs`，1024 维（DashScope `text-embedding-v4`），距离 Cosine；
- `code` 字段建立了 keyword payload index，支持按股票代码过滤；
- 当前 20 家公司 2020~2025 年报共 41,546 个 chunk 已写入；
- 学习阶段的测试集合已清空，不再使用；
- 向量化、重建和校验步骤见 [data-rag-operations.md](data-rag-operations.md)。

## 巨潮资讯

单份公告 PDF 下载和批量年报查询/下载/切块均已接入：

- 单份下载：`scripts/download_disclosure.py`
- 批量年报下载与切块：`scripts/build_chunks.py`
- 单份已有 PDF 重新导出 chunk：`scripts/export_chunks.py`

原则：

- 只用公开公告/年报；
- 记录 `doc_id / code / company_name / report_year / title / publish_date / file_path / page_count`；
- chunk JSONL 输出到 `data/chunks/*.jsonl`，失败清单写入 `data/chunks/failures.json`；
- 不把 PDF 原文提交到 git（`data/` 已忽略）。

### 公告查询接口（已探测）

探测脚本：`scripts/probes/probe_cninfo.py`。

AkShare 1.20.70 的公告查询函数：

```python
ak.stock_zh_a_disclosure_report_cninfo(
    symbol="601088",
    market="沪深京",
    keyword="",
    category="",
    start_date="20260101",   # YYYYMMDD
    end_date="20260630",
)
```

- 内部请求 `http://www.cninfo.com.cn/new/hisAnnouncement/query`，每页 30 条，自动翻页。
- 返回列：`代码`、`简称`、`公告标题`、`公告时间`、`公告链接`。
- `公告链接` 是详情页，不是 PDF；URL 中的 `announcementId`、`orgId` 可用于查询原始接口。
- 原始接口的 `adjunctUrl` 是 PDF 相对路径；完整链接为
  `http://static.cninfo.com.cn/` + `adjunctUrl`。

601088 实际探测结果：

```text
公告标题：中国神华2025年度报告
公告时间：2026-03-31
announcementId：1225064293
orgId：9900003701
adjunctUrl：finalpage/2026-03-31/1225064293.PDF
PDF：http://static.cninfo.com.cn/finalpage/2026-03-31/1225064293.PDF
HEAD：200，Content-Type=application/pdf，约 6.1 MB
```

注意：巨潮标题实际是“2025年度报告”，不一定写成“2025年年度报告”，
按标题筛选时要兼容两种写法。

### PDF 下载与元数据

入口：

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

`--company-name`、`--report-year` 为可选参数；切块要求 sidecar 包含这两个字段，建议下载年报时一并传入。

规则：

- 文件名：`{code}_{publish_date}_{doc_id}.pdf`，例如
  `601088_2026-03-31_1225064293.pdf`；
- 先写 `.part`，校验通过后原子替换正式文件；
- 校验：文件大小、`%PDF-` 魔数、`pdfplumber` 能打开且页数大于 0；
- 已存在且校验通过时跳过，`--force` 强制重新下载；
- 同名 `.json` 记录元数据：
  `doc_id / code / company_name / report_year / title / publish_date / pdf_url / file_path / file_size / page_count / sha256 / downloaded_at`。

601088 实际下载结果：

```text
文件：data/pdfs/601088_2026-03-31_1225064293.pdf
大小：6,100,255 字节
页数：310
SHA256：7068df1231922b8a2fcfd0336d9ae6550dabf7c7edc152d680089df8cc126bd2
```

PDF 和 sidecar 都在 `data/` 下，已被 git 忽略；公告元数据保存在 PDF 同 stem 的 sidecar JSON 中，不写入 DuckDB。
