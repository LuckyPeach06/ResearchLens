# 数据加载日志与失败重试

本文说明 `logs.data_load_log` 的设计、当前使用方式，以及未来企业化扩展点。

相关代码：

- 建表：[`app/data/db.py`](../app/data/db.py)
- 写入日志：[`app/data/load_log.py`](../app/data/load_log.py)
- 批量加载：[`scripts/download_data.py`](../scripts/download_data.py)
- 数据质检：[`scripts/check_data.py`](../scripts/check_data.py)
- 日志测试：[`tests/test_load_log.py`](../tests/test_load_log.py)

## 1. 为什么需要日志

`download_data.py` 的 `warnings_list` 只在内存中存在，进程结束就丢失。出现问题后无法回答：

- 哪一次批量运行？
- 哪家公司失败？
- 是接口异常、行情为空，还是财务为空？
- 用了什么日期范围、耗时多少？
- 东财股票信息是成功还是走了股票池兜底？

因此增加追加写日志表，把每次加载的关键信息持久化。

## 2. 存储位置

日志放在同一个 DuckDB 文件的 `logs` schema：

```text
data/research_lens.duckdb
├── main
│   ├── stock
│   ├── price_daily
│   ├── financial_report
│   └── metric
└── logs
    └── data_load_log
```

设计原因：

- 逻辑隔离：日志不混在 `main` 的业务表里；
- `reset_schema()` 只清 `main` 四张数据表，日志保留；
- 跨表查询方便：可以直接 `main.stock JOIN logs.data_load_log`；
- 当前数据量小，不需要单独日志数据库；未来日志量很大时再拆。

## 3. 表结构

```sql
CREATE TABLE IF NOT EXISTS logs.data_load_log (
    batch_id VARCHAR NOT NULL,
    task_type VARCHAR NOT NULL DEFAULT 'download',
    code VARCHAR NOT NULL,
    status VARCHAR NOT NULL,
    stock_rows BIGINT,
    price_rows BIGINT,
    financial_rows BIGINT,
    warnings VARCHAR,
    error_message VARCHAR,
    stock_info_source VARCHAR,
    price_start VARCHAR,
    financial_start VARCHAR,
    end_date VARCHAR,
    started_at TIMESTAMP,
    finished_at TIMESTAMP,
    duration_ms BIGINT,
    created_at TIMESTAMP DEFAULT current_timestamp
);
```

| 字段 | 含义 |
|---|---|
| `batch_id` | 一次批量运行的唯一 ID，格式 `YYYYMMDD_HHMMSS_<8位随机串>` |
| `task_type` | 任务类型：`download` / `backfill_stock` |
| `code` | 股票代码 |
| `status` | `ok` / `partial` / `no_financials` / `error` |
| `stock_rows` | 本次写入/更新的 stock 行数 |
| `price_rows` | 本次抓取/写入的行情行数 |
| `financial_rows` | 本次写入/更新的财务行数 |
| `warnings` | 逗号分隔的告警，如 `price_empty,financial_up_to_date,total_shares_backfilled` |
| `error_message` | 异常类型和原因 |
| `stock_info_source` | 股票信息来源：`eastmoney` / `pool_fallback` / `backfill` / `unknown` |
| `price_start` / `financial_start` / `end_date` | 本次加载使用的日期参数 |
| `started_at` / `finished_at` / `duration_ms` | 耗时信息 |
| `created_at` | 日志写入时间 |

设计要点：

- **追加写，不设主键**：同一家公司允许重复执行，每次运行都保留；
- 不更新历史日志，重跑产生新记录；
- `data_load_log` 不在 `app/data/db.py` 的 `TABLES` 中，`reset_schema()` 不会删除它。

常见 warnings（多个 warning 用逗号分隔，可能同时出现）：

| warning | 含义 | 出现场景 | 对 status / 数据的影响 |
|---|---|---|---|
| `price_empty` | 本地没有历史行情，本次也没有拿到行情 | 首次加载且 `fetch_prices` 返回空 | 通常为 `partial`；财务也为空时会被 `no_financials` 覆盖 |
| `price_up_to_date` | 已有历史行情，本次没有新交易日 | 已最新而跳过，或周末/节假日请求为空 | 可以是 `ok`；`price_rows=0` |
| `financial_empty` | 本次财务抓取/转换结果为空 | 三源都没有有效数据，或接口失败后降级为空 | `status=no_financials` |
| `financial_up_to_date` | 本地已有报告期，本次没有更新的报告期 | 最新报告期已存在，重处理后最大期没有变大 | 可以是 `ok`；`financial_rows` 可能只包含最新一期 |
| `financial_new_period:YYYY-MM-DD` | 发现比本地更新的报告期 | 远端最大报告期大于本地最大报告期 | 可以是 `ok`；冒号后是新报告期，如 `financial_new_period:2026-12-31` |
| `total_shares_backfilled` | `stock.total_shares` 为空，用最新一期 `financial_report.total_shares` 回填 | 东财跳过/失败，且 stock 原有总股本为空 | 不是失败；只记录回填动作，status 仍可为 `ok` |
| `name_unresolved` | 补数后名称仍为空 | 原值为空，股票池也没有名称 | `task_type=backfill_stock` 时通常为 `partial`，无法插入 stock |
| `industry_unresolved` | 补数后行业仍为空 | 原值为空，股票池也没有 sector | `partial` |
| `list_date_unresolved` | 补数后上市日期仍为空 | 交易所官方接口没有返回该代码 | `partial` |
| `total_shares_unresolved` | 补数后总股本仍为空 | 原值、财报、交易所总股本都没有 | `partial` |

说明：

- `warnings` 为空时，日志里是空字符串；命令行摘要会显示为 `-`。
- `financial_new_period` 带日期后缀，查询时用 `LIKE 'financial_new_period:%'`。
- 只有 `*_unresolved` 和 `financial_empty` 会直接导致 `partial` / `no_financials`；
  `price_up_to_date`、`financial_up_to_date`、`total_shares_backfilled` 是提示，不是失败。

## 4. status 与 stock_info_source

### status

| status | 含义 |
|---|---|
| `ok` | 行情和财务都成功，核心数据完整 |
| `partial` | 部分数据缺失，例如财务成功但行情为空 |
| `no_financials` | 财务为空，核心财务数据缺失 |
| `error` | 执行过程中抛异常，没有正常统计结果 |

注意：

- `ok` 不代表所有辅助字段齐全；例如总股本由财报回填，仍是 `ok`，细节看 `warnings`；
- `error` 是程序/接口异常，不是数据缺失；
- 负毛利等业务异常不属于 `status`，由 `check_data.py` 单独提示。

`task_type='backfill_stock'` 时 status 含义：

| status | 含义 |
|---|---|
| `ok` | `stock` 的 name/industry/list_date/total_shares 都已补齐 |
| `partial` | 仍有字段缺失，例如 `list_date_unresolved` |
| `error` | 补数过程抛异常 |

### stock_info_source

| 值 | 含义 |
|---|---|
| `eastmoney` | 东财 `stock_individual_info_em` 调用成功 |
| `pool_fallback` | 跳过东财（`--skip-eastmoney`）或东财失败，名称/行业来自股票池 |
| `backfill` | 由 `scripts/backfill_stock_info.py` 补数任务写入 |
| `unknown` | 没有拿到来源信息，正常流程不应出现 |

`total_shares_backfilled` 不改变来源，只记录在 `warnings`：总股本来自最新一期 `financial_report`。

### 补数任务 backfill_stock

补数脚本的字段来源、命令和原则见
[data-notes.md 的“东财限流与替代方案”](data-notes.md#东财限流与替代方案)。

日志中的表现为 `task_type='backfill_stock'`、`stock_info_source='backfill'`；
status 含义见上表。

## 5. 当前方案：手动查询 + 重跑

当前项目规模是 5–30 家公司，采用简单、可控的人工处理：

```text
查失败日志 → 判断类型 → 重跑失败代码 → 查最新状态 → 跑质检
```

### 5.1 查当前仍未解决的公司

日志是追加写，同一家公司可能先失败、后成功，不能只查 `status <> 'ok'`：

```sql
WITH latest AS (
    SELECT *,
           row_number() OVER (
               PARTITION BY code
               ORDER BY started_at DESC NULLS LAST, created_at DESC
           ) AS rn
    FROM logs.data_load_log
)
SELECT code, status, warnings, error_message, started_at
FROM latest
WHERE rn = 1
  AND status <> 'ok'
ORDER BY code;
```

### 5.2 查某次批次的失败

```sql
SELECT code, status, warnings, error_message
FROM logs.data_load_log
WHERE batch_id = '20261212_110801_9a8239a1'
  AND status <> 'ok';
```

### 5.3 手动重跑

```bash
python scripts/download_data.py --codes 601088,601012 --skip-eastmoney
```

重跑后：

- 生成新的 `batch_id`；
- 写入新的日志记录，不覆盖旧失败日志；
- 入库是 upsert，不会产生重复数据；
- 再跑质检：

```bash
python scripts/check_data.py
```

最后用 5.1 的 SQL 确认最新状态已变为 `ok`。

### 5.4 状态处理建议

| status | 处理 |
|---|---|
| `error` | 看 `error_message`：网络/限流/超时重试；代码或字段错误修代码后重试 |
| `partial` | 通常是行情为空；先重试，连续失败再查代码、停牌或数据源 |
| `no_financials` | 财务为空；重试一次，仍为空则确认公司是否无数据或接口变更 |
| `ok` | 不需要处理；看 `warnings` 是否有提示 |

## 6. 未来扩展点（当前未实现）

当前手动方案足够 5–30 家公司。规模化后再逐步加：

1. **`--retry-failed`**：脚本自动查询最新非 `ok` 的公司并重跑，省去手工复制代码；
2. **定时任务**：每天/每周扫描日志，自动重试；
3. **重试队列**：按状态分类，网络类进入重试队列，数据类进入人工队列；
4. **指数退避 + 最大次数**：避免持续打爆数据源；
5. **死信/人工处理列表**：超过最大重试次数后标记，不再自动重跑；
6. **告警**：失败率或连续失败超过阈值时通知；
7. **看板**：按批次、公司、状态、耗时统计；
8. **日志保留/分区**：日志量变大后按时间分区或迁移到独立日志库。

这些扩展都可以基于现有 `logs.data_load_log`，不需要改业务表结构。

## 7. 相关命令

```bash
# 批量加载，跳过东财股票信息
python scripts/download_data.py --skip-eastmoney

# 只重跑指定公司
python scripts/download_data.py --codes 601088,601012 --skip-eastmoney

# 数据质检
python scripts/check_data.py
```
