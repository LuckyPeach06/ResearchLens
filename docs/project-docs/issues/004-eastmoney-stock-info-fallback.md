# 东财股票信息持续限流与 stock 补数

- 日期：2026-12-12
- 阶段/场景：数据层股票基础信息、批量加载
- 关键词：东财, Push2RateLimitError, stock, list_date, 补数
- 状态：已解决

## 现象

`ak.stock_individual_info_em(symbol=...)` 在本地持续报：

```text
Push2RateLimitError: 东方财富 push2 行情服务器断开了连接……
```

导致 `stock.list_date`、`stock.total_shares` 无法从东财取得。

## 原因

东财 push2 对请求频率/共享 IP 限制较严；东财只用于 `stock` 基础信息，
不影响腾讯行情和新浪/abstract 财务主链路。

## 解决

- `download_data.py --skip-eastmoney`：批量加载不再调用东财；
- 名称/行业：`app/data/pool.py` 股票池兜底；
- 总股本：最新一期 `financial_report.total_shares` 回填；
- 上市日期：`scripts/backfill_stock_info.py` 使用上交所/深交所/北交所官方接口补齐；
- 补数只更新 NULL/空字符串，不覆盖已有值；
- `logs.data_load_log` 记录 `stock_info_source` 和 warnings。

## 相关文件

- `scripts/download_data.py`
- `scripts/backfill_stock_info.py`
- `app/data/financials.py`
- `app/data/pool.py`
- `docs/data-notes.md` — 东财限流与替代方案

## 如何避免再次发生

- 不把东财作为 stock 的唯一来源；
- 持续限流时停止高频重试，不用代理绕过；
- 主流程保留“东财优先 + 降级”，补数任务独立运行；
- 补数任务必须幂等，只补空值。
