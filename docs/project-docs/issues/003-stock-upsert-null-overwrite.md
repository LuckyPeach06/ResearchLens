# stock upsert 用 NULL 覆盖已有字段

- 日期：2026-12-12
- 阶段/场景：数据层全量重建、`--skip-eastmoney` 批量加载
- 关键词：upsert, NULL, COALESCE, stock, list_date, total_shares
- 状态：已解决

## 现象

使用 `--skip-eastmoney` 再次加载 601088 后：

- `stock.list_date` 从 `2007-10-09` 变成 NULL；
- `stock.total_shares` 被短暂覆盖成 NULL，随后由财报回填；
- 每次加载都出现 `warnings=total_shares_backfilled`，即使库里已有总股本。

## 原因

`insert_stock()` 的 upsert 把新行所有字段直接写入：

```sql
ON CONFLICT (code) DO UPDATE SET
    industry = EXCLUDED.industry,
    list_date = EXCLUDED.list_date,
    total_shares = EXCLUDED.total_shares;
```

跳过东财时，`fetch_stock_info()` 返回的 `list_date` / `total_shares` 是 NULL，
于是 NULL 覆盖了数据库里的好值。

## 解决

两层保护：

1. `app/data/financials.py` 的 `insert_stock()` 使用 COALESCE：

```sql
industry = COALESCE(EXCLUDED.industry, stock.industry),
list_date = COALESCE(EXCLUDED.list_date, stock.list_date),
total_shares = COALESCE(EXCLUDED.total_shares, stock.total_shares)
```

新值为 NULL 时保留旧值；新值非 NULL 时正常更新。

2. `scripts/download_data.py` 的 `load_one()` 先读取已有 stock 字段，
作为 `fetch_stock_info()` 的 fallback，避免构造出 NULL 行，也避免假的
`total_shares_backfilled` 警告。

## 相关文件

- `app/data/financials.py` — `insert_stock()`
- `scripts/download_data.py` — `load_one()`
- `tests/data/test_financials.py` — `test_insert_stock_preserves_existing_when_new_values_null`

## 如何避免再次发生

- 主数据 upsert 优先用 `COALESCE(EXCLUDED.x, table.x)`，不要让 NULL 清空已有值；
- 确实需要清空字段时，单独写明确 SQL，不依赖通用 upsert；
- 对“可选数据源”的字段，先读已有值作为 fallback，再决定是否入库。
