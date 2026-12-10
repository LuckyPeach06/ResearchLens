# DuckDB 未消费结果导致 ResourceInUseException

- 日期：2026-12-10
- 阶段：W1 行情入库与测试
- 关键词：DuckDB, fetchone, fetchall, register, ResourceInUseException
- 状态：已解决

## 现象

第二次调用 `insert_price_daily` 时，`conn.register("price_daily_temp", df)` 抛错：

```text
ResourceInUseException: connection has an unfinished result from execute();
call complete() or abort(), or fetch until a fetch returns no rows
```

## 原因

上一次 `conn.execute("SELECT count(*) ...").fetchone()` 只取了一行，
结果集没有消费完，DuckDB 连接仍挂着未完成结果；下一次 `register` 无法执行。

## 解决

- 单行查询统一用 `fetchall()[0][0]`，不要用 `fetchone()`；
- 多条 DDL 逐条 `execute`，不要拼成一个大字符串；
- `register` 临时视图前后不要夹未消费的查询结果。

## 相关文件

- `app/data/db.py`
- `app/data/download_data.py`
- `tests/test_download_data.py`

## 如何避免再次发生

- 项目约定：查询结果用 `fetchall()`；
- 测试 fixture 里每次查询后确保结果已消费，连接用 `try/finally` 关闭。
