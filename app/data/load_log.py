"""数据加载运行日志的写入工具。

日志表位于 DuckDB 的 logs schema：

    logs.data_load_log

设计约定：
- 追加写，不更新历史记录；
- 同一次加载失败后重跑，会保留两条日志；
- 日志写入失败不在这里吞掉，由调用方决定是否影响主流程；
- 本模块只负责写日志，不负责建表；建表由 app.data.db.init_schema 完成。
"""

from __future__ import annotations

from datetime import datetime
from uuid import uuid4

import duckdb


def new_batch_id() -> str:
    """生成一次批量运行的批次 ID。

    格式：
        YYYYMMDD_HHMMSS_<8位随机十六进制>

    示例：
        20261212_153045_9f3a1c2b

    用途：
        把同一次批量运行的多条日志串起来；
        时间部分便于人工阅读，随机串避免同一秒内重复。
    """
    # 时间戳便于人工定位批次，随机后缀避免同一秒内多次运行撞 ID。
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    return f"{timestamp}_{uuid4().hex[:8]}"


def _warnings_to_text(warnings) -> str | None:
    """把告警列表转换成日志表需要的字符串。

    规则：
    - None -> None（数据库存 NULL）；
    - 字符串 -> 原样返回；
    - list/tuple/set -> 用逗号拼接。

    日志表不单独建告警子表，先把告警压成一行文本，
    需要筛选时可以用 LIKE 或 split_part。
    """
    if warnings is None:
        return None
    if isinstance(warnings, str):
        return warnings
    return ",".join(str(item) for item in warnings)


def insert_data_load_log(
    conn: duckdb.DuckDBPyConnection,
    *,
    batch_id: str,
    code: str,
    status: str,
    task_type: str = "download",
    stock_rows: int | None = None,
    price_rows: int | None = None,
    financial_rows: int | None = None,
    warnings: list[str] | str | None = None,
    error_message: str | None = None,
    stock_info_source: str | None = None,
    price_start: str | None = None,
    financial_start: str | None = None,
    end_date: str | None = None,
    started_at: datetime | None = None,
    finished_at: datetime | None = None,
    duration_ms: int | None = None,
) -> None:
    """向 logs.data_load_log 追加一条加载日志。

    参数：
        conn：DuckDB 连接；调用前应已执行 init_schema。
        batch_id：一次批量运行的 ID，通常由 new_batch_id() 生成。
        code：6 位股票代码。
        status：加载状态，约定为：
            - ok：行情和财务都成功；
            - partial：部分数据缺失；
            - no_financials：财务为空；
            - error：执行过程中抛异常。
        task_type：任务类型，默认 download；补数任务可用 backfill_stock。
        stock_rows：本次写入或更新的 stock 行数。
        price_rows：本次抓取或写入的行情行数。
        financial_rows：本次写入或更新的财务行数。
        warnings：告警列表或字符串；列表会转成逗号分隔字符串。
        error_message：异常类型和原因，status=error 时填写。
        stock_info_source：股票信息来源，如 eastmoney / pool_fallback。
        price_start / financial_start / end_date：本次加载的日期参数。
        started_at / finished_at：本次加载开始、结束时间。
        duration_ms：本次加载耗时（毫秒）。

    返回：
        None。

    说明：
        - 使用参数化 SQL，不拼接字符串；
        - 只执行 INSERT，不查询，避免留下未消费结果；
        - 本函数不捕获异常，日志失败是否影响主流程由调用方决定。
    """
    # 参数化 INSERT 追加日志；调用方保证连接已初始化 logs schema。
    conn.execute(
        """
        INSERT INTO logs.data_load_log (
            batch_id,
            task_type,
            code,
            status,
            stock_rows,
            price_rows,
            financial_rows,
            warnings,
            error_message,
            stock_info_source,
            price_start,
            financial_start,
            end_date,
            started_at,
            finished_at,
            duration_ms
        )
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        [
            batch_id,
            task_type,
            code,
            status,
            stock_rows,
            price_rows,
            financial_rows,
            _warnings_to_text(warnings),
            error_message,
            stock_info_source,
            price_start,
            financial_start,
            end_date,
            started_at,
            finished_at,
            duration_ms,
        ],
    )
