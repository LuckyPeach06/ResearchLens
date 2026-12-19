"""data_load_log 表结构与写入函数测试。

测试目标：
1. init_schema 能创建 logs.data_load_log；
2. 日志是追加写，不覆盖历史；
3. warnings 列表会转成逗号分隔字符串；
4. status=error 时能保存异常信息；
5. reset_schema 只清数据表，不清日志表；
6. new_batch_id 生成唯一且格式正确的批次 ID。

所有测试使用 tmp_path 创建临时 DuckDB，不碰主库。
"""

from datetime import datetime, timedelta
import re

from app.data.db import TABLES, connect, init_schema, reset_schema
from app.data.load_log import insert_data_load_log, new_batch_id


def _open_test_db(tmp_path):
    """创建临时 DuckDB 并初始化表结构。"""
    conn = connect(tmp_path / "test.duckdb")
    init_schema(conn)
    return conn


def test_init_schema_creates_data_load_log(tmp_path):
    """测试 init_schema 能创建 logs.data_load_log 及关键字段。"""
    conn = _open_test_db(tmp_path)
    try:
        columns = {
            row[0]
            for row in conn.execute(
                "SELECT column_name "
                "FROM information_schema.columns "
                "WHERE table_schema = 'logs' "
                "AND table_name = 'data_load_log'"
            ).fetchall()
        }

        expected = {
            "batch_id",
            "task_type",
            "code",
            "status",
            "stock_rows",
            "price_rows",
            "financial_rows",
            "warnings",
            "error_message",
            "stock_info_source",
            "price_start",
            "financial_start",
            "end_date",
            "started_at",
            "finished_at",
            "duration_ms",
            "created_at",
        }
        assert expected <= columns
    finally:
        conn.close()


def test_insert_data_load_log_appends(tmp_path):
    """测试日志追加写与 warnings 列表转换。"""
    conn = _open_test_db(tmp_path)
    try:
        batch_id = "20261212_120000_abcdef12"
        started_at = datetime(2026, 12, 12, 12, 0, 0)
        finished_at = started_at + timedelta(seconds=3)

        insert_data_load_log(
            conn,
            batch_id=batch_id,
            code="601088",
            status="ok",
            stock_rows=1,
            price_rows=717,
            financial_rows=19,
            warnings=["price_empty", "total_shares_backfilled"],
            stock_info_source="pool_fallback",
            price_start="20230101",
            financial_start="20220101",
            end_date="20261231",
            started_at=started_at,
            finished_at=finished_at,
            duration_ms=3000,
        )
        insert_data_load_log(
            conn,
            batch_id=batch_id,
            code="601088",
            status="partial",
            warnings="price_empty",
        )

        count = conn.execute(
            "SELECT count(*) FROM logs.data_load_log"
        ).fetchall()[0][0]
        assert count == 2

        row = conn.execute(
            "SELECT batch_id, code, status, stock_rows, price_rows, "
            "       financial_rows, warnings, stock_info_source, "
            "       price_start, financial_start, end_date, "
            "       started_at, finished_at, duration_ms "
            "FROM logs.data_load_log "
            "WHERE status = 'ok'"
        ).fetchall()[0]

        assert row[0] == batch_id
        assert row[1] == "601088"
        assert row[2] == "ok"
        assert row[3] == 1
        assert row[4] == 717
        assert row[5] == 19
        assert row[6] == "price_empty,total_shares_backfilled"
        assert row[7] == "pool_fallback"
        assert row[8] == "20230101"
        assert row[9] == "20220101"
        assert row[10] == "20261231"
        assert row[11] == started_at
        assert row[12] == finished_at
        assert row[13] == 3000
    finally:
        conn.close()


def test_insert_data_load_log_error(tmp_path):
    """测试 status=error 时能保存异常信息。"""
    conn = _open_test_db(tmp_path)
    try:
        insert_data_load_log(
            conn,
            batch_id="20261212_120000_deadbeef",
            code="600519",
            status="error",
            error_message="RuntimeError: 财务接口失败",
        )

        row = conn.execute(
            "SELECT status, error_message "
            "FROM logs.data_load_log"
        ).fetchall()[0]
        assert row[0] == "error"
        assert row[1] == "RuntimeError: 财务接口失败"
    finally:
        conn.close()


def test_reset_schema_keeps_data_load_log(tmp_path):
    """测试 reset_schema 只清数据表，不删除历史日志。"""
    conn = _open_test_db(tmp_path)
    try:
        insert_data_load_log(
            conn,
            batch_id="20261212_120000_11112222",
            code="601088",
            status="ok",
        )
        reset_schema(conn)

        log_count = conn.execute(
            "SELECT count(*) FROM logs.data_load_log"
        ).fetchall()[0][0]
        assert log_count == 1

        for table in TABLES:
            count = conn.execute(
                f"SELECT count(*) FROM {table}"
            ).fetchall()[0][0]
            assert count == 0
    finally:
        conn.close()


def test_new_batch_id_is_unique():
    """测试批次 ID 唯一且符合 YYYYMMDD_HHMMSS_xxxxxxxx 格式。"""
    first = new_batch_id()
    second = new_batch_id()

    assert first != second
    assert re.fullmatch(r"\d{8}_\d{6}_[0-9a-f]{8}", first)
    assert re.fullmatch(r"\d{8}_\d{6}_[0-9a-f]{8}", second)
