"""stock 补数脚本测试。

覆盖：
1. 只补缺失字段，不覆盖已有值；
2. 名称/行业来自股票池，总股本来自财报，上市日期来自交易所；
3. dry-run 不写库、不写日志；
4. 无法补齐时状态为 partial，并记录 warnings；
5. 补数日志写入 logs.data_load_log。
"""

from datetime import date

from app.data.db import connect, init_schema
import scripts.backfill_stock_info as backfill


def _open_db(tmp_path):
    conn = connect(tmp_path / "test.duckdb")
    init_schema(conn)
    return conn


def _insert_stock(conn, code, name, industry=None, list_date=None, total_shares=None):
    conn.execute(
        "INSERT INTO stock (code, name, industry, list_date, total_shares) "
        "VALUES (?, ?, ?, ?, ?)",
        [code, name, industry, list_date, total_shares],
    )


def _insert_financial_shares(conn, code, total_shares, period=date(2025, 12, 31)):
    conn.execute(
        "INSERT INTO financial_report "
        "(code, period, total_shares) VALUES (?, ?, ?)",
        [code, period, total_shares],
    )


def _stock_row(conn, code):
    return conn.execute(
        "SELECT name, industry, list_date, total_shares "
        "FROM stock WHERE code = ?",
        [code],
    ).fetchall()[0]


def test_backfill_fills_only_missing_fields(tmp_path, monkeypatch):
    """只补缺失字段：name 保留，industry/list_date/total_shares 补齐。"""
    conn = _open_db(tmp_path)
    try:
        _insert_stock(conn, "601088", "中国神华")
        _insert_financial_shares(conn, "601088", 21689000000)

        monkeypatch.setattr(
            backfill,
            "load_exchange_stock_data",
            lambda codes: (
                {"601088": date(2007, 10, 9)},
                {},
                [],
            ),
        )

        result = backfill.backfill_stock_info(conn, codes=["601088"])

        row = _stock_row(conn, "601088")
        assert row[0] == "中国神华"          # 不覆盖已有名称
        assert row[1] == "煤炭"              # 股票池行业
        assert row[2] == date(2007, 10, 9)   # 交易所上市日期
        assert row[3] == 21689000000         # 财报总股本
        assert result["updated"] == 1
        assert result["details"][0]["status"] == "ok"
    finally:
        conn.close()


def test_backfill_does_not_overwrite_existing_values(tmp_path, monkeypatch):
    """已有字段不被交易所/财报/股票池覆盖。"""
    conn = _open_db(tmp_path)
    try:
        _insert_stock(
            conn,
            "601088",
            "中国神华",
            industry="旧行业",
            list_date=date(2000, 1, 1),
            total_shares=123,
        )
        _insert_financial_shares(conn, "601088", 999999)

        monkeypatch.setattr(
            backfill,
            "load_exchange_stock_data",
            lambda codes: (
                {"601088": date(2020, 1, 1)},
                {"601088": 888888},
                [],
            ),
        )

        result = backfill.backfill_stock_info(conn, codes=["601088"])

        row = _stock_row(conn, "601088")
        assert row == ("中国神华", "旧行业", date(2000, 1, 1), 123)
        assert result["updated"] == 0
        assert result["details"][0]["status"] == "ok"
    finally:
        conn.close()


def test_backfill_writes_log(tmp_path, monkeypatch):
    """补数任务写入 logs.data_load_log。"""
    conn = _open_db(tmp_path)
    try:
        _insert_stock(conn, "601088", "中国神华")
        _insert_financial_shares(conn, "601088", 21689000000)
        monkeypatch.setattr(
            backfill,
            "load_exchange_stock_data",
            lambda codes: ({"601088": date(2007, 10, 9)}, {}, []),
        )

        backfill.backfill_stock_info(conn, codes=["601088"])

        row = conn.execute(
            "SELECT task_type, code, status, stock_info_source "
            "FROM logs.data_load_log"
        ).fetchall()[0]
        assert row == ("backfill_stock", "601088", "ok", "backfill")
    finally:
        conn.close()


def test_backfill_dry_run_does_not_write(tmp_path, monkeypatch):
    """dry-run 只计算计划，不写 stock、不写日志。"""
    conn = _open_db(tmp_path)
    try:
        _insert_stock(conn, "601088", "中国神华")
        _insert_financial_shares(conn, "601088", 21689000000)
        monkeypatch.setattr(
            backfill,
            "load_exchange_stock_data",
            lambda codes: ({"601088": date(2007, 10, 9)}, {}, []),
        )

        result = backfill.backfill_stock_info(
            conn, codes=["601088"], dry_run=True
        )

        row = _stock_row(conn, "601088")
        assert row == ("中国神华", None, None, None)
        assert conn.execute("SELECT count(*) FROM logs.data_load_log").fetchall()[0][0] == 0
        assert "list_date" in result["details"][0]["updates"]
        assert "total_shares" in result["details"][0]["updates"]
    finally:
        conn.close()


def test_backfill_unresolved_fields(tmp_path, monkeypatch):
    """交易所和财报都没有数据时，状态为 partial 并记录 warnings。"""
    conn = _open_db(tmp_path)
    try:
        _insert_stock(conn, "600900", "长江电力")
        monkeypatch.setattr(
            backfill,
            "load_exchange_stock_data",
            lambda codes: ({}, {}, ["sh_main_failed:RuntimeError"]),
        )

        result = backfill.backfill_stock_info(conn, codes=["600900"])

        detail = result["details"][0]
        assert detail["status"] == "partial"
        assert "list_date_unresolved" in detail["warnings"]
        assert "total_shares_unresolved" in detail["warnings"]
        assert result["partial"] == 1
    finally:
        conn.close()
