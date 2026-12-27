from datetime import date

import pandas as pd

from app.data.db import connect, init_schema
from app.data.prices import insert_price_daily, to_market_symbol
from scripts.download_data import (
    compute_financial_start,
    compute_price_window,
    latest_financial_period,
    latest_trade_date,
    parse_ymd,
    select_codes,
)


def test_insert_price_daily_is_idempotent(tmp_path):
    mock_df = pd.DataFrame({
        "code": ["601088", "601088", "601088"],
        "trade_date": pd.to_datetime(["2023-01-03", "2023-01-04", "2023-01-05"]).date,
        "open": [27.0, 28.0, 29.0],
        "high": [29.0, 29.5, 30.0],
        "low": [26.5, 27.5, 28.5],
        "close": [28.0, 29.0, 29.5],
        "volume": [100000, 200000, 150000],  # 单位：股
        "amount": [2800000.0, 5800000.0, 4425000.0]  # 单位：元
    })

    conn = connect(tmp_path / "test.duckdb")
    try:
        init_schema(conn)

        insert_price_daily(conn, mock_df)
        count_before = conn.execute("SELECT count(*) FROM price_daily").fetchall()[0][0]
        print(count_before)

        insert_price_daily(conn, mock_df)
        count_after = conn.execute("SELECT count(*) FROM price_daily").fetchall()[0][0]
        print(count_after)

        assert count_before == 3
        assert count_after == 3
    finally:
        conn.close()


def test_to_market_symbol():
    assert to_market_symbol("600519") == "sh600519"
    assert to_market_symbol("000858") == "sz000858"
    assert to_market_symbol("688981") == "sh688981"


def test_select_codes_from_cli():
    """--codes 优先，按逗号拆分并去掉空格。"""
    assert select_codes("601088,600519", 5) == ["601088", "600519"]
    assert select_codes(" 601088 , 600519 ", 5) == ["601088", "600519"]


def test_select_codes_from_pool_limit():
    """未传 --codes 时取股票池前 limit 家；limit<=0 取全部。"""
    assert len(select_codes("", 2)) == 2
    assert len(select_codes("", 5)) == 5
    assert len(select_codes("", 0)) == 20


def test_parse_ymd():
    """YYYYMMDD、date、None 三种输入都能转成 date。"""
    assert parse_ymd("20230101") == date(2023, 1, 1)
    assert parse_ymd(date(2023, 1, 2)) == date(2023, 1, 2)
    assert parse_ymd(None) == date.today()


def test_compute_price_window_without_data():
    """没有历史行情时，从 price_start 开始，不跳过。"""
    start, skipped = compute_price_window(
        None, "20230101", "20231231"
    )
    assert start == date(2023, 1, 1)
    assert skipped is False


def test_compute_price_window_with_latest():
    """有历史行情时，从最新交易日的下一天开始。"""
    start, skipped = compute_price_window(
        date(2023, 12, 31), "20230101", "20240131"
    )
    assert start == date(2024, 1, 1)
    assert skipped is False


def test_compute_price_window_skips_when_up_to_date():
    """最新交易日已到截止日期时，跳过行情请求。"""
    start, skipped = compute_price_window(
        date(2024, 1, 1), "20230101", "20240101"
    )
    assert start == date(2024, 1, 2)
    assert skipped is True


def test_latest_trade_date(tmp_path):
    """查询最大交易日；没有行情时返回 None。"""
    conn = connect(tmp_path / "test.duckdb")
    try:
        init_schema(conn)
        conn.execute(
            "INSERT INTO price_daily (code, trade_date, close) VALUES "
            "('601088', DATE '2024-01-02', 10.0), "
            "('601088', DATE '2024-01-05', 11.0)"
        )

        assert latest_trade_date(conn, "601088") == date(2024, 1, 5)
        assert latest_trade_date(conn, "600519") is None
    finally:
        conn.close()


def test_latest_financial_period(tmp_path):
    """查询最大报告期；没有财务数据时返回 None。"""
    conn = connect(tmp_path / "test.duckdb")
    try:
        init_schema(conn)
        conn.execute(
            "INSERT INTO financial_report (code, period) VALUES "
            "('601088', DATE '2025-06-30'), "
            "('601088', DATE '2025-09-30')"
        )

        assert latest_financial_period(conn, "601088") == date(2025, 9, 30)
        assert latest_financial_period(conn, "600519") is None
    finally:
        conn.close()


def test_compute_financial_start_defaults_to_financial_start():
    """本地没有财务数据且未指定起点时，从默认起点 20200101 开始。"""
    assert compute_financial_start(None, None) == date(2020, 1, 1)


def test_compute_price_window_full_ignores_latest():
    """full=True 时忽略本地已有历史，从 price_start 回补更早年度。"""
    start, skipped = compute_price_window(
        date(2023, 1, 3), "20200101", "20260101", full=True
    )
    assert start == date(2020, 1, 1)
    assert skipped is False


def test_compute_financial_start_uses_latest():
    """未指定起点时，从本地最新报告期开始。"""
    assert compute_financial_start(
        date(2025, 9, 30), None
    ) == date(2025, 9, 30)


def test_compute_financial_start_honors_explicit_start():
    """显式指定起点时，按用户起点全量重跑。"""
    assert compute_financial_start(
        date(2025, 9, 30), "20220101"
    ) == date(2022, 1, 1)
