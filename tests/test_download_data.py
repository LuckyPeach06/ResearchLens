import pandas as pd

from app.data.db import connect, init_schema
from app.data.download_data import insert_price_daily, to_market_symbol
from scripts.download_data import select_codes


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
