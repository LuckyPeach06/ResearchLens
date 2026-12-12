from datetime import datetime
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[2]))

import akshare as ak
import duckdb
import pandas as pd

from app.data.db import connect

PRICE_COLUMNS = ["code", "trade_date", "open", "high", "low", "close", "volume", "amount"]


def to_market_symbol(code: str) -> str:
    """把 6 位代码转换成新浪/腾讯接口需要的交易所前缀。"""
    if code.startswith("6"):
        return f"sh{code}"
    if code.startswith(("0", "3")):
        return f"sz{code}"
    if code.startswith(("4", "8")):
        return f"bj{code}"
    raise ValueError(f"无法识别交易所：{code}")

def fetch_prices(code: str, start_date: str, end_date: str) -> pd.DataFrame:
    """获取行情数据，并进行数据清洗"""
    if end_date is None:
        end_date = datetime.now().strftime("%Y%m%d")
    
    market_code = to_market_symbol(code)

    raw = ak.stock_zh_a_hist_tx(
        symbol=market_code,
        start_date=start_date,
        end_date=end_date,
        adjust=""
    )

    if raw is None or raw.empty:
        return pd.DataFrame(columns=PRICE_COLUMNS)
    return pd.DataFrame(
            {
                "code": code,
                "trade_date": pd.to_datetime(raw["date"]).dt.date,
                "open": pd.to_numeric(raw["open"], errors="coerce"),
                "high": pd.to_numeric(raw["high"], errors="coerce"),
                "low": pd.to_numeric(raw["low"], errors="coerce"),
                "close": pd.to_numeric(raw["close"], errors="coerce"),
                # 腾讯接口的 volume 是浮点数，部分值带 0.000000004 这类二进制误差；
                # 直接 astype("Int64") 会报 cannot safely cast，先 round 再转可空整数。
                # 不用 fillna(0)：缺失成交量应保持 NULL，0 只表示真实成交量为 0。
                "volume": pd.to_numeric(raw["volume"], errors="coerce").round().astype("Int64"),
                "amount": pd.to_numeric(raw["amount"], errors="coerce"),
            }
        )

def insert_price_daily(conn: duckdb.DuckDBPyConnection, df: pd.DataFrame) -> None:
    """行情数据入库，按 (code, trade_date) 幂等 upsert。"""
    if df is None or df.empty:
        return

    conn.register("price_daily_temp", df)

    try:
        conn.execute("""
INSERT INTO price_daily (code, trade_date, open, high, low, close, volume, amount)
            SELECT code, trade_date, open, high, low, close, volume, amount
            FROM price_daily_temp
            ON CONFLICT (code, trade_date) DO UPDATE SET
                open = EXCLUDED.open,
                high = EXCLUDED.high,
                low = EXCLUDED.low,
                close = EXCLUDED.close,
                volume = EXCLUDED.volume,
                amount = EXCLUDED.amount;
""")
    finally:
        conn.unregister("price_daily_temp")


if __name__ == "__main__":
    df = fetch_prices("601088", "20230101", "20260101")
    conn = connect()
    insert_price_daily(conn, df)
    insert_price_daily(conn, df)
    conn.close()