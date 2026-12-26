"""指数行情抓取与入库测试。

所有测试都使用临时 DuckDB 或 monkeypatch 模拟网络接口，不访问真实
AkShare/腾讯接口，也不读取项目主库。

覆盖点：
1. 指数代码校验与交易所前缀转换；
2. 接口返回数据清洗、日期排序、字段结构校验与空响应；
3. 网络失败重试与最终失败异常；
4. index_daily 幂等 upsert、同批去重与空数据跳过；
5. 增量抓取窗口与全量重抓规则。
"""

from __future__ import annotations

from datetime import date

import pandas as pd
import pytest

from app.data import index_prices
from app.data.db import connect, init_schema
from app.data.index_prices import (
    INDEX_COLUMNS,
    compute_index_window,
    fetch_index_prices,
    insert_index_daily,
    to_index_symbol,
)


# ---------------------------------------------------------------------------
# 测试数据构造
# ---------------------------------------------------------------------------


def _raw_index_frame() -> pd.DataFrame:
    """构造一份与腾讯指数接口字段一致的原始 DataFrame。

    日期故意倒序，用于验证清洗后会按交易日升序排列；amount/high/low
    等字段只填可区分的数值。
    """
    return pd.DataFrame(
        {
            "date": ["2025-01-03", "2025-01-02"],
            "open": [3825.24, 3931.82],
            "close": [3775.16, 3820.40],
            "high": [3835.94, 3934.20],
            "low": [3767.67, 3796.34],
            "volume": [17534270000.4, 21789870000.0],
            "turnover": [0.0055, 0.0068],
            "amount": [304322800000.0, 388636600000.0],
        }
    )


def _clean_index_frame() -> pd.DataFrame:
    """构造可直接入库的标准指数行情 DataFrame。"""
    return pd.DataFrame(
        {
            "index_code": ["000300", "000300"],
            "trade_date": [date(2025, 1, 2), date(2025, 1, 3)],
            "open": [3931.82, 3825.24],
            "high": [3934.20, 3835.94],
            "low": [3796.34, 3767.67],
            "close": [3820.40, 3775.16],
            "volume": [21789870000, 17534270000],
            "amount": [388636600000.0, 304322800000.0],
        }
    )


# ---------------------------------------------------------------------------
# 指数代码与符号转换
# ---------------------------------------------------------------------------


def test_to_index_symbol_accepts_sh_and_sz_prefix():
    """000 开头加 sh，399 开头加 sz，并自动去掉首尾空白。"""
    assert to_index_symbol("000300") == "sh000300"
    assert to_index_symbol(" 399300 ") == "sz399300"


@pytest.mark.parametrize("value", ["600519", "300750", "00030", "abcdef", 300])
def test_to_index_symbol_rejects_invalid_code(value):
    """非 6 位数字字符串或非支持前缀的指数代码抛 ValueError。"""
    with pytest.raises(ValueError):
        to_index_symbol(value)


# ---------------------------------------------------------------------------
# 抓取与清洗
# ---------------------------------------------------------------------------


def test_fetch_index_prices_cleans_and_sorts(monkeypatch):
    """抓取结果按标准列输出、日期转 date、按交易日升序并丢弃换手率。"""
    captured = {}

    def fake_index_daily(**kwargs):
        captured.update(kwargs)
        raw = _raw_index_frame()
        # 追加一行日期无法解析的脏数据，验证会被丢弃。
        dirty = pd.DataFrame(
            {
                "date": ["not-a-date"],
                "open": [1.0],
                "close": [1.0],
                "high": [1.0],
                "low": [1.0],
                "volume": [1.0],
                "turnover": [0.0],
                "amount": [1.0],
            }
        )
        return pd.concat([raw, dirty], ignore_index=True)

    monkeypatch.setattr(
        index_prices.ak, "index_zh_daily_tx", fake_index_daily
    )

    df = fetch_index_prices("000300", "20250102", "2025-01-03")

    assert captured == {
        "symbol": "sh000300",
        "start_date": "20250102",
        "end_date": "20250103",
    }
    assert list(df.columns) == INDEX_COLUMNS
    assert df["index_code"].tolist() == ["000300", "000300"]
    assert df["trade_date"].tolist() == [date(2025, 1, 2), date(2025, 1, 3)]
    # 17534270000.4 四舍五入为 17534270000，验证 volume 已转整数。
    assert df["volume"].tolist() == [21789870000, 17534270000]
    assert df["close"].tolist() == pytest.approx([3820.40, 3775.16])
    assert "turnover" not in df.columns


def test_fetch_index_prices_returns_empty_frame_on_no_data(monkeypatch):
    """接口返回空表时返回带标准列名的空 DataFrame。"""
    monkeypatch.setattr(
        index_prices.ak,
        "index_zh_daily_tx",
        lambda **kwargs: pd.DataFrame(),
    )

    df = fetch_index_prices("000300", "20250101", "20250101")

    assert df.empty
    assert list(df.columns) == INDEX_COLUMNS


def test_fetch_index_prices_rejects_missing_columns(monkeypatch):
    """接口返回缺少必要字段时抛 RuntimeError，避免写出残缺数据。"""
    monkeypatch.setattr(
        index_prices.ak,
        "index_zh_daily_tx",
        lambda **kwargs: pd.DataFrame({"date": ["2025-01-02"]}),
    )

    with pytest.raises(RuntimeError, match="返回字段缺失"):
        fetch_index_prices("000300", "20250102", "20250102")


def test_fetch_index_prices_validates_arguments():
    """非法指数代码、日期格式和起止顺序都在请求接口前报错。"""
    with pytest.raises(ValueError):
        fetch_index_prices("600519")
    with pytest.raises(ValueError):
        fetch_index_prices("000300", "2025-13-01", "20250102")
    with pytest.raises(ValueError, match="start_date 不能晚于 end_date"):
        fetch_index_prices("000300", "20250103", "20250102")


def test_fetch_index_prices_retries_then_succeeds(monkeypatch):
    """前两次接口异常时按退避等待后重试，第三次成功返回数据。"""
    calls = {"count": 0}
    sleeps: list[float] = []

    def flaky_index_daily(**kwargs):
        calls["count"] += 1
        if calls["count"] < 3:
            raise ConnectionError("模拟网络抖动")
        return _raw_index_frame()

    monkeypatch.setattr(
        index_prices.ak, "index_zh_daily_tx", flaky_index_daily
    )
    monkeypatch.setattr(index_prices.time, "sleep", sleeps.append)

    df = fetch_index_prices("000300", "20250102", "20250103")

    assert len(df) == 2
    assert calls["count"] == 3
    assert sleeps == [
        index_prices.INDEX_FETCH_RETRY_DELAY_SECONDS,
        index_prices.INDEX_FETCH_RETRY_DELAY_SECONDS * 2,
    ]


def test_fetch_index_prices_raises_after_retries_exhausted(monkeypatch):
    """所有重试都失败时包装为 RuntimeError 并保留原始异常信息。"""
    calls = {"count": 0}

    def broken_index_daily(**kwargs):
        calls["count"] += 1
        raise ConnectionError("模拟持续断连")

    monkeypatch.setattr(
        index_prices.ak, "index_zh_daily_tx", broken_index_daily
    )
    monkeypatch.setattr(index_prices.time, "sleep", lambda _seconds: None)

    with pytest.raises(RuntimeError, match="抓取指数行情失败"):
        fetch_index_prices("000300", "20250102", "20250103")

    assert calls["count"] == index_prices.INDEX_FETCH_RETRIES


# ---------------------------------------------------------------------------
# 入库
# ---------------------------------------------------------------------------


def test_insert_index_daily_is_idempotent_and_updates(tmp_path):
    """重复写入不新增行，同一日期更新字段，返回值等于实际写入行数。"""
    conn = connect(tmp_path / "index.duckdb")
    try:
        init_schema(conn)

        first = insert_index_daily(conn, _clean_index_frame())
        assert first == 2
        assert conn.execute(
            "SELECT COUNT(*) FROM index_daily"
        ).fetchall()[0][0] == 2

        # 重复写同一批数据：主键冲突转为更新，行数不变。
        second = insert_index_daily(conn, _clean_index_frame())
        assert second == 2
        assert conn.execute(
            "SELECT COUNT(*) FROM index_daily"
        ).fetchall()[0][0] == 2

        # 修改 2025-01-03 的收盘价后重写，验证 DO UPDATE 生效。
        updated = _clean_index_frame()
        updated.loc[
            updated["trade_date"] == date(2025, 1, 3), "close"
        ] = 3999.99
        insert_index_daily(conn, updated)

        rows = conn.execute(
            "SELECT index_code, trade_date, close FROM index_daily "
            "ORDER BY trade_date"
        ).fetchall()
        assert rows == [
            ("000300", date(2025, 1, 2), 3820.40),
            ("000300", date(2025, 1, 3), 3999.99),
        ]
    finally:
        conn.close()


def test_insert_index_daily_deduplicates_within_batch(tmp_path):
    """同一批数据内重复主键保留最后一条，避免同一语句多次命中同一行。"""
    conn = connect(tmp_path / "index.duckdb")
    try:
        init_schema(conn)
        batch = pd.DataFrame(
            {
                "index_code": ["000300", "000300"],
                "trade_date": [date(2025, 1, 2), date(2025, 1, 2)],
                "open": [3900.0, 3901.0],
                "high": [3910.0, 3911.0],
                "low": [3890.0, 3891.0],
                "close": [3900.0, 3901.0],
                "volume": [100, 200],
                "amount": [1.0, 2.0],
            }
        )

        assert insert_index_daily(conn, batch) == 1
        row = conn.execute(
            "SELECT close, volume FROM index_daily"
        ).fetchall()[0]
        assert row == (3901.0, 200)
    finally:
        conn.close()


def test_insert_index_daily_skips_empty_and_rejects_missing_columns(tmp_path):
    """空 DataFrame 不写库也不报错；缺字段时抛 ValueError。"""
    conn = connect(tmp_path / "index.duckdb")
    try:
        init_schema(conn)
        assert insert_index_daily(conn, pd.DataFrame()) == 0
        assert insert_index_daily(conn, None) == 0

        with pytest.raises(ValueError, match="缺少字段"):
            insert_index_daily(
                conn,
                pd.DataFrame({"index_code": ["000300"]}),
            )
        assert conn.execute(
            "SELECT COUNT(*) FROM index_daily"
        ).fetchall()[0][0] == 0
    finally:
        conn.close()


# ---------------------------------------------------------------------------
# 增量窗口
# ---------------------------------------------------------------------------


def test_compute_index_window_without_latest():
    """本地无数据时从 start_date 开始，不跳过。"""
    start, skipped = compute_index_window(
        None, "20230101", "20231231"
    )
    assert start == date(2023, 1, 1)
    assert skipped is False


def test_compute_index_window_with_latest():
    """本地已有数据时从最新交易日下一天增量抓取。"""
    start, skipped = compute_index_window(
        date(2023, 12, 31), "20230101", "20240131"
    )
    assert start == date(2024, 1, 1)
    assert skipped is False


def test_compute_index_window_skips_when_up_to_date():
    """本地最新交易日已到截止日期时跳过请求。"""
    start, skipped = compute_index_window(
        date(2024, 1, 1), "20230101", "20240101"
    )
    assert start == date(2024, 1, 2)
    assert skipped is True


def test_compute_index_window_full_ignores_latest():
    """full=True 时忽略本地最新交易日，从 start_date 全量重抓。"""
    start, skipped = compute_index_window(
        date(2024, 1, 1), "20230101", "20240101", full=True
    )
    assert start == date(2023, 1, 1)
    assert skipped is False


def test_compute_index_window_rejects_reversed_range():
    """start_date 晚于 end_date 时抛 ValueError。"""
    with pytest.raises(ValueError, match="start_date 不能晚于 end_date"):
        compute_index_window(None, "20250103", "20250102")
