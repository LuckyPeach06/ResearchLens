"""指数补录脚本 download_index.py 测试。

通过 monkeypatch 替换真实抓取函数，并用临时 DuckDB 验证脚本的
参数校验、增量跳过、全量重抓、失败退出码与数据落库结果。
"""

from __future__ import annotations

import sys
from datetime import date

import pandas as pd

from app.data.db import connect, init_schema
from scripts import download_index


def _sample_frame() -> pd.DataFrame:
    """构造两条可直接入库的沪深300行情。"""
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


def test_latest_index_trade_date(tmp_path):
    """查询最大交易日；没有数据时返回 None。"""
    conn = connect(tmp_path / "index.duckdb")
    try:
        init_schema(conn)
        assert download_index.latest_index_trade_date(conn, "000300") is None

        conn.execute(
            "INSERT INTO index_daily (index_code, trade_date, close) VALUES "
            "('000300', DATE '2025-01-02', 3820.40), "
            "('000300', DATE '2025-01-03', 3775.16)"
        )
        assert download_index.latest_index_trade_date(
            conn, "000300"
        ) == date(2025, 1, 3)
        assert download_index.latest_index_trade_date(conn, "000905") is None
    finally:
        conn.close()


def test_main_first_run_incremental_skip_and_full_rerun(
    tmp_path, monkeypatch
):
    """首次补录写入数据，二次运行增量跳过，--full 重抓幂等不增行。"""
    db_path = tmp_path / "index.duckdb"
    calls: list[tuple[str, str, str | None]] = []

    def fake_fetch(index_code, start_date, end_date=None):
        calls.append((index_code, start_date, end_date))
        return _sample_frame()

    monkeypatch.setattr(download_index, "fetch_index_prices", fake_fetch)
    base_argv = [
        "download_index.py",
        "--db",
        str(db_path),
        "--start",
        "20250101",
        "--end",
        "20250103",
    ]

    # 1. 首次运行：本地无数据，从 --start 抓到 --end。
    monkeypatch.setattr(sys, "argv", base_argv)
    assert download_index.main() == 0
    assert calls == [("000300", "20250101", "20250103")]

    conn = connect(db_path)
    try:
        assert conn.execute(
            "SELECT COUNT(*) FROM index_daily"
        ).fetchall()[0][0] == 2
    finally:
        conn.close()

    # 2. 再次运行：本地最新交易日已等于截止日期，跳过网络请求。
    assert download_index.main() == 0
    assert len(calls) == 1

    # 3. --full：忽略本地数据重新抓取，upsert 后行数仍为 2。
    monkeypatch.setattr(sys, "argv", base_argv + ["--full"])
    assert download_index.main() == 0
    assert len(calls) == 2
    assert calls[-1] == ("000300", "20250101", "20250103")

    conn = connect(db_path)
    try:
        assert conn.execute(
            "SELECT COUNT(*) FROM index_daily"
        ).fetchall()[0][0] == 2
    finally:
        conn.close()


def test_main_returns_1_when_fetch_fails(tmp_path, monkeypatch):
    """抓取失败返回退出码 1，数据库不写入半截数据。"""
    db_path = tmp_path / "index.duckdb"

    def broken_fetch(index_code, start_date, end_date=None):
        raise RuntimeError("模拟接口失败")

    monkeypatch.setattr(download_index, "fetch_index_prices", broken_fetch)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "download_index.py",
            "--db",
            str(db_path),
            "--end",
            "20250103",
        ],
    )

    assert download_index.main() == 1

    conn = connect(db_path)
    try:
        assert conn.execute(
            "SELECT COUNT(*) FROM index_daily"
        ).fetchall()[0][0] == 0
    finally:
        conn.close()


def test_main_returns_2_for_invalid_arguments(tmp_path, monkeypatch):
    """非法指数代码或起止顺序颠倒时返回退出码 2。"""
    db_path = tmp_path / "index.duckdb"

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "download_index.py",
            "--db",
            str(db_path),
            "--index-code",
            "600519",
        ],
    )
    assert download_index.main() == 2

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "download_index.py",
            "--db",
            str(db_path),
            "--start",
            "20250103",
            "--end",
            "20250102",
        ],
    )
    assert download_index.main() == 2
