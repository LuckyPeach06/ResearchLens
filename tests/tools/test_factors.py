"""因子计算工具测试（动量 / 价值 / 质量）。

所有数据库测试都使用 tmp_path 下的临时 DuckDB，不读取真实
``data/research_lens.duckdb``，也不访问网络。

覆盖点：
1. 动量：60 个交易日收益、非交易日回退、不足 61 条与基期价格异常；
2. 价值与质量：年报期、非年报期 TTM 口径、市场化市值与缺失处理；
3. 数据对齐：as_of 默认最新交易日、report_lag_days 披露滞后；
4. 参数校验与返回结构：因子子集/去重、非法参数、JSON 可序列化；
5. 横截面面板：股票池排序、codes 过滤、缺失股票保留、统一基准日；
6. 异常处理与只读：数据库不存在/缺表/无行情报错、查询前后数据不变。
"""

from __future__ import annotations

import json
from datetime import date, timedelta

import duckdb
import pytest

from app.data.db import connect, init_schema
from app.tools.factors import (
    MOMENTUM_LOOKBACK_DAYS,
    SUPPORTED_FACTORS,
    calc_factor_panel,
    calc_factors,
)


# ---------------------------------------------------------------------------
# 测试数据构造
# ---------------------------------------------------------------------------


def _create_database(db_path, stock_rows=None, financial_rows=None, price_rows=None):
    """创建带表结构的临时 DuckDB 并写入测试数据。

    参数
    ----
    db_path:
        临时数据库路径。
    stock_rows:
        每项为 (code, name, industry, list_date, total_shares)。
    financial_rows:
        每项对应 financial_report 的 13 列。
    price_rows:
        每项为 (code, trade_date, close)。
    """
    conn = connect(db_path)
    try:
        init_schema(conn)
        for row in stock_rows or []:
            conn.execute(
                """
                INSERT INTO stock (code, name, industry, list_date, total_shares)
                VALUES (?, ?, ?, ?, ?)
                """,
                list(row),
            )
        for row in financial_rows or []:
            conn.execute(
                """
                INSERT INTO financial_report (
                    code, period, revenue, net_profit, total_assets,
                    total_liabilities, equity, minority_interest,
                    operating_cash_flow, gross_profit, total_shares,
                    income_missing, balance_missing
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                list(row),
            )
        for row in price_rows or []:
            conn.execute(
                "INSERT INTO price_daily (code, trade_date, close) VALUES (?, ?, ?)",
                list(row),
            )
    finally:
        conn.close()


def _stock_row(code="601088", name="中国神华", industry="煤炭"):
    """构造一行 stock 测试数据。"""
    return (code, name, industry, None, None)


def _financial_row(
    code="601088",
    period=date(2025, 12, 31),
    net_profit=200.0,
    equity=2000.0,
    total_shares=100,
    revenue=1000.0,
    gross_profit=350.0,
    income_missing=False,
    balance_missing=False,
):
    """构造一行 financial_report 测试数据，只关注因子相关字段。"""
    return (
        code,
        period,
        revenue,
        net_profit,
        5000.0,
        2000.0,
        equity,
        500.0,
        300.0,
        gross_profit,
        total_shares,
        income_missing,
        balance_missing,
    )


def _price_series(code="601088", start=date(2025, 1, 1), count=61, first=100.0, last=120.0):
    """构造 count 条收盘价（线性插值，首条 first、末条 last）。"""
    rows = []
    for index in range(count):
        value = first if count == 1 else first + (last - first) * index / (count - 1)
        rows.append((code, start + timedelta(days=index), value))
    return rows


# ---------------------------------------------------------------------------
# 动量因子
# ---------------------------------------------------------------------------


def test_momentum_uses_60_trading_day_return_and_as_of_fallback(tmp_path):
    """61 条有效收盘价计算 60 个交易日收益；非交易日回退最近交易日。"""
    db_path = tmp_path / "factors.duckdb"
    prices = _price_series(count=MOMENTUM_LOOKBACK_DAYS + 1, first=100.0, last=120.0)
    _create_database(db_path, stock_rows=[_stock_row()], price_rows=prices)
    last_date = prices[-1][1]

    result = calc_factors(
        "601088",
        as_of=last_date.isoformat(),
        factors=["momentum"],
        db_path=db_path,
    )

    assert result["code"] == "601088"
    assert result["company_name"] == "中国神华"
    assert result["industry"] == "煤炭"
    assert result["as_of"] == last_date.isoformat()
    assert result["trade_date"] == last_date.isoformat()
    assert list(result["factors"]) == ["momentum"]
    momentum = result["factors"]["momentum"]
    assert momentum["value"] == pytest.approx(0.2)
    assert momentum["formula"] == "latest_close / base_close - 1"
    assert momentum["reason"] == ""
    assert momentum["inputs"]["latest_close"]["value"] == pytest.approx(120.0)
    assert momentum["inputs"]["base_close"]["value"] == pytest.approx(100.0)
    assert momentum["inputs"]["base_close"]["trade_date"] == prices[0][1].isoformat()

    # as_of 为非交易日时使用之前最近交易日，收益不变。
    later = last_date + timedelta(days=10)
    fallback = calc_factors(
        "601088",
        as_of=later.isoformat(),
        factors=["momentum"],
        db_path=db_path,
    )
    assert fallback["as_of"] == later.isoformat()
    assert fallback["trade_date"] == last_date.isoformat()
    assert fallback["factors"]["momentum"]["value"] == pytest.approx(0.2)

    # 不传 as_of 时默认取 price_daily 最新交易日。
    default_result = calc_factors("601088", factors=["momentum"], db_path=db_path)
    assert default_result["as_of"] == last_date.isoformat()
    assert default_result["factors"]["momentum"]["value"] == pytest.approx(0.2)


def test_momentum_missing_history_and_invalid_base_price(tmp_path):
    """行情不足 61 条或 60 日前收盘价非正时返回 None 与原因。"""
    db_path = tmp_path / "factors.duckdb"
    short_prices = _price_series(count=30, first=100.0, last=110.0)
    _create_database(
        db_path,
        stock_rows=[_stock_row("601088"), _stock_row("600519", "贵州茅台", "白酒")],
        price_rows=short_prices,  # 601088 只有 30 条
    )
    short = calc_factors(
        "601088",
        factors=["momentum"],
        db_path=db_path,
    )
    momentum = short["factors"]["momentum"]
    assert momentum["value"] is None
    assert "行情不足 61 个交易日" in momentum["reason"]
    assert short["trade_date"] == short_prices[-1][1].isoformat()

    # 基期价格为 0：61 条足够但 base_close <= 0。
    zero_base_prices = _price_series(code="600519", count=61, first=0.0, last=120.0)
    zero_db = tmp_path / "zero.duckdb"
    _create_database(
        zero_db,
        stock_rows=[_stock_row("600519", "贵州茅台", "白酒")],
        price_rows=zero_base_prices,
    )
    zero = calc_factors("600519", factors=["momentum"], db_path=zero_db)
    assert zero["factors"]["momentum"]["value"] is None
    assert "<= 0" in zero["factors"]["momentum"]["reason"]


# ---------------------------------------------------------------------------
# 价值与质量因子
# ---------------------------------------------------------------------------


def test_value_and_quality_annual_report(tmp_path):
    """年报期：value 为 E/P 与 B/P 平均，quality 为 ROE。"""
    db_path = tmp_path / "factors.duckdb"
    _create_database(
        db_path,
        stock_rows=[_stock_row()],
        financial_rows=[
            _financial_row(
                period=date(2025, 12, 31),
                net_profit=200.0,
                equity=2000.0,
                total_shares=100,
            )
        ],
        price_rows=[("601088", date(2025, 12, 31), 12.0)],
    )

    result = calc_factors("601088", as_of="2025-12-31", db_path=db_path)

    assert result["report_period"] == "2025-12-31"
    assert result["trade_date"] == "2025-12-31"
    # market_cap = 12 * 100 = 1200
    # E/P = 200 / 1200, B/P = 2000 / 1200, value = 平均
    value = result["factors"]["value"]
    quality = result["factors"]["quality"]
    assert value["value"] == pytest.approx((200 / 1200 + 2000 / 1200) / 2)
    assert value["formula"] == "(ttm_net_profit / market_cap + equity / market_cap) / 2"
    assert value["inputs"]["market_cap"]["value"] == pytest.approx(1200.0)
    assert value["inputs"]["earnings_yield"]["value"] == pytest.approx(200 / 1200)
    assert value["inputs"]["book_to_price"]["value"] == pytest.approx(2000 / 1200)
    assert quality["value"] == pytest.approx(0.1)
    assert quality["formula"] == "ttm_net_profit / equity"
    assert quality["inputs"]["ttm_net_profit"]["value"] == pytest.approx(200.0)

    # 全部支持因子按默认顺序返回且可 JSON 序列化。
    full = calc_factors("601088", as_of="2025-12-31", db_path=db_path)
    assert list(full["factors"]) == list(SUPPORTED_FACTORS)
    json.dumps(full, allow_nan=False)


def test_value_and_quality_non_annual_ttm(tmp_path):
    """非年报期 TTM = 本期 + 上年年报 - 上年同期。"""
    db_path = tmp_path / "factors.duckdb"
    _create_database(
        db_path,
        stock_rows=[_stock_row()],
        financial_rows=[
            _financial_row(period=date(2025, 9, 30), net_profit=120.0, equity=2000.0),
            _financial_row(period=date(2024, 12, 31), net_profit=160.0, equity=2000.0),
            _financial_row(period=date(2024, 9, 30), net_profit=100.0, equity=2000.0),
        ],
        price_rows=[("601088", date(2025, 10, 15), 10.0)],
    )

    result = calc_factors("601088", as_of="2025-10-15", db_path=db_path)

    assert result["report_period"] == "2025-09-30"
    # TTM = 120 + 160 - 100 = 180; market_cap = 10 * 100 = 1000
    # value = (180/1000 + 2000/1000)/2 = 1.09; quality = 180/2000 = 0.09
    value = result["factors"]["value"]
    quality = result["factors"]["quality"]
    assert value["inputs"]["ttm_net_profit"]["value"] == pytest.approx(180.0)
    assert value["value"] == pytest.approx(1.09)
    assert quality["value"] == pytest.approx(0.09)
    assert quality["inputs"]["ttm_net_profit"]["value"] == pytest.approx(180.0)


def test_report_lag_days_excludes_recent_report(tmp_path):
    """report_lag_days 控制财报可用日：滞后期内只使用更早的报告期。"""
    db_path = tmp_path / "factors.duckdb"
    _create_database(
        db_path,
        stock_rows=[_stock_row()],
        financial_rows=[
            _financial_row(period=date(2025, 12, 31), net_profit=300.0, equity=2000.0),
            _financial_row(period=date(2024, 12, 31), net_profit=200.0, equity=2000.0),
        ],
        price_rows=[("601088", date(2026, 1, 15), 10.0)],
    )

    without_lag = calc_factors(
        "601088", as_of="2026-01-15", report_lag_days=0, db_path=db_path
    )
    assert without_lag["report_period"] == "2025-12-31"
    assert without_lag["factors"]["quality"]["value"] == pytest.approx(0.15)

    with_lag = calc_factors(
        "601088", as_of="2026-01-15", report_lag_days=30, db_path=db_path
    )
    assert with_lag["report_period"] == "2024-12-31"
    assert with_lag["factors"]["quality"]["value"] == pytest.approx(0.1)
    assert with_lag["report_lag_days"] == 30


def test_missing_financial_flags_and_price_return_none_with_reason(tmp_path):
    """缺财报、缺失标记、股本/权益非法、缺价格时返回 None 且不补 0。"""
    db_path = tmp_path / "missing.duckdb"
    _create_database(
        db_path,
        stock_rows=[
            _stock_row("601088"),
            _stock_row("600519", "贵州茅台", "白酒"),
            _stock_row("600900", "长江电力", "公用事业"),
            _stock_row("300750", "宁德时代", "电池"),
            _stock_row("601012", "隆基绿能", "光伏"),
        ],
        financial_rows=[
            # 600519：利润表缺失
            _financial_row(code="600519", period=date(2025, 12, 31), income_missing=True),
            # 600900：资产负债表缺失 + 股本为 0
            _financial_row(
                code="600900",
                period=date(2025, 12, 31),
                balance_missing=True,
                total_shares=0,
            ),
            # 300750：TTM 净利润为负、权益为负
            _financial_row(
                code="300750",
                period=date(2025, 12, 31),
                net_profit=-50.0,
                equity=-10.0,
            ),
            # 601088：报告期 2019 年，as_of 取 2020-01-01 时没有 <= as_of 的行情
            _financial_row(code="601088", period=date(2019, 12, 31)),
        ],
        price_rows=[
            ("600519", date(2025, 12, 31), 12.0),
            ("600900", date(2025, 12, 31), 12.0),
            ("300750", date(2025, 12, 31), 12.0),
        ],
    )

    # 无财报：601012 在 2025-12-31 没有可用财报
    no_report = calc_factors(
        "601012", as_of="2025-12-31", factors=["value", "quality"], db_path=db_path
    )
    assert no_report["report_period"] is None
    assert no_report["factors"]["value"]["value"] is None
    assert "financial_report 中不存在 601012" in no_report["factors"]["value"]["reason"]
    assert no_report["factors"]["quality"]["value"] is None

    # 利润表缺失：TTM 与质量/价值不可用
    income_missing = calc_factors(
        "600519", as_of="2025-12-31", factors=["value", "quality"], db_path=db_path
    )
    assert income_missing["factors"]["value"]["value"] is None
    assert "利润表缺失" in income_missing["factors"]["value"]["reason"]
    assert "利润表缺失" in income_missing["factors"]["quality"]["reason"]

    # 资产负债表缺失 + total_shares = 0
    balance_missing = calc_factors(
        "600900", as_of="2025-12-31", factors=["value", "quality"], db_path=db_path
    )
    value_reason = balance_missing["factors"]["value"]["reason"]
    quality_reason = balance_missing["factors"]["quality"]["reason"]
    assert "资产负债表缺失" in value_reason
    assert "total_shares <= 0" in value_reason
    assert "资产负债表缺失" in quality_reason

    # TTM 净利润为负、权益为负
    negative = calc_factors(
        "300750", as_of="2025-12-31", factors=["value", "quality"], db_path=db_path
    )
    assert negative["factors"]["value"]["value"] is None
    assert "TTM 净利润 <= 0" in negative["factors"]["value"]["reason"]
    assert "equity <= 0" in negative["factors"]["value"]["reason"]
    assert negative["factors"]["quality"]["value"] is None
    assert "equity <= 0" in negative["factors"]["quality"]["reason"]

    # 有财报但没有 as_of 之前的价格：价值/质量仍可算，但价值缺价格不可用
    no_price = calc_factors(
        "601088",
        as_of="2020-01-01",
        factors=["value", "quality"],
        db_path=db_path,
    )
    assert no_price["report_period"] == "2019-12-31"
    assert no_price["trade_date"] is None
    assert no_price["factors"]["value"]["value"] is None
    assert "price_daily 中不存在" in no_price["factors"]["value"]["reason"]
    assert no_price["factors"]["quality"]["value"] == pytest.approx(0.1)


def test_ttm_prior_period_missing_blocks_value_and_quality(tmp_path):
    """非年报期缺少上年同期/上年年报时 TTM 不可用，返回原因。"""
    db_path = tmp_path / "ttm_missing.duckdb"
    _create_database(
        db_path,
        stock_rows=[_stock_row()],
        financial_rows=[_financial_row(period=date(2025, 9, 30), net_profit=120.0)],
        price_rows=[("601088", date(2025, 10, 15), 10.0)],
    )

    result = calc_factors(
        "601088", as_of="2025-10-15", factors=["value", "quality"], db_path=db_path
    )
    value_reason = result["factors"]["value"]["reason"]
    assert "上年年报（2024-12-31）财务数据缺失" in value_reason
    assert "上年同期（2024-09-30）财务数据缺失" in value_reason
    assert result["factors"]["value"]["value"] is None
    assert result["factors"]["quality"]["value"] is None


# ---------------------------------------------------------------------------
# 参数校验与面板接口
# ---------------------------------------------------------------------------


def test_parameter_validation_and_factor_subset(tmp_path):
    """非法参数抛 ValueError；因子子集去重保序。"""
    db_path = tmp_path / "factors.duckdb"
    _create_database(
        db_path,
        stock_rows=[_stock_row()],
        financial_rows=[_financial_row(period=date(2025, 12, 31))],
        price_rows=[("601088", date(2025, 12, 31), 12.0)],
    )

    with pytest.raises(ValueError):
        calc_factors("123", db_path=db_path)
    with pytest.raises(ValueError):
        calc_factors("601088", as_of="2025-13-40", db_path=db_path)
    with pytest.raises(ValueError):
        calc_factors("601088", factors=[], db_path=db_path)
    with pytest.raises(ValueError):
        calc_factors("601088", factors=["unknown"], db_path=db_path)
    with pytest.raises(ValueError):
        calc_factors("601088", factors=[123], db_path=db_path)  # type: ignore[list-item]
    for bad_lag in (-1, True, "30", 1.5):
        with pytest.raises(ValueError):
            calc_factors(
                "601088",
                report_lag_days=bad_lag,  # type: ignore[arg-type]
                db_path=db_path,
            )

    subset = calc_factors(
        "601088",
        as_of="2025-12-31",
        factors=["quality", "momentum", "quality"],
        db_path=db_path,
    )
    assert list(subset["factors"]) == ["quality", "momentum"]

    with pytest.raises(ValueError):
        calc_factor_panel(codes=[], db_path=db_path)
    with pytest.raises(ValueError):
        calc_factor_panel(codes=["bad"], db_path=db_path)


def test_factor_panel_universe_alignment_and_codes_filter(tmp_path):
    """横截面面板统一基准日、按代码排序、缺失代码保留条目且与单股一致。"""
    db_path = tmp_path / "panel.duckdb"
    _create_database(
        db_path,
        stock_rows=[
            _stock_row("600900", "长江电力", "公用事业"),
            _stock_row("601088", "中国神华", "煤炭"),
        ],
        financial_rows=[
            _financial_row(code="600900", period=date(2025, 12, 31), net_profit=150.0, equity=1000.0),
            _financial_row(code="601088", period=date(2025, 12, 31), net_profit=200.0, equity=2000.0),
        ],
        price_rows=[
            ("600900", date(2025, 12, 30), 9.0),
            ("601088", date(2025, 12, 31), 12.0),
        ],
    )

    panel = calc_factor_panel(as_of="2025-12-31", db_path=db_path)

    assert panel["as_of"] == "2025-12-31"
    assert panel["trade_date"] == "2025-12-31"
    assert panel["factors"] == list(SUPPORTED_FACTORS)
    assert [item["code"] for item in panel["items"]] == ["600900", "601088"]
    assert all(item["as_of"] == "2025-12-31" for item in panel["items"])
    assert panel["items"][0]["trade_date"] == "2025-12-30"
    assert panel["items"][1]["trade_date"] == "2025-12-31"

    single = calc_factors("601088", as_of="2025-12-31", db_path=db_path)
    assert panel["items"][1] == single

    filtered = calc_factor_panel(
        as_of="2025-12-31",
        factors=["value"],
        codes=["601088", "600900", "601088", "999999"],
        db_path=db_path,
    )
    assert filtered["factors"] == ["value"]
    assert [item["code"] for item in filtered["items"]] == [
        "601088",
        "600900",
        "999999",
    ]
    missing = filtered["items"][2]
    assert missing["company_name"] is None
    assert missing["factors"]["value"]["value"] is None
    assert "financial_report 中不存在 999999" in missing["factors"]["value"]["reason"]
    assert missing["trade_date"] is None


# ---------------------------------------------------------------------------
# 异常处理与只读
# ---------------------------------------------------------------------------


def test_missing_database_and_bad_schema_raise_runtime_error(tmp_path):
    """数据库不存在、缺少业务表、无行情数据时转换为 RuntimeError。"""
    missing_path = tmp_path / "not_exists.duckdb"
    with pytest.raises(RuntimeError, match="财务数据库不存在"):
        calc_factors("601088", db_path=missing_path)
    with pytest.raises(RuntimeError, match="财务数据库不存在"):
        calc_factor_panel(db_path=missing_path)

    empty_db = tmp_path / "empty.duckdb"
    conn = duckdb.connect(str(empty_db))
    conn.close()
    with pytest.raises(RuntimeError, match="查询财务数据失败"):
        calc_factors("601088", as_of="2025-12-31", db_path=empty_db)
    with pytest.raises(RuntimeError, match="查询财务数据失败"):
        calc_factor_panel(as_of="2025-12-31", db_path=empty_db)

    no_price_db = tmp_path / "no_price.duckdb"
    _create_database(no_price_db, stock_rows=[_stock_row()])
    with pytest.raises(RuntimeError, match="price_daily 中没有可用行情数据"):
        calc_factors("601088", db_path=no_price_db)


def test_calc_is_read_only_and_database_rows_unchanged(tmp_path):
    """因子查询只读：调用前后表行数与数据保持一致。"""
    db_path = tmp_path / "readonly.duckdb"
    prices = _price_series(count=61, first=100.0, last=120.0)
    _create_database(
        db_path,
        stock_rows=[_stock_row()],
        financial_rows=[_financial_row(period=date(2025, 12, 31))],
        price_rows=prices,
        )

    conn = duckdb.connect(str(db_path))
    try:
        before_prices = conn.execute("SELECT COUNT(*) FROM price_daily").fetchone()[0]
        before_fin = conn.execute("SELECT COUNT(*) FROM financial_report").fetchone()[0]
    finally:
        conn.close()

    calc_factors("601088", as_of=prices[-1][1].isoformat(), db_path=db_path)
    calc_factor_panel(as_of=prices[-1][1].isoformat(), db_path=db_path)

    conn = duckdb.connect(str(db_path))
    try:
        after_prices = conn.execute("SELECT COUNT(*) FROM price_daily").fetchone()[0]
        after_fin = conn.execute("SELECT COUNT(*) FROM financial_report").fetchone()[0]
    finally:
        conn.close()
    assert (after_prices, after_fin) == (before_prices, before_fin)
