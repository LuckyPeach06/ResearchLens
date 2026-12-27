"""财务指标计算工具测试。

所有测试使用 tmp_path 下的临时 DuckDB，不读取真实的
data/research_lens.duckdb，也不访问网络。

覆盖点：
1. 年报与季度口径：毛利率、ROE、同比、PE（TTM）、PB 的数值与公式；
2. 可回溯性：每个指标的 formula、inputs 来源、报告期和交易日；
3. 边界条件：分母为 0/负数、亏损公司、缺失报表标记、缺失上年同期、缺失行情；
4. 参数校验与异常包装。
"""

import json
from datetime import date

import pytest

from app.data.db import connect, init_schema
from app.tools.metrics import (
    MAX_SERIES_PERIODS,
    SUPPORTED_METRICS,
    calc_metrics,
    calc_metrics_series,
)


# ---------------------------------------------------------------------------
# 测试数据构造
# ---------------------------------------------------------------------------

def _create_database(
    db_path,
    stock_rows=None,
    financial_rows=None,
    price_rows=None,
):
    """创建带表结构的临时 DuckDB，并写入测试数据。

    参数
    ----
    db_path:
        临时数据库路径。
    stock_rows:
        每个元素为 (code, name, industry, list_date, total_shares)。
    financial_rows:
        每个元素为 financial_report 的 13 列元组。
    price_rows:
        每个元素为 (code, trade_date, close)，其余行情列留空。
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
                """
                INSERT INTO price_daily (code, trade_date, close)
                VALUES (?, ?, ?)
                """,
                list(row),
            )
    finally:
        conn.close()


def _financial_row(
    code="601088",
    period=date(2025, 12, 31),
    revenue=1000.0,
    net_profit=200.0,
    equity=2500.0,
    gross_profit=350.0,
    total_shares=100,
    income_missing=False,
    balance_missing=False,
):
    """构造一行 financial_report 测试数据，只覆盖指标计算相关字段。"""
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


def _stock_row(code="601088", name="中国神华"):
    """构造一行 stock 测试数据。"""
    return (code, name, "煤炭", None, None)


# ---------------------------------------------------------------------------
# 正常计算与可回溯性
# ---------------------------------------------------------------------------

def test_calc_metrics_annual_returns_all_metrics_with_traceability(tmp_path):
    """年报期间：6 个指标数值正确，inputs/formula 可回溯，结果可 JSON 序列化。"""
    db_path = tmp_path / "metrics.duckdb"
    _create_database(
        db_path,
        stock_rows=[_stock_row()],
        financial_rows=[
            _financial_row(
                period=date(2024, 12, 31),
                revenue=800.0,
                net_profit=160.0,
                equity=2000.0,
                gross_profit=280.0,
            ),
            _financial_row(
                period=date(2025, 12, 31),
                revenue=1000.0,
                net_profit=200.0,
                equity=2500.0,
                gross_profit=350.0,
            ),
        ],
        price_rows=[
            ("601088", date(2025, 12, 30), 10.0),
            ("601088", date(2025, 12, 31), 12.0),
            ("601088", date(2026, 1, 2), 20.0),
        ],
    )

    result = calc_metrics(
        "601088",
        list(SUPPORTED_METRICS),
        "2025-12-31",
        db_path=db_path,
    )

    assert result["code"] == "601088"
    assert result["company_name"] == "中国神华"
    assert result["period"] == "2025-12-31"

    metrics = result["metrics"]
    assert list(metrics.keys()) == list(SUPPORTED_METRICS)

    # 毛利率 = 350 / 1000；ROE = 200 / 2500；同比均为 25%。
    assert metrics["gross_margin"]["value"] == pytest.approx(0.35)
    assert metrics["roe"]["value"] == pytest.approx(0.08)
    assert metrics["revenue_yoy"]["value"] == pytest.approx(0.25)
    assert metrics["profit_yoy"]["value"] == pytest.approx(0.25)

    # 年报 PE 的 TTM 净利润直接取当年净利润：
    # 市值 = 12 * 100 = 1200；PE = 1200 / 200 = 6；PB = 1200 / 2500 = 0.48。
    assert metrics["pe"]["value"] == pytest.approx(6.0)
    assert metrics["pb"]["value"] == pytest.approx(0.48)

    # 每个指标都返回公式、输入明细和空 reason。
    for metric in metrics.values():
        assert metric["formula"]
        assert metric["reason"] is None
        assert metric["inputs"]

    gross_margin = metrics["gross_margin"]
    assert gross_margin["formula"] == "gross_profit / revenue"
    assert gross_margin["inputs"]["gross_profit"] == {
        "value": 350.0,
        "source": "financial_report.gross_profit",
        "period": "2025-12-31",
    }
    assert gross_margin["inputs"]["revenue"]["value"] == 1000.0

    revenue_yoy = metrics["revenue_yoy"]
    assert revenue_yoy["inputs"]["revenue_current"]["period"] == "2025-12-31"
    assert revenue_yoy["inputs"]["revenue_prior"] == {
        "value": 800.0,
        "source": "financial_report.revenue",
        "period": "2024-12-31",
    }

    pe = metrics["pe"]
    assert pe["formula"] == "price * total_shares / net_profit_ttm"
    # 报告期末有行情时使用当天收盘价，不取之后的 20.0。
    assert pe["inputs"]["price"] == {
        "value": 12.0,
        "source": "price_daily.close",
        "trade_date": "2025-12-31",
    }
    assert pe["inputs"]["total_shares"]["value"] == 100
    ttm_input = pe["inputs"]["net_profit_ttm"]
    assert ttm_input["value"] == pytest.approx(200.0)
    assert ttm_input["formula"] == "net_profit（年报期间直接使用当年净利润）"
    assert ttm_input["components"]["current_annual"] == {
        "value": 200.0,
        "source": "financial_report.net_profit",
        "period": "2025-12-31",
    }

    # 工具返回值必须能直接交给 LLM/JSON 序列化层。
    encoded = json.dumps(result, ensure_ascii=False)
    assert "中国神华" in encoded
    assert "gross_profit / revenue" in encoded


def test_calc_metrics_quarterly_pe_uses_ttm_net_profit(tmp_path):
    """季度 PE：TTM = 本期累计 + 上年年报 - 上年同期累计，不是直接用 YTD。"""
    db_path = tmp_path / "metrics.duckdb"
    _create_database(
        db_path,
        stock_rows=[_stock_row()],
        financial_rows=[
            _financial_row(
                period=date(2024, 3, 31),
                revenue=400.0,
                net_profit=80.0,
            ),
            _financial_row(
                period=date(2024, 12, 31),
                revenue=800.0,
                net_profit=160.0,
            ),
            _financial_row(
                period=date(2025, 3, 31),
                revenue=500.0,
                net_profit=100.0,
            ),
        ],
        price_rows=[("601088", date(2025, 3, 31), 18.0)],
    )

    result = calc_metrics("601088", ["pe"], "2025-03-31", db_path=db_path)

    pe = result["metrics"]["pe"]
    # TTM = 100 + 160 - 80 = 180；PE = 18 * 100 / 180 = 10。
    assert pe["value"] == pytest.approx(10.0)
    assert pe["reason"] is None

    ttm = pe["inputs"]["net_profit_ttm"]
    assert ttm["value"] == pytest.approx(180.0)
    assert ttm["formula"] == "current_ytd + prior_annual - prior_ytd"
    assert ttm["components"] == {
        "current_ytd": {
            "value": 100.0,
            "source": "financial_report.net_profit",
            "period": "2025-03-31",
        },
        "prior_annual": {
            "value": 160.0,
            "source": "financial_report.net_profit",
            "period": "2024-12-31",
        },
        "prior_ytd": {
            "value": 80.0,
            "source": "financial_report.net_profit",
            "period": "2024-03-31",
        },
    }


def test_calc_metrics_price_falls_back_to_latest_trade_date(tmp_path):
    """报告期末无行情：取报告期末之前最近交易日收盘价，不使用之后的价格。"""
    db_path = tmp_path / "metrics.duckdb"
    _create_database(
        db_path,
        stock_rows=[_stock_row()],
        financial_rows=[
            _financial_row(
                period=date(2025, 6, 30),
                revenue=500.0,
                net_profit=100.0,
                equity=2500.0,
                gross_profit=175.0,
            ),
        ],
        price_rows=[
            ("601088", date(2025, 6, 27), 9.0),
            ("601088", date(2025, 7, 1), 99.0),
        ],
    )

    result = calc_metrics("601088", ["pb"], "2025-06-30", db_path=db_path)

    pb = result["metrics"]["pb"]
    # 市值 = 9 * 100 = 900；PB = 900 / 2500 = 0.36。
    assert pb["value"] == pytest.approx(0.36)
    assert pb["inputs"]["price"] == {
        "value": 9.0,
        "source": "price_daily.close",
        "trade_date": "2025-06-27",
    }


def test_calc_metrics_accepts_compact_period_and_whitespace_code(tmp_path):
    """period 支持 YYYYMMDD，code 首尾空白会被规范化。"""
    db_path = tmp_path / "metrics.duckdb"
    _create_database(
        db_path,
        stock_rows=[_stock_row()],
        financial_rows=[_financial_row()],
    )

    result = calc_metrics("  601088  ", ["gross_margin"], "20251231", db_path=db_path)

    assert result["code"] == "601088"
    assert result["period"] == "2025-12-31"
    assert result["metrics"]["gross_margin"]["value"] == pytest.approx(0.35)


# ---------------------------------------------------------------------------
# 边界与 NULL 传播
# ---------------------------------------------------------------------------

def test_calc_metrics_invalid_denominators_and_loss_return_null(tmp_path):
    """分母为 0/负数、亏损公司：指标返回 None，并保留原始输入与原因。"""
    db_path = tmp_path / "metrics.duckdb"
    _create_database(
        db_path,
        stock_rows=[_stock_row()],
        financial_rows=[
            _financial_row(
                period=date(2024, 12, 31),
                revenue=0.0,
                net_profit=0.0,
            ),
            _financial_row(
                period=date(2025, 12, 31),
                revenue=0.0,
                net_profit=-50.0,
                equity=0.0,
                gross_profit=100.0,
            ),
        ],
        price_rows=[("601088", date(2025, 12, 31), 10.0)],
    )

    result = calc_metrics(
        "601088",
        list(SUPPORTED_METRICS),
        "2025-12-31",
        db_path=db_path,
    )
    metrics = result["metrics"]

    assert metrics["gross_margin"]["value"] is None
    assert "revenue 为 0" in metrics["gross_margin"]["reason"]
    # 即使结果为 None，原始输入仍保留，便于核对为什么算不出来。
    assert metrics["gross_margin"]["inputs"]["gross_profit"]["value"] == 100.0
    assert metrics["gross_margin"]["inputs"]["revenue"]["value"] == 0.0

    assert metrics["roe"]["value"] is None
    assert "equity <= 0" in metrics["roe"]["reason"]

    assert metrics["revenue_yoy"]["value"] is None
    assert "revenue_prior 为 0" in metrics["revenue_yoy"]["reason"]

    assert metrics["profit_yoy"]["value"] is None
    assert "net_profit_prior 为 0" in metrics["profit_yoy"]["reason"]

    assert metrics["pe"]["value"] is None
    assert "TTM 净利润 <= 0" in metrics["pe"]["reason"]

    assert metrics["pb"]["value"] is None
    assert "equity <= 0" in metrics["pb"]["reason"]


def test_calc_metrics_missing_flags_block_related_metrics(tmp_path):
    """income_missing/balance_missing 为 True 时，即使字段非空也返回 None。"""
    db_path = tmp_path / "metrics.duckdb"
    _create_database(
        db_path,
        stock_rows=[_stock_row()],
        financial_rows=[
            _financial_row(
                income_missing=True,
                balance_missing=True,
            ),
        ],
        price_rows=[("601088", date(2025, 12, 31), 10.0)],
    )

    result = calc_metrics(
        "601088",
        ["gross_margin", "roe", "pb"],
        "2025-12-31",
        db_path=db_path,
    )
    metrics = result["metrics"]

    assert metrics["gross_margin"]["value"] is None
    assert "income_missing=True" in metrics["gross_margin"]["reason"]
    assert metrics["roe"]["value"] is None
    assert "balance_missing=True" in metrics["roe"]["reason"]
    assert metrics["pb"]["value"] is None
    assert "balance_missing=True" in metrics["pb"]["reason"]


def test_calc_metrics_missing_prior_period_and_price_returns_null(tmp_path):
    """上年同期缺失、行情缺失：相关指标为 None，其他可算指标不受影响。"""
    db_path = tmp_path / "metrics.duckdb"
    _create_database(
        db_path,
        stock_rows=[_stock_row()],
        financial_rows=[
            _financial_row(
                period=date(2025, 3, 31),
                revenue=500.0,
                net_profit=100.0,
                equity=2500.0,
                gross_profit=175.0,
            ),
        ],
        price_rows=[],
    )

    result = calc_metrics(
        "601088",
        ["gross_margin", "roe", "revenue_yoy", "profit_yoy", "pe", "pb"],
        "2025-03-31",
        db_path=db_path,
    )
    metrics = result["metrics"]

    assert metrics["gross_margin"]["value"] == pytest.approx(0.35)
    assert metrics["roe"]["value"] == pytest.approx(0.04)

    assert metrics["revenue_yoy"]["value"] is None
    assert "上年同期（2024-03-31）财务数据缺失" in metrics["revenue_yoy"]["reason"]
    assert metrics["revenue_yoy"]["inputs"]["revenue_prior"]["value"] is None

    assert metrics["profit_yoy"]["value"] is None
    assert "上年同期（2024-03-31）财务数据缺失" in metrics["profit_yoy"]["reason"]

    assert metrics["pe"]["value"] is None
    pe_reason = metrics["pe"]["reason"]
    assert "上年年报（2024-12-31）" in pe_reason
    assert "上年同期（2024-03-31）" in pe_reason
    assert "price_daily" in pe_reason
    assert metrics["pe"]["inputs"]["price"]["value"] is None
    assert metrics["pe"]["inputs"]["net_profit_ttm"]["value"] is None

    assert metrics["pb"]["value"] is None
    assert "price_daily" in metrics["pb"]["reason"]


def test_calc_metrics_missing_total_shares_returns_null(tmp_path):
    """当期期末股本缺失：PE/PB 返回 None 并说明原因。"""
    db_path = tmp_path / "metrics.duckdb"
    _create_database(
        db_path,
        stock_rows=[_stock_row()],
        financial_rows=[_financial_row(total_shares=None)],
        price_rows=[("601088", date(2025, 12, 31), 10.0)],
    )

    result = calc_metrics("601088", ["pe", "pb"], "2025-12-31", db_path=db_path)
    metrics = result["metrics"]

    assert metrics["pe"]["value"] is None
    assert "total_shares 缺失" in metrics["pe"]["reason"]
    assert metrics["pb"]["value"] is None
    assert "total_shares 缺失" in metrics["pb"]["reason"]


def test_calc_metrics_missing_report_period_returns_structured_nulls(tmp_path):
    """股票存在但报告期无数据：不抛异常，返回公司名和带原因的 NULL 指标。"""
    db_path = tmp_path / "metrics.duckdb"
    _create_database(
        db_path,
        stock_rows=[_stock_row()],
        financial_rows=[],
        price_rows=[],
    )

    result = calc_metrics(
        "601088",
        ["gross_margin", "pe"],
        "2025-12-31",
        db_path=db_path,
    )

    assert result["company_name"] == "中国神华"
    for name in ("gross_margin", "pe"):
        metric = result["metrics"][name]
        assert metric["value"] is None
        expected = "financial_report 中不存在 601088 在 2025-12-31 的报告期数据"
        assert expected in metric["reason"]
        assert metric["formula"]
        assert metric["inputs"]


def test_calc_metrics_deduplicates_requested_metrics(tmp_path):
    """重复请求同一指标时按首次出现顺序去重。"""
    db_path = tmp_path / "metrics.duckdb"
    _create_database(
        db_path,
        stock_rows=[_stock_row()],
        financial_rows=[_financial_row()],
    )

    result = calc_metrics(
        "601088",
        ["roe", "gross_margin", "roe"],
        "2025-12-31",
        db_path=db_path,
    )

    assert list(result["metrics"].keys()) == ["roe", "gross_margin"]


# ---------------------------------------------------------------------------
# 参数校验与数据库异常
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "code",
    [None, 601088, "", "   ", "60108", "6010880", "601088.SH", "abcdef", "６０１０８８"],
)
def test_calc_metrics_rejects_invalid_code(tmp_path, code):
    """非法 code 统一抛 ValueError，且不检查或创建数据库文件。"""
    db_path = tmp_path / "metrics.duckdb"

    with pytest.raises(ValueError, match="code 必须是 6 位数字字符串"):
        calc_metrics(code, ["roe"], "2025-12-31", db_path=db_path)

    assert not db_path.exists()


@pytest.mark.parametrize(
    "period",
    [
        None,
        20251231,
        "",
        "2025/12/31",
        "2025-1-1",
        "2025-12-31 00:00:00",
        "2025-02-30",
        "20250230",
        "abcdefgh",
    ],
)
def test_calc_metrics_rejects_invalid_period(tmp_path, period):
    """非法 period 统一抛 ValueError。"""
    db_path = tmp_path / "metrics.duckdb"

    with pytest.raises(ValueError, match="period"):
        calc_metrics("601088", ["roe"], period, db_path=db_path)

    assert not db_path.exists()


@pytest.mark.parametrize(
    "metrics",
    [
        None,
        [],
        "roe",
        {"roe": True},
        ["unknown"],
        [123],
        ["roe", None],
    ],
)
def test_calc_metrics_rejects_invalid_metrics(tmp_path, metrics):
    """metrics 必须是含合法指标名的非空列表/元组。"""
    db_path = tmp_path / "metrics.duckdb"

    with pytest.raises(ValueError, match="metrics|指标"):
        calc_metrics("601088", metrics, "2025-12-31", db_path=db_path)

    assert not db_path.exists()


def test_calc_metrics_missing_database_raises_runtime_error(tmp_path):
    """数据库文件不存在：抛 RuntimeError，且不创建空数据库文件。"""
    db_path = tmp_path / "missing.duckdb"

    with pytest.raises(RuntimeError, match="财务数据库不存在"):
        calc_metrics("601088", ["roe"], "2025-12-31", db_path=db_path)

    assert not db_path.exists()


def test_calc_metrics_missing_tables_raises_runtime_error(tmp_path):
    """数据库存在但缺业务表：包装为 RuntimeError。"""
    db_path = tmp_path / "empty.duckdb"
    conn = connect(db_path)
    conn.close()

    with pytest.raises(RuntimeError, match="查询财务数据失败"):
        calc_metrics("601088", ["roe"], "2025-12-31", db_path=db_path)


# ---------------------------------------------------------------------------
# 多年度趋势：calc_metrics_series
# ---------------------------------------------------------------------------

def _create_series_database(db_path, rows, price_rows=None):
    """创建带连续年度数据的临时数据库，供趋势工具测试使用。

    rows 中每项是 (period, revenue, net_profit, equity, gross_profit)，
    统一使用默认股本 100、无缺失标记，减少测试数据重复。
    """
    financial_rows = [
        _financial_row(
            period=period,
            revenue=revenue,
            net_profit=net_profit,
            equity=equity,
            gross_profit=gross_profit,
            total_shares=100,
        )
        for period, revenue, net_profit, equity, gross_profit in rows
    ]
    _create_database(
        db_path,
        stock_rows=[_stock_row()],
        financial_rows=financial_rows,
        price_rows=price_rows,
    )


def test_calc_metrics_series_returns_points_and_summary(tmp_path):
    """多期序列按报告期升序输出，包含首尾/变化/方向/均值/高低点/CAGR。"""
    db_path = tmp_path / "series.duckdb"
    _create_series_database(
        db_path,
        rows=[
            (date(2020, 12, 31), 1000.0, 100.0, 1000.0, 400.0),
            (date(2021, 12, 31), 1200.0, 120.0, 1200.0, 480.0),
            (date(2022, 12, 31), 1500.0, 180.0, 1500.0, 600.0),
        ],
        price_rows=[
            ("601088", date(2020, 12, 31), 10.0),
            ("601088", date(2021, 12, 31), 12.0),
            ("601088", date(2022, 12, 31), 15.0),
        ],
    )

    result = calc_metrics_series(
        "601088",
        ["roe", "revenue_yoy", "pb"],
        ["2022-12-31", "2020-12-31", "2021-12-31"],
        db_path=db_path,
    )

    assert result["code"] == "601088"
    assert result["company_name"] == "中国神华"
    assert result["periods"] == ["2020-12-31", "2021-12-31", "2022-12-31"]
    assert result["status"] == "partial"

    roe = result["metrics"]["roe"]
    assert roe["unit"] == "ratio"
    assert roe["formula"] == "net_profit / equity"
    assert [point["value"] for point in roe["points"]] == pytest.approx(
        [0.1, 0.1, 0.12]
    )
    assert all(point["status"] == "ok" for point in roe["points"])
    assert all("inputs" not in point for point in roe["points"])
    assert roe["start"] == {"period": "2020-12-31", "value": pytest.approx(0.1)}
    assert roe["end"] == {"period": "2022-12-31", "value": pytest.approx(0.12)}
    assert roe["change"] == pytest.approx(0.02)
    assert roe["direction"] == "up"
    assert roe["avg"] == pytest.approx((0.1 + 0.1 + 0.12) / 3)
    assert roe["high"]["period"] == "2022-12-31"
    assert roe["low"]["period"] == "2020-12-31"
    assert roe["CAGR"] == pytest.approx((0.12 / 0.1) ** (1 / 2) - 1)
    assert roe["CAGR_reason"] is None
    assert roe["missing_periods"] == []
    assert roe["status"] == "ok"

    revenue_yoy = result["metrics"]["revenue_yoy"]
    assert revenue_yoy["status"] == "partial"
    assert revenue_yoy["missing_periods"] == ["2020-12-31"]
    assert revenue_yoy["points"][0]["value"] is None
    assert revenue_yoy["points"][0]["status"] == "missing"
    assert revenue_yoy["points"][1]["value"] == pytest.approx(0.2)
    assert revenue_yoy["points"][2]["value"] == pytest.approx(0.25)
    assert revenue_yoy["start"]["period"] == "2021-12-31"
    assert revenue_yoy["end"]["period"] == "2022-12-31"
    assert revenue_yoy["change"] == pytest.approx(0.05)
    assert revenue_yoy["CAGR"] is None
    assert "CAGR 仅适用于水平类指标" in revenue_yoy["CAGR_reason"]
    assert revenue_yoy["issues"]

    pb = result["metrics"]["pb"]
    assert [point["value"] for point in pb["points"]] == pytest.approx([1, 1, 1])
    assert pb["direction"] == "flat"
    assert pb["change"] == pytest.approx(0.0)
    assert pb["CAGR"] == pytest.approx(0.0)

    json.dumps(result, ensure_ascii=False)


def test_calc_metrics_series_defaults_to_available_annual_periods(tmp_path):
    """periods=None 时自动选择财务表已有年报期，忽略季度期并升序排列。"""
    db_path = tmp_path / "series-default.duckdb"
    _create_database(
        db_path,
        stock_rows=[_stock_row()],
        financial_rows=[
            _financial_row(period=date(2020, 12, 31), net_profit=100.0, equity=1000.0),
            _financial_row(period=date(2021, 6, 30), net_profit=60.0, equity=1000.0),
            _financial_row(period=date(2021, 12, 31), net_profit=120.0, equity=1000.0),
        ],
    )

    result = calc_metrics_series("601088", ["roe"], db_path=db_path)

    assert result["periods"] == ["2020-12-31", "2021-12-31"]
    assert [point["value"] for point in result["metrics"]["roe"]["points"]] == pytest.approx(
        [0.1, 0.12]
    )


def test_calc_metrics_series_missing_and_invalid_points_are_not_zero(tmp_path):
    """缺失报告期和分母非法都返回 missing，不补 0，也不计算趋势。"""
    db_path = tmp_path / "series-missing.duckdb"
    _create_series_database(
        db_path,
        rows=[
            (date(2020, 12, 31), 1000.0, 100.0, 1000.0, 400.0),
            (date(2022, 12, 31), 1500.0, 180.0, 0.0, 600.0),
        ],
    )

    result = calc_metrics_series(
        "601088",
        ["roe"],
        ["2020-12-31", "2021-12-31", "2022-12-31"],
        db_path=db_path,
    )

    roe = result["metrics"]["roe"]
    assert result["status"] == "partial"
    assert roe["status"] == "partial"
    assert roe["missing_periods"] == ["2021-12-31", "2022-12-31"]
    assert [point["status"] for point in roe["points"]] == [
        "ok",
        "missing",
        "missing",
    ]
    assert roe["points"][1]["value"] is None
    assert "不存在" in roe["points"][1]["reason"]
    assert roe["points"][2]["value"] is None
    assert "equity <= 0" in roe["points"][2]["reason"]
    assert roe["start"]["period"] == "2020-12-31"
    assert roe["end"]["period"] == "2020-12-31"
    assert roe["change"] is None
    assert roe["direction"] is None
    assert roe["CAGR"] is None
    assert any("不足 2 个" in issue for issue in roe["issues"])


def test_calc_metrics_series_cagr_requires_positive_endpoints(tmp_path):
    """首尾值存在 0/负数时 CAGR 返回 None 并说明原因。"""
    db_path = tmp_path / "series-cagr.duckdb"
    _create_series_database(
        db_path,
        rows=[
            (date(2020, 12, 31), 1000.0, -100.0, 1000.0, 400.0),
            (date(2021, 12, 31), 1200.0, 200.0, 1000.0, 480.0),
        ],
    )

    result = calc_metrics_series("601088", ["roe"], db_path=db_path)

    roe = result["metrics"]["roe"]
    assert roe["start"]["value"] == pytest.approx(-0.1)
    assert roe["end"]["value"] == pytest.approx(0.2)
    assert roe["change"] == pytest.approx(0.3)
    assert roe["direction"] == "up"
    assert roe["CAGR"] is None
    assert "大于 0" in roe["CAGR_reason"]


def test_calc_metrics_series_all_missing_returns_structured_missing(tmp_path):
    """所有报告期都缺失时返回结构化 missing，而不是抛异常或补 0。"""
    db_path = tmp_path / "series-empty.duckdb"
    _create_database(db_path, stock_rows=[_stock_row()])

    result = calc_metrics_series(
        "601088",
        ["roe"],
        ["2020-12-31"],
        db_path=db_path,
    )

    assert result["periods"] == ["2020-12-31"]
    assert result["status"] == "missing"
    roe = result["metrics"]["roe"]
    assert roe["status"] == "missing"
    assert roe["points"][0]["value"] is None
    assert roe["start"] is None
    assert roe["end"] is None
    assert roe["avg"] is None
    assert roe["high"] is None
    assert roe["low"] is None
    assert roe["CAGR"] is None


def test_calc_metrics_series_deduplicates_periods_and_validates_limits(tmp_path):
    """重复报告期去重后计算；空列表、非法日期和超过 12 期均抛 ValueError。"""
    db_path = tmp_path / "series-validation.duckdb"
    _create_series_database(
        db_path,
        rows=[(date(2020, 12, 31), 1000.0, 100.0, 1000.0, 400.0)],
    )

    result = calc_metrics_series(
        "601088",
        ["roe"],
        ["20201231", "2020-12-31"],
        db_path=db_path,
    )
    assert result["periods"] == ["2020-12-31"]

    for bad_periods in (
        [],
        "2020-12-31",
        [123],
        ["2020-02-30"],
        [f"{year}-12-31" for year in range(2010, 2010 + MAX_SERIES_PERIODS + 1)],
    ):
        with pytest.raises(ValueError, match="periods"):
            calc_metrics_series("601088", ["roe"], bad_periods, db_path=db_path)

    with pytest.raises(ValueError, match="code"):
        calc_metrics_series("bad", ["roe"], ["2020-12-31"], db_path=db_path)
    with pytest.raises(ValueError, match="指标"):
        calc_metrics_series("601088", ["unknown"], ["2020-12-31"], db_path=db_path)


def test_calc_metrics_series_database_errors(tmp_path):
    """缺数据库或缺少业务表时包装为 RuntimeError。"""
    missing = tmp_path / "missing.duckdb"
    with pytest.raises(RuntimeError, match="财务数据库不存在"):
        calc_metrics_series("601088", ["roe"], ["2020-12-31"], db_path=missing)
    assert not missing.exists()

    empty = tmp_path / "empty.duckdb"
    conn = connect(empty)
    conn.close()
    with pytest.raises(RuntimeError, match="查询财务数据失败"):
        calc_metrics_series("601088", ["roe"], ["2020-12-31"], db_path=empty)
