"""简单因子回测工具测试（月度调仓、选股、交易成本与净值曲线）。

所有数据库测试都使用 tmp_path 下的临时 DuckDB，不读取真实
``data/research_lens.duckdb``，也不访问网络。测试通过构造每天的
价格/财报数据，直接验证回测口径与数值结果。

覆盖点：
1. 月度调仓日、选股排序、并列按代码升序与候选不足等权；
2. 动量/价值/质量因子回测，以及 report_lag_days 对财报可用时点的控制；
3. 买入持有期间的权重漂移（非每日等权再平衡）；
4. 停牌/缺失收盘价前向填充、无效候选跳过与空仓处理；
5. 初始建仓换手率 1.0、全部换仓 2.0、成本扣减与零成本对照；
6. 日期范围、默认起止、非交易日回退与区间边界；
7. 参数校验、数据库异常、只读性与输出 JSON 可序列化。
"""

from __future__ import annotations

import json
import math
import statistics
from datetime import date, timedelta

import pytest

from app.data.db import connect, init_schema
from app.tools.backtest import run_factor_backtest


# ---------------------------------------------------------------------------
# 测试数据构造
# ---------------------------------------------------------------------------


def _date_range(start: date, end: date) -> list[date]:
    """生成 [start, end] 内逐日连续的日期列表（测试中当作交易日）。"""
    days: list[date] = []
    current = start
    while current <= end:
        days.append(current)
        current += timedelta(days=1)
    return days


def _create_database(
    db_path,
    stock_rows=None,
    price_rows=None,
    financial_rows=None,
    index_rows=None,
    seed_benchmark=True,
):
    """创建临时 DuckDB 并写入行情、财务与基准指数测试数据。

    默认按 price_rows 中出现的全部交易日自动补一份恒定 100.0 的
    沪深300（000300）指数行情，使默认开启基准对比的回测用例可以
    独立运行；需要自定义或缺失基准场景时可通过 index_rows 覆盖，
    或传 seed_benchmark=False 不写指数数据。
    """
    if index_rows is None and seed_benchmark:
        trade_dates = sorted({row[1] for row in price_rows or []})
        index_rows = [("000300", trade_date, 100.0) for trade_date in trade_dates]

    conn = connect(db_path)
    try:
        init_schema(conn)
        for row in stock_rows or []:
            conn.execute(
                "INSERT INTO stock (code, name, industry, list_date, total_shares) "
                "VALUES (?, ?, ?, ?, ?)",
                list(row),
            )
        for row in price_rows or []:
            conn.execute(
                "INSERT INTO price_daily (code, trade_date, close) VALUES (?, ?, ?)",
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
        for row in index_rows or []:
            conn.execute(
                "INSERT INTO index_daily (index_code, trade_date, close) "
                "VALUES (?, ?, ?)",
                list(row),
            )
    finally:
        conn.close()


def _stock_row(code: str, name: str, industry: str = "测试行业"):
    """构造一行 stock 测试数据。"""
    return (code, name, industry, None, None)


def _financial_row(
    code: str,
    *,
    period: date = date(2024, 12, 31),
    net_profit: float = 200.0,
    equity: float = 1000.0,
    total_shares: int = 100,
    income_missing: bool = False,
    balance_missing: bool = False,
):
    """构造一行年度财务报告，满足 quality/value 因子所需字段。"""
    return (
        code,
        period,
        1000.0,
        net_profit,
        5000.0,
        2000.0,
        equity,
        500.0,
        300.0,
        350.0,
        total_shares,
        income_missing,
        balance_missing,
    )


def _constant_prices(codes, dates, price: float = 100.0):
    """构造所有股票在全部日期上恒定价格的行列表。"""
    return [
        (code, trade_date, price)
        for code in codes
        for trade_date in dates
    ]


def _monthly_rebalance_codes(result: dict) -> list[list[str]]:
    """提取每次调仓选中的股票代码列表，便于断言。"""
    return [
        [item["code"] for item in record["selected"]]
        for record in result["rebalances"]
    ]


# ---------------------------------------------------------------------------
# 基础回测：选股、调仓日与净值曲线
# ---------------------------------------------------------------------------


def test_momentum_backtest_selects_top_stock_and_outputs_nav_curve(tmp_path):
    """动量回测选中最强股票，输出完整净值曲线与可 JSON 序列化结果。"""
    db_path = tmp_path / "backtest.duckdb"
    base = date(2025, 1, 1)
    end = date(2025, 6, 30)
    dates = _date_range(base, end)

    price_rows = []
    for index, trade_date in enumerate(dates):
        # A 每日上涨 0.1%，B 持平，C 每日下跌 0.1%，动量排序稳定为 A > B > C。
        price_rows.append(("600001", trade_date, 100.0 * (1.001 ** index)))
        price_rows.append(("600002", trade_date, 100.0))
        price_rows.append(("600003", trade_date, 100.0 * (0.999 ** index)))

    _create_database(
        db_path,
        stock_rows=[
            _stock_row("600001", "甲公司"),
            _stock_row("600002", "乙公司"),
            _stock_row("600003", "丙公司"),
        ],
        price_rows=price_rows,
    )

    result = run_factor_backtest(
        factor="momentum",
        top_n=1,
        start_date="2025-04-01",
        end_date="2025-06-30",
        transaction_cost=0.0,
        db_path=db_path,
    )

    assert result["factor"] == "momentum"
    assert result["top_n"] == 1
    assert result["rebalance_frequency"] == "monthly"
    assert result["transaction_cost"] == 0.0
    assert result["report_lag_days"] == 90
    assert result["start_date"] == "2025-04-01"
    assert result["end_date"] == "2025-06-30"
    assert result["initial_nav"] == 1.0
    assert result["codes"] == ["600001", "600002", "600003"]
    assert result["warnings"] == []

    # 4 月 1 日到 6 月 30 日逐日连续交易日共 91 天。
    nav_curve = result["nav_curve"]
    assert len(nav_curve) == 91
    assert nav_curve[0]["date"] == "2025-04-01"
    assert nav_curve[-1]["date"] == "2025-06-30"
    assert nav_curve[0]["nav"] == pytest.approx(1.0)
    assert nav_curve[0]["daily_return"] == pytest.approx(0.0)

    # 全程满仓持有 A：最终净值 = 1.001 ** 90（4 月 2 日到 6 月 30 日共 90 天）。
    assert result["final_nav"] == pytest.approx(1.001 ** 90)
    assert result["final_nav"] == pytest.approx(nav_curve[-1]["nav"])
    assert nav_curve[-1]["daily_return"] == pytest.approx(0.001)
    assert all(
        math.isfinite(point["nav"]) for point in nav_curve
    )

    # 调仓日为每月首个交易日；首次建仓换手 1.0，之后持有同一只股票不换手。
    assert [record["date"] for record in result["rebalances"]] == [
        "2025-04-01",
        "2025-05-01",
        "2025-06-01",
    ]
    assert _monthly_rebalance_codes(result) == [
        ["600001"],
        ["600001"],
        ["600001"],
    ]
    first_rebalance = result["rebalances"][0]
    assert first_rebalance["selected"][0]["company_name"] == "甲公司"
    assert first_rebalance["selected"][0]["weight"] == 1.0
    assert first_rebalance["selected"][0]["factor_value"] > 0
    assert first_rebalance["turnover"] == pytest.approx(1.0)
    assert first_rebalance["cost"] == pytest.approx(0.0)
    assert first_rebalance["nav"] == pytest.approx(1.0)
    assert result["rebalances"][1]["turnover"] == pytest.approx(0.0)
    assert result["rebalances"][1]["nav"] == pytest.approx(1.001 ** 30)
    assert result["rebalances"][2]["nav"] == pytest.approx(1.001 ** 61)

    # 输出必须可以直接 JSON 序列化，不能包含 NaN / Inf。
    encoded = json.dumps(result, ensure_ascii=False, allow_nan=False)
    assert "600001" in encoded


def test_selection_tie_break_and_fewer_candidates_use_equal_weight(tmp_path):
    """因子值并列按代码升序；有效候选不足 top_n 时按实际数量等权。"""
    db_path = tmp_path / "tie.duckdb"
    dates = _date_range(date(2025, 1, 1), date(2025, 6, 30))
    codes = ["600001", "600002", "600003"]
    _create_database(
        db_path,
        stock_rows=[
            _stock_row("600001", "甲公司"),
            _stock_row("600002", "乙公司"),
            _stock_row("600003", "丙公司"),
        ],
        price_rows=_constant_prices(codes, dates),
    )

    # 三只股票价格恒定，动量因子值都为 0：取 top_n=2 时按代码升序取前两只。
    top_two = run_factor_backtest(
        factor="momentum",
        top_n=2,
        start_date="2025-04-01",
        end_date="2025-04-30",
        transaction_cost=0.0,
        db_path=db_path,
    )
    selected_two = top_two["rebalances"][0]["selected"]
    assert [item["code"] for item in selected_two] == ["600001", "600002"]
    assert [item["weight"] for item in selected_two] == pytest.approx(
        [0.5, 0.5]
    )
    assert all(
        item["factor_value"] == pytest.approx(0.0) for item in selected_two
    )
    assert top_two["final_nav"] == pytest.approx(1.0)

    # top_n 大于有效候选数量时，只持有 3 只并按 1/3 等权，而不是留现金。
    top_five = run_factor_backtest(
        factor="momentum",
        top_n=5,
        start_date="2025-04-01",
        end_date="2025-04-30",
        transaction_cost=0.0,
        db_path=db_path,
    )
    selected_three = top_five["rebalances"][0]["selected"]
    assert [item["code"] for item in selected_three] == codes
    assert [item["weight"] for item in selected_three] == pytest.approx(
        [1 / 3, 1 / 3, 1 / 3]
    )


def test_no_valid_candidates_stays_in_cash_and_records_warnings(tmp_path):
    """动量历史不足的月份空仓、净值保持 1.0，并记录告警。"""
    db_path = tmp_path / "cash.duckdb"
    dates = _date_range(date(2025, 1, 1), date(2025, 6, 30))
    price_rows = [
        ("600001", trade_date, 100.0 * (1.001 ** index))
        for index, trade_date in enumerate(dates)
    ]
    _create_database(
        db_path,
        stock_rows=[_stock_row("600001", "甲公司")],
        price_rows=price_rows,
    )

    result = run_factor_backtest(
        factor="momentum",
        top_n=1,
        start_date="2025-01-01",
        end_date="2025-06-30",
        transaction_cost=0.001,
        db_path=db_path,
    )

    assert [record["date"] for record in result["rebalances"]] == [
        "2025-01-01",
        "2025-02-01",
        "2025-03-01",
        "2025-04-01",
        "2025-05-01",
        "2025-06-01",
    ]
    assert _monthly_rebalance_codes(result) == [
        [],
        [],
        [],
        ["600001"],
        ["600001"],
        ["600001"],
    ]

    # 1~3 月只有 1/32/60 条有效收盘价，不足 61 条，动量无法计算，空仓。
    for record in result["rebalances"][:3]:
        assert record["turnover"] == pytest.approx(0.0)
        assert record["cost"] == pytest.approx(0.0)
        assert record["nav"] == pytest.approx(1.0)
    assert len(result["warnings"]) == 3
    for expected_date in ("2025-01-01", "2025-02-01", "2025-03-01"):
        assert any(
            warning.startswith(expected_date) and "空仓" in warning
            for warning in result["warnings"]
        )

    # 3 月 31 日之前净值一直为 1.0。
    for point in result["nav_curve"]:
        if point["date"] <= "2025-03-31":
            assert point["nav"] == pytest.approx(1.0)

    # 4 月 1 日起有 61 条以上行情，建仓买入 A 并扣除 0.1% 初始成本。
    april_rebalance = result["rebalances"][3]
    assert april_rebalance["turnover"] == pytest.approx(1.0)
    assert april_rebalance["cost"] == pytest.approx(0.001)
    assert april_rebalance["nav"] == pytest.approx(0.999)
    assert result["final_nav"] > 0.999


# ---------------------------------------------------------------------------
# 买入持有与停牌处理
# ---------------------------------------------------------------------------


def test_buy_and_hold_weight_drift_within_month(tmp_path):
    """月度调仓之间权重随涨跌漂移，而不是每日免费再平衡回等权。"""
    db_path = tmp_path / "drift.duckdb"
    dates = _date_range(date(2025, 1, 1), date(2025, 4, 30))
    price_rows = []
    for trade_date in dates:
        price_a = 110.0 if trade_date == date(2025, 4, 2) else 100.0
        price_rows.append(("600001", trade_date, price_a))
        price_rows.append(("600002", trade_date, 100.0))

    _create_database(
        db_path,
        stock_rows=[
            _stock_row("600001", "甲公司"),
            _stock_row("600002", "乙公司"),
        ],
        price_rows=price_rows,
    )

    result = run_factor_backtest(
        factor="momentum",
        top_n=2,
        start_date="2025-04-01",
        end_date="2025-04-30",
        transaction_cost=0.0,
        db_path=db_path,
    )

    selected = result["rebalances"][0]["selected"]
    assert [item["code"] for item in selected] == ["600001", "600002"]
    assert [item["weight"] for item in selected] == pytest.approx([0.5, 0.5])

    nav_by_date = {
        point["date"]: point for point in result["nav_curve"]
    }
    # 4 月 1 日收盘建仓，净值 1.0。
    assert nav_by_date["2025-04-01"]["nav"] == pytest.approx(1.0)
    # 4 月 2 日 A 涨 10%、B 持平：组合涨 5%，A 权重漂移到 0.52381。
    assert nav_by_date["2025-04-02"]["nav"] == pytest.approx(1.05)
    assert nav_by_date["2025-04-02"]["daily_return"] == pytest.approx(0.05)
    # 4 月 3 日 A 跌回 100：买入持有一涨一跌回到 1.0；
    # 若每日等权再平衡，净值会是 1.05 * (1 - 0.5 / 11) ≈ 1.00227。
    assert nav_by_date["2025-04-03"]["nav"] == pytest.approx(1.0)
    assert nav_by_date["2025-04-03"]["daily_return"] == pytest.approx(
        1.0 / 1.05 - 1.0
    )
    assert result["final_nav"] == pytest.approx(1.0)


def test_suspension_forward_fill_and_missing_candidates_skipped(tmp_path):
    """停牌日沿用前值且收益为 0；无行情的股票被忽略，候选不足时等权。"""
    db_path = tmp_path / "suspend.duckdb"
    dates = _date_range(date(2025, 1, 1), date(2025, 4, 30))
    price_rows = []
    for trade_date in dates:
        # A 在 4 月 2 日缺行情（停牌），4 月 3 日复牌直接到 110。
        if trade_date != date(2025, 4, 2):
            price_a = 110.0 if trade_date >= date(2025, 4, 3) else 100.0
            price_rows.append(("600001", trade_date, price_a))
        price_rows.append(("600002", trade_date, 100.0))
        # C 直到 4 月 15 日才有行情，在 4 月 1 日调仓时没有动量数据。
        if trade_date >= date(2025, 4, 15):
            price_rows.append(("600003", trade_date, 100.0))

    _create_database(
        db_path,
        stock_rows=[
            _stock_row("600001", "甲公司"),
            _stock_row("600002", "乙公司"),
            _stock_row("600003", "丙公司"),
        ],
        price_rows=price_rows,
    )

    result = run_factor_backtest(
        factor="momentum",
        top_n=3,
        start_date="2025-04-01",
        end_date="2025-04-30",
        transaction_cost=0.0,
        db_path=db_path,
    )

    selected = result["rebalances"][0]["selected"]
    # 只有 A、B 两只有效候选，按 1/2 等权；C 没有行情不参与。
    assert [item["code"] for item in selected] == ["600001", "600002"]
    assert [item["weight"] for item in selected] == pytest.approx([0.5, 0.5])

    nav_by_date = {
        point["date"]: point for point in result["nav_curve"]
    }
    # 4 月 2 日 A 缺行情：前向填充为 100，当日收益 0，组合净值保持 1.0。
    assert nav_by_date["2025-04-02"]["nav"] == pytest.approx(1.0)
    assert nav_by_date["2025-04-02"]["daily_return"] == pytest.approx(0.0)
    # 4 月 3 日 A 从 100 涨到 110，组合涨 5%。
    assert nav_by_date["2025-04-03"]["nav"] == pytest.approx(1.05)
    assert result["final_nav"] == pytest.approx(1.05)
    # 4 月 2 日营业日仍然出现在净值曲线上（由 B 的行情提供交易日）。
    assert "2025-04-02" in nav_by_date


# ---------------------------------------------------------------------------
# 交易成本与换仓
# ---------------------------------------------------------------------------


def test_transaction_cost_and_switch_turnover(tmp_path):
    """初始建仓换手 1.0；全部换仓换手 2.0，成本按换手率扣除。"""
    db_path = tmp_path / "cost.duckdb"
    dates = _date_range(date(2025, 1, 1), date(2025, 5, 31))
    price_rows = []
    for index, trade_date in enumerate(dates):
        # A 在 4 月 1 日跳到 150，次日跌回 100，因此 4 月 1 日动量最高；
        # B 在 5 月 1 日跳到 150 并保持，因此 5 月 1 日动量反超 A。
        if index == 90:
            price_a = 150.0
        else:
            price_a = 100.0
        price_b = 150.0 if index >= 120 else 100.0
        price_rows.append(("600001", trade_date, price_a))
        price_rows.append(("600002", trade_date, price_b))

    _create_database(
        db_path,
        stock_rows=[
            _stock_row("600001", "甲公司"),
            _stock_row("600002", "乙公司"),
        ],
        price_rows=price_rows,
    )

    result = run_factor_backtest(
        factor="momentum",
        top_n=1,
        start_date="2025-04-01",
        end_date="2025-05-31",
        transaction_cost=0.01,
        db_path=db_path,
    )

    assert [record["date"] for record in result["rebalances"]] == [
        "2025-04-01",
        "2025-05-01",
    ]
    assert _monthly_rebalance_codes(result) == [["600001"], ["600002"]]

    april = result["rebalances"][0]
    assert april["turnover"] == pytest.approx(1.0)
    assert april["cost"] == pytest.approx(0.01)
    assert april["nav"] == pytest.approx(0.99)

    # 4 月 2 日 A 从 150 跌回 100，组合跌 1/3，净值 0.66；
    # 5 月 1 日从 A 全部换成 B：换手率 2.0，成本 0.02，净值 0.66 * 0.98。
    may = result["rebalances"][1]
    assert may["turnover"] == pytest.approx(2.0)
    assert may["cost"] == pytest.approx(0.02)
    assert may["nav"] == pytest.approx(0.6468)
    assert result["final_nav"] == pytest.approx(0.6468)

    nav_by_date = {
        point["date"]: point["nav"] for point in result["nav_curve"]
    }
    assert nav_by_date["2025-04-01"] == pytest.approx(0.99)
    assert nav_by_date["2025-04-02"] == pytest.approx(0.66)
    assert nav_by_date["2025-05-01"] == pytest.approx(0.6468)

    # 零成本对照：换手率仍然记录，但不扣净值。
    free_result = run_factor_backtest(
        factor="momentum",
        top_n=1,
        start_date="2025-04-01",
        end_date="2025-05-31",
        transaction_cost=0.0,
        db_path=db_path,
    )
    assert free_result["rebalances"][0]["turnover"] == pytest.approx(1.0)
    assert free_result["rebalances"][0]["cost"] == pytest.approx(0.0)
    assert free_result["rebalances"][1]["turnover"] == pytest.approx(2.0)
    assert free_result["rebalances"][1]["cost"] == pytest.approx(0.0)
    assert free_result["final_nav"] == pytest.approx(2 / 3)


# ---------------------------------------------------------------------------
# 价值/质量因子与财报滞后
# ---------------------------------------------------------------------------


def test_quality_factor_respects_report_lag_days(tmp_path):
    """quality 回测只在财报满足披露滞后窗口后出现候选并选中高 ROE 股票。"""
    db_path = tmp_path / "quality.duckdb"
    dates = _date_range(date(2025, 1, 1), date(2025, 6, 30))
    _create_database(
        db_path,
        stock_rows=[
            _stock_row("600001", "甲公司"),
            _stock_row("600002", "乙公司"),
        ],
        price_rows=_constant_prices(["600001", "600002"], dates),
        financial_rows=[
            _financial_row("600001", net_profit=200.0, equity=1000.0),
            _financial_row("600002", net_profit=100.0, equity=1000.0),
        ],
    )

    # 财报报告期 2024-12-31；滞后 90 天时，2025-04-01 才满足
    # period <= as_of - 90 天，因此 1~3 月空仓，4 月起选中 ROE 更高的 A。
    lagged = run_factor_backtest(
        factor="quality",
        top_n=1,
        start_date="2025-01-01",
        end_date="2025-06-30",
        report_lag_days=90,
        transaction_cost=0.0,
        db_path=db_path,
    )
    assert _monthly_rebalance_codes(lagged) == [
        [],
        [],
        [],
        ["600001"],
        ["600001"],
        ["600001"],
    ]
    assert len(lagged["warnings"]) == 3
    assert lagged["final_nav"] == pytest.approx(1.0)

    # 不设滞后时，2025-01-01 当天即可使用 2024-12-31 年报并选中 A。
    immediate = run_factor_backtest(
        factor="quality",
        top_n=1,
        start_date="2025-01-01",
        end_date="2025-01-31",
        report_lag_days=0,
        transaction_cost=0.0,
        db_path=db_path,
    )
    assert _monthly_rebalance_codes(immediate) == [["600001"]]
    assert immediate["warnings"] == []


def test_value_factor_selects_cheaper_stock(tmp_path):
    """value 回测按价值因子得分降序选中更便宜的股票。"""
    db_path = tmp_path / "value.duckdb"
    dates = _date_range(date(2025, 1, 1), date(2025, 4, 30))
    _create_database(
        db_path,
        stock_rows=[
            _stock_row("600001", "甲公司"),
            _stock_row("600002", "乙公司"),
        ],
        price_rows=_constant_prices(["600001", "600002"], dates),
        financial_rows=[
            _financial_row("600001", net_profit=200.0, equity=1000.0),
            _financial_row("600002", net_profit=100.0, equity=1000.0),
        ],
    )

    result = run_factor_backtest(
        factor="value",
        top_n=1,
        start_date="2025-04-01",
        end_date="2025-04-30",
        report_lag_days=0,
        transaction_cost=0.0,
        db_path=db_path,
    )

    assert _monthly_rebalance_codes(result) == [["600001"]]
    selected = result["rebalances"][0]["selected"][0]
    # A: (200/10000 + 1000/10000)/2 = 0.06；B = 0.055。
    assert selected["factor_value"] == pytest.approx(0.06)


# ---------------------------------------------------------------------------
# 日期范围与默认区间
# ---------------------------------------------------------------------------


def test_date_range_defaults_and_non_trading_day_fallback(tmp_path):
    """非交易日回退到区间内首尾交易日，默认起止覆盖全量数据。"""
    db_path = tmp_path / "dates.duckdb"
    dates = [
        date(2025, 1, 2),
        date(2025, 1, 3),
        date(2025, 2, 3),
        date(2025, 2, 4),
    ]
    _create_database(
        db_path,
        stock_rows=[_stock_row("600001", "甲公司")],
        price_rows=_constant_prices(["600001"], dates),
    )

    # 1 月 1 日与 2 月 2 日不是交易日：回退到 1 月 2 日和 1 月 3 日。
    first = run_factor_backtest(
        start_date="2025-01-01",
        end_date="2025-02-02",
        transaction_cost=0.0,
        db_path=db_path,
    )
    assert first["start_date"] == "2025-01-02"
    assert first["end_date"] == "2025-01-03"
    assert [point["date"] for point in first["nav_curve"]] == [
        "2025-01-02",
        "2025-01-03",
    ]
    assert [record["date"] for record in first["rebalances"]] == [
        "2025-01-02"
    ]

    # 起点落在月中：该月区间首日作为首次调仓日；下月首个交易日再调仓。
    mid_month = run_factor_backtest(
        start_date="20250103",
        end_date="2025-02-04",
        transaction_cost=0.0,
        db_path=db_path,
    )
    assert mid_month["start_date"] == "2025-01-03"
    assert mid_month["end_date"] == "2025-02-04"
    assert [point["date"] for point in mid_month["nav_curve"]] == [
        "2025-01-03",
        "2025-02-03",
        "2025-02-04",
    ]
    assert [record["date"] for record in mid_month["rebalances"]] == [
        "2025-01-03",
        "2025-02-03",
    ]

    # 不传起止日期：覆盖全部行情日期。
    full = run_factor_backtest(
        transaction_cost=0.0,
        db_path=db_path,
    )
    assert full["start_date"] == "2025-01-02"
    assert full["end_date"] == "2025-02-04"
    assert len(full["nav_curve"]) == 4
    assert [record["date"] for record in full["rebalances"]] == [
        "2025-01-02",
        "2025-02-03",
    ]
    # 动量需要 61 条行情，这里只有 4 条，全部调仓日空仓并记录告警。
    assert len(full["warnings"]) == 2


def test_date_range_errors(tmp_path):
    """起止顺序颠倒、区间无交易日、仅 1 个交易日都报 ValueError。"""
    db_path = tmp_path / "date_errors.duckdb"
    dates = [date(2025, 1, 2), date(2025, 1, 3)]
    _create_database(
        db_path,
        stock_rows=[_stock_row("600001", "甲公司")],
        price_rows=_constant_prices(["600001"], dates),
    )

    with pytest.raises(ValueError, match="start_date 不能晚于 end_date"):
        run_factor_backtest(
            start_date="2025-01-03",
            end_date="2025-01-02",
            db_path=db_path,
        )

    with pytest.raises(ValueError, match="没有可用的交易日"):
        run_factor_backtest(
            start_date="2025-03-01",
            end_date="2025-03-31",
            db_path=db_path,
        )

    with pytest.raises(ValueError, match="至少需要 2 个交易日"):
        run_factor_backtest(
            start_date="2025-01-02",
            end_date="2025-01-02",
            db_path=db_path,
        )


# ---------------------------------------------------------------------------
# 参数校验、数据库异常与只读性
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "kwargs",
    [
        {"factor": ""},
        {"factor": "pe"},
        {"factor": None},
        {"factor": 123},
        {"top_n": 0},
        {"top_n": -1},
        {"top_n": True},
        {"top_n": "3"},
        {"top_n": 1.5},
        {"transaction_cost": -0.01},
        {"transaction_cost": float("nan")},
        {"transaction_cost": float("inf")},
        {"transaction_cost": True},
        {"transaction_cost": "0.001"},
        {"transaction_cost": None},
        {"report_lag_days": -1},
        {"report_lag_days": True},
        {"report_lag_days": "90"},
        {"report_lag_days": 1.5},
        {"codes": []},
        {"codes": ["60051"]},
        {"codes": ["600519", "bad"]},
        {"codes": "600519"},
        {"start_date": "2025/01/01"},
        {"end_date": "20250132"},
        {"start_date": 20250101},
        {"start_date": "2025-02-01", "end_date": "2025-01-01"},
        {"benchmark_index": ""},
        {"benchmark_index": "00030"},
        {"benchmark_index": "abcdef"},
        {"benchmark_index": 300},
        {"benchmark_index": True},
        {"risk_free_rate": -0.01},
        {"risk_free_rate": float("nan")},
        {"risk_free_rate": float("inf")},
        {"risk_free_rate": True},
        {"risk_free_rate": "0.0"},
        {"risk_free_rate": None},
    ],
)
def test_parameter_validation_runs_before_database_access(tmp_path, kwargs):
    """非法参数统一抛 ValueError，且在打开数据库之前被拦截。"""
    missing_db = tmp_path / "missing.duckdb"
    with pytest.raises(ValueError):
        run_factor_backtest(db_path=missing_db, **kwargs)
    assert not missing_db.exists()


def test_empty_stock_table_raises_value_error(tmp_path):
    """股票池为空时明确报 ValueError。"""
    db_path = tmp_path / "empty.duckdb"
    _create_database(db_path)
    with pytest.raises(ValueError, match="股票池为空"):
        run_factor_backtest(db_path=db_path)


def test_missing_database_and_missing_tables_raise_runtime_error(tmp_path):
    """数据库不存在或未建表时抛 RuntimeError，且不会创建空库。"""
    missing_db = tmp_path / "missing.duckdb"
    with pytest.raises(RuntimeError, match="财务数据库不存在"):
        run_factor_backtest(db_path=missing_db)
    assert not missing_db.exists()

    empty_db = tmp_path / "no_schema.duckdb"
    conn = connect(empty_db)
    conn.close()
    with pytest.raises(RuntimeError, match="查询财务数据失败"):
        run_factor_backtest(db_path=empty_db)


# ---------------------------------------------------------------------------
# 绩效指标与基准对比
# ---------------------------------------------------------------------------


def _one_stock_setup(
    db_path, *, index_rows=None, seed_benchmark=True, flat=False
):
    """构造单股票 4 个回测交易日的场景。

    默认价格路径为 100 -> 110 -> 99 -> 108.9，用于验证指标公式；
    ``flat=True`` 时价格恒定为 100，用于验证基准对比。
    前面 90 天价格恒定 100，用于满足动量因子至少 61 条行情的要求；
    回测区间取 2025-04-01 ~ 2025-04-04 共 4 个交易日。
    """
    dates = _date_range(date(2025, 1, 1), date(2025, 4, 4))
    price_rows = []
    for index, trade_date in enumerate(dates):
        if flat:
            price = 100.0
        elif index == 90:
            price = 100.0
        elif index == 91:
            price = 110.0
        elif index == 92:
            price = 99.0
        elif index == 93:
            price = 108.9
        else:
            price = 100.0
        price_rows.append(("600001", trade_date, price))
    _create_database(
        db_path,
        stock_rows=[_stock_row("600001", "甲公司")],
        price_rows=price_rows,
        index_rows=index_rows,
        seed_benchmark=seed_benchmark,
    )


def test_performance_metrics_formulas_and_risk_free_rate(tmp_path):
    """验证总收益、年化收益、波动率、最大回撤、Sharpe 与无风险利率。"""
    db_path = tmp_path / "metrics.duckdb"
    _one_stock_setup(db_path)

    result = run_factor_backtest(
        factor="momentum",
        top_n=1,
        start_date="2025-04-01",
        end_date="2025-04-04",
        transaction_cost=0.0,
        db_path=db_path,
    )

    navs = [point["nav"] for point in result["nav_curve"]]
    assert navs == pytest.approx([1.0, 1.1, 0.99, 1.089])
    assert result["risk_free_rate"] == 0.0

    daily_returns = [navs[0] / 1.0 - 1.0]
    for index in range(1, len(navs)):
        daily_returns.append(navs[index] / navs[index - 1] - 1.0)
    mean_daily = statistics.mean(daily_returns)
    std_daily = statistics.stdev(daily_returns)

    metrics = result["metrics"]
    assert metrics["trading_days"] == 4
    assert metrics["total_return"] == pytest.approx(0.089)
    assert metrics["annualized_return"] == pytest.approx(
        1.089 ** (252 / 4) - 1
    )
    assert metrics["annualized_volatility"] == pytest.approx(
        std_daily * math.sqrt(252)
    )
    assert metrics["max_drawdown"] == pytest.approx(0.1)
    assert metrics["sharpe_ratio"] == pytest.approx(
        mean_daily / std_daily * math.sqrt(252)
    )

    # 默认自动补的沪深300基准价格恒定为 100：收益与回撤为 0，
    # 波动率为 0，Sharpe 无法定义返回 None，超额收益等于策略总收益。
    benchmark = result["benchmark"]
    assert benchmark["index_code"] == "000300"
    assert benchmark["index_name"] == "沪深300"
    assert benchmark["initial_nav"] == pytest.approx(1.0)
    assert benchmark["final_nav"] == pytest.approx(1.0)
    assert [point["nav"] for point in benchmark["nav_curve"]] == [
        1.0,
        1.0,
        1.0,
        1.0,
    ]
    assert [
        point["date"] for point in benchmark["nav_curve"]
    ] == [point["date"] for point in result["nav_curve"]]
    assert benchmark["metrics"]["total_return"] == pytest.approx(0.0)
    assert benchmark["metrics"]["annualized_return"] == pytest.approx(0.0)
    assert benchmark["metrics"]["max_drawdown"] == pytest.approx(0.0)
    assert benchmark["metrics"]["annualized_volatility"] == pytest.approx(0.0)
    assert benchmark["metrics"]["sharpe_ratio"] is None
    assert result["excess_return"] == pytest.approx(0.089)

    # 无风险利率按年化口径传入，按 /252 折算为日利率后再计算 Sharpe。
    rf_rate = 0.0252
    with_rf = run_factor_backtest(
        factor="momentum",
        top_n=1,
        start_date="2025-04-01",
        end_date="2025-04-04",
        transaction_cost=0.0,
        risk_free_rate=rf_rate,
        db_path=db_path,
    )
    expected_sharpe = (
        (mean_daily - rf_rate / 252) / std_daily * math.sqrt(252)
    )
    assert with_rf["risk_free_rate"] == pytest.approx(rf_rate)
    assert with_rf["metrics"]["sharpe_ratio"] == pytest.approx(
        expected_sharpe
    )
    assert with_rf["metrics"]["sharpe_ratio"] < metrics["sharpe_ratio"]

    # 包含 None 指标的结果依然可以严格 JSON 序列化（不允许 NaN）。
    json.dumps(result, ensure_ascii=False, allow_nan=False)


def test_max_drawdown_includes_initial_trading_cost(tmp_path):
    """首日建仓成本导致的净值下跌也计入最大回撤（峰值从初始资金 1.0 起算）。"""
    db_path = tmp_path / "cost_drawdown.duckdb"
    dates = _date_range(date(2025, 1, 1), date(2025, 4, 30))
    _create_database(
        db_path,
        stock_rows=[_stock_row("600001", "甲公司")],
        price_rows=_constant_prices(["600001"], dates),
    )

    result = run_factor_backtest(
        factor="momentum",
        top_n=1,
        start_date="2025-04-01",
        end_date="2025-04-30",
        transaction_cost=0.001,
        db_path=db_path,
    )

    assert result["final_nav"] == pytest.approx(0.999)
    metrics = result["metrics"]
    assert metrics["trading_days"] == 30
    assert metrics["total_return"] == pytest.approx(-0.001)
    assert metrics["annualized_return"] == pytest.approx(
        0.999 ** (252 / 30) - 1
    )
    # 若峰值不包含初始资金 1.0，回撤会是 0；这里应体现 0.1% 建仓成本回撤。
    assert metrics["max_drawdown"] == pytest.approx(0.001)
    # 基准无成本、净值恒定 1.0。
    assert result["benchmark"]["metrics"]["max_drawdown"] == pytest.approx(0.0)
    assert result["benchmark"]["metrics"]["sharpe_ratio"] is None
    assert result["excess_return"] == pytest.approx(-0.001)


def test_benchmark_comparison_curve_and_excess_return(tmp_path):
    """基准净值按首日收盘归一化 1.0，并输出基准指标与超额收益。"""
    db_path = tmp_path / "benchmark.duckdb"
    index_rows = [
        ("000300", date(2025, 4, 1), 100.0),
        ("000300", date(2025, 4, 2), 105.0),
        ("000300", date(2025, 4, 3), 110.0),
        ("000300", date(2025, 4, 4), 99.0),
    ]
    _one_stock_setup(
        db_path,
        index_rows=index_rows,
        seed_benchmark=False,
        flat=True,
    )

    # 股价恒定 100，策略无成本、无波动，净值恒为 1.0。
    result = run_factor_backtest(
        factor="momentum",
        top_n=1,
        start_date="2025-04-01",
        end_date="2025-04-04",
        transaction_cost=0.0,
        db_path=db_path,
    )

    benchmark = result["benchmark"]
    benchmark_navs = [point["nav"] for point in benchmark["nav_curve"]]
    assert benchmark_navs == pytest.approx([1.0, 1.05, 1.10, 0.99])
    assert benchmark["final_nav"] == pytest.approx(0.99)
    assert benchmark["metrics"]["trading_days"] == 4
    assert benchmark["metrics"]["total_return"] == pytest.approx(-0.01)
    assert benchmark["metrics"]["annualized_return"] == pytest.approx(
        0.99 ** (252 / 4) - 1
    )
    assert benchmark["metrics"]["max_drawdown"] == pytest.approx(0.1)

    assert result["metrics"]["total_return"] == pytest.approx(0.0)
    assert result["metrics"]["max_drawdown"] == pytest.approx(0.0)
    assert result["metrics"]["sharpe_ratio"] is None
    assert result["excess_return"] == pytest.approx(0.01)
    assert result["warnings"] == []
    json.dumps(result, ensure_ascii=False, allow_nan=False)


def test_benchmark_missing_interior_dates_forward_fill_warning(tmp_path):
    """指数区间内缺交易日时用前值填充并在 warnings 中提示。"""
    db_path = tmp_path / "benchmark_gap.duckdb"
    index_rows = [
        ("000300", date(2025, 4, 1), 100.0),
        ("000300", date(2025, 4, 4), 110.0),
    ]
    _one_stock_setup(
        db_path,
        index_rows=index_rows,
        seed_benchmark=False,
        flat=True,
    )

    result = run_factor_backtest(
        factor="momentum",
        top_n=1,
        start_date="2025-04-01",
        end_date="2025-04-04",
        transaction_cost=0.0,
        db_path=db_path,
    )

    benchmark = result["benchmark"]
    assert [point["nav"] for point in benchmark["nav_curve"]] == pytest.approx(
        [1.0, 1.0, 1.0, 1.1]
    )
    assert benchmark["metrics"]["total_return"] == pytest.approx(0.1)
    assert benchmark["metrics"]["max_drawdown"] == pytest.approx(0.0)
    assert any(
        "基准指数 000300" in warning
        and "2 个交易日缺少行情" in warning
        and "前值填充" in warning
        for warning in result["warnings"]
    )
    assert result["excess_return"] == pytest.approx(-0.1)


def test_benchmark_missing_data_and_disabled_option(tmp_path):
    """指数无数据或起始日无行情报 RuntimeError；关闭基准时正常输出策略指标。"""
    no_index_db = tmp_path / "no_index.duckdb"
    _one_stock_setup(no_index_db, seed_benchmark=False)

    with pytest.raises(RuntimeError, match="基准指数 000300"):
        run_factor_backtest(
            factor="momentum",
            top_n=1,
            start_date="2025-04-01",
            end_date="2025-04-04",
            transaction_cost=0.0,
            db_path=no_index_db,
        )

    # 指数行情从第二个交易日才开始：起始日无法归一化，报错提示起始日无行情。
    late_index_db = tmp_path / "late_index.duckdb"
    _one_stock_setup(
        late_index_db,
        seed_benchmark=False,
        index_rows=[
            ("000300", date(2025, 4, 2), 100.0),
            ("000300", date(2025, 4, 3), 101.0),
            ("000300", date(2025, 4, 4), 102.0),
        ],
    )
    with pytest.raises(RuntimeError, match="回测起始日"):
        run_factor_backtest(
            factor="momentum",
            top_n=1,
            start_date="2025-04-01",
            end_date="2025-04-04",
            transaction_cost=0.0,
            db_path=late_index_db,
        )

    # benchmark_index=None 时不读取 index_daily，基准与超额收益为 None。
    disabled = run_factor_backtest(
        factor="momentum",
        top_n=1,
        start_date="2025-04-01",
        end_date="2025-04-04",
        transaction_cost=0.0,
        benchmark_index=None,
        db_path=no_index_db,
    )
    assert disabled["benchmark"] is None
    assert disabled["excess_return"] is None
    assert disabled["metrics"]["trading_days"] == 4
    assert disabled["metrics"]["total_return"] == pytest.approx(0.089)
    json.dumps(disabled, ensure_ascii=False, allow_nan=False)


def test_backtest_is_read_only(tmp_path):
    """回测过程只读 DuckDB，执行前后各表行数不变。"""
    db_path = tmp_path / "readonly.duckdb"
    dates = _date_range(date(2025, 1, 1), date(2025, 4, 30))
    price_rows = [
        ("600001", trade_date, 100.0 * (1.0005 ** index))
        for index, trade_date in enumerate(dates)
    ]
    _create_database(
        db_path,
        stock_rows=[_stock_row("600001", "甲公司")],
        price_rows=price_rows,
        financial_rows=[_financial_row("600001")],
    )

    conn = connect(db_path)
    try:
        before = {
            table: conn.execute(
                f"SELECT COUNT(*) FROM {table}"
            ).fetchall()[0][0]
            for table in ("stock", "price_daily", "financial_report", "index_daily")
        }
    finally:
        conn.close()

    run_factor_backtest(
        factor="momentum",
        top_n=1,
        start_date="2025-04-01",
        end_date="2025-04-30",
        transaction_cost=0.001,
        db_path=db_path,
    )

    conn = connect(db_path)
    try:
        after = {
            table: conn.execute(
                f"SELECT COUNT(*) FROM {table}"
            ).fetchall()[0][0]
            for table in ("stock", "price_daily", "financial_report", "index_daily")
        }
    finally:
        conn.close()

    assert before == after
