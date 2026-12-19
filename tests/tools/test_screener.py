"""股票财务条件筛选工具测试。

所有数据库测试都使用 tmp_path 下的临时 DuckDB，不读取真实
data/research_lens.duckdb，也不访问网络。

覆盖点：
1. SQL 口径：ROE、毛利率、同比、PE（TTM）、PB 与 calc_metrics 对齐；
2. SQL 可审计：指标/操作符白名单、参数化占位符、排序与 LIMIT；
3. 筛选行为：多条件 AND、NULL 不入选、缺失标记、历史报告期、默认最新期；
4. 参数校验与数据库异常包装。
"""

import json
import math
from datetime import date

import pytest

from app.data.db import connect, init_schema
from app.tools.metrics import SUPPORTED_METRICS
from app.tools.screener import MAX_LIMIT, build_screen_sql, screen_stocks


# ---------------------------------------------------------------------------
# 测试数据构造
# ---------------------------------------------------------------------------

def _create_database(
    db_path,
    stock_rows=None,
    financial_rows=None,
    price_rows=None,
):
    """创建带表结构的临时 DuckDB 并写入测试数据。

    参数
    ----
    db_path:
        临时数据库路径。
    stock_rows:
        每项为 (code, name, industry, list_date, total_shares)。
    financial_rows:
        每项为 financial_report 的 13 列元组。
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


def _stock_row(code, name, industry="测试行业"):
    """构造一行 stock 测试数据。"""
    return (code, name, industry, None, None)


def _financial_row(
    code="601088",
    period=date(2025, 12, 31),
    revenue=1000.0,
    net_profit=200.0,
    equity=2000.0,
    gross_profit=350.0,
    total_shares=100,
    income_missing=False,
    balance_missing=False,
):
    """构造一行 financial_report 测试数据，只关注筛选相关字段。"""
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


# ---------------------------------------------------------------------------
# 正常筛选与 SQL 口径
# ---------------------------------------------------------------------------

def test_screen_stocks_filters_by_roe_and_pe_with_auditable_sql(tmp_path):
    """多条件 AND 筛选：只有同时满足 ROE 和 PE 条件的股票入选。"""
    db_path = tmp_path / "screen.duckdb"
    _create_database(
        db_path,
        stock_rows=[
            _stock_row("601088", "中国神华", "煤炭"),
            _stock_row("600519", "贵州茅台", "白酒"),
            _stock_row("300750", "宁德时代", "电池"),
        ],
        financial_rows=[
            # 601088: roe=0.10, pe=12*100/200=6
            _financial_row(
                code="601088",
                revenue=1000.0,
                net_profit=200.0,
                equity=2000.0,
                gross_profit=350.0,
                total_shares=100,
            ),
            # 600519: roe=0.10, pe=50*100/500=10
            _financial_row(
                code="600519",
                revenue=2000.0,
                net_profit=500.0,
                equity=5000.0,
                gross_profit=1800.0,
                total_shares=100,
            ),
            # 300750: roe=0.03, pe≈333.33，不满足条件
            _financial_row(
                code="300750",
                revenue=1500.0,
                net_profit=30.0,
                equity=1000.0,
                gross_profit=300.0,
                total_shares=100,
            ),
        ],
        price_rows=[
            ("601088", date(2025, 12, 31), 12.0),
            ("600519", date(2025, 12, 31), 50.0),
            ("300750", date(2025, 12, 31), 100.0),
        ],
    )

    result = screen_stocks(
        [
            {"metric": "roe", "op": ">=", "value": 0.10},
            {"metric": "pe", "op": "<=", "value": 20},
        ],
        db_path=db_path,
    )

    # 按 code 升序稳定排序，300750 不满足条件被排除。
    assert [item["code"] for item in result] == ["600519", "601088"]

    first = result[0]
    assert first["company_name"] == "贵州茅台"
    assert first["industry"] == "白酒"
    assert first["period"] == "2025-12-31"
    assert first["metrics"]["roe"] == pytest.approx(0.10)
    assert first["metrics"]["gross_margin"] == pytest.approx(0.90)
    assert first["metrics"]["pe"] == pytest.approx(10.0)
    assert first["metrics"]["pb"] == pytest.approx(1.0)

    second = result[1]
    assert second["company_name"] == "中国神华"
    assert second["metrics"]["roe"] == pytest.approx(0.10)
    assert second["metrics"]["gross_margin"] == pytest.approx(0.35)
    assert second["metrics"]["pe"] == pytest.approx(6.0)
    assert second["metrics"]["pb"] == pytest.approx(0.60)

    # 结果必须能直接交给 JSON/LLM 层。
    json.dumps(result, ensure_ascii=False)


def test_screen_stocks_respects_limit_after_sorting(tmp_path):
    """LIMIT 在按 code 排序后生效，返回前 N 只满足条件的股票。"""
    db_path = tmp_path / "screen.duckdb"
    _create_database(
        db_path,
        stock_rows=[
            _stock_row("601088", "中国神华"),
            _stock_row("600519", "贵州茅台"),
            _stock_row("000858", "五粮液"),
        ],
        financial_rows=[
            _financial_row(code="601088", net_profit=200.0, equity=2000.0),
            _financial_row(code="600519", net_profit=500.0, equity=5000.0),
            _financial_row(code="000858", net_profit=100.0, equity=1000.0),
        ],
        price_rows=[
            ("601088", date(2025, 12, 31), 12.0),
            ("600519", date(2025, 12, 31), 50.0),
            ("000858", date(2025, 12, 31), 10.0),
        ],
    )

    result = screen_stocks(
        [{"metric": "roe", "op": "==", "value": 0.10}],
        limit=2,
        db_path=db_path,
    )

    assert [item["code"] for item in result] == ["000858", "600519"]


def test_screen_stocks_quarterly_ttm_and_yoy_match_calc_metrics(tmp_path):
    """季度报告期：PE 使用 TTM，同比使用上年同期累计，口径与 calc_metrics 一致。"""
    db_path = tmp_path / "screen.duckdb"
    _create_database(
        db_path,
        stock_rows=[_stock_row("601088", "中国神华")],
        financial_rows=[
            # 上年同期（2024Q1）
            _financial_row(
                code="601088",
                period=date(2024, 3, 31),
                revenue=400.0,
                net_profit=80.0,
                equity=2400.0,
                gross_profit=140.0,
            ),
            # 上年年报（2024 年报）
            _financial_row(
                code="601088",
                period=date(2024, 12, 31),
                revenue=800.0,
                net_profit=160.0,
                equity=2500.0,
                gross_profit=280.0,
            ),
            # 本期（2025Q1）
            _financial_row(
                code="601088",
                period=date(2025, 3, 31),
                revenue=500.0,
                net_profit=100.0,
                equity=2500.0,
                gross_profit=175.0,
            ),
        ],
        price_rows=[("601088", date(2025, 3, 31), 18.0)],
    )

    result = screen_stocks(
        [
            {"metric": "revenue_yoy", "op": ">=", "value": 0.25},
            {"metric": "pe", "op": "<=", "value": 10},
        ],
        period="2025-03-31",
        db_path=db_path,
    )

    assert len(result) == 1
    metrics = result[0]["metrics"]
    # TTM = 100 + 160 - 80 = 180；PE = 18 * 100 / 180 = 10
    assert metrics["revenue_yoy"] == pytest.approx(0.25)
    assert metrics["profit_yoy"] == pytest.approx((100.0 - 80.0) / 80.0)
    assert metrics["pe"] == pytest.approx(10.0)
    assert metrics["roe"] == pytest.approx(100.0 / 2500.0)
    assert metrics["gross_margin"] == pytest.approx(175.0 / 500.0)
    assert metrics["pb"] == pytest.approx(18.0 * 100 / 2500.0)


def test_screen_stocks_price_falls_back_to_latest_trade_date(tmp_path):
    """报告期末无行情时，使用报告期末之前最近交易日收盘价。"""
    db_path = tmp_path / "screen.duckdb"
    _create_database(
        db_path,
        stock_rows=[_stock_row("601088", "中国神华")],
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

    result = screen_stocks(
        [{"metric": "pb", "op": "<=", "value": 0.36}],
        period="20250630",
        db_path=db_path,
    )

    assert len(result) == 1
    # 使用 2025-06-27 的 9.0，而不是 2025-07-01 的 99.0：9*100/2500=0.36
    assert result[0]["metrics"]["pb"] == pytest.approx(0.36)


def test_screen_stocks_defaults_to_latest_period_and_supports_history(tmp_path):
    """不传 period 时取最新报告期；传 period 时可按历史报告期筛选。"""
    db_path = tmp_path / "screen.duckdb"
    _create_database(
        db_path,
        stock_rows=[_stock_row("601088", "中国神华")],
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
            ("601088", date(2024, 12, 31), 10.0),
            ("601088", date(2025, 12, 31), 12.0),
        ],
    )

    latest = screen_stocks(
        [{"metric": "roe", "op": ">=", "value": 0}],
        db_path=db_path,
    )
    history = screen_stocks(
        [{"metric": "roe", "op": ">=", "value": 0}],
        period="20241231",
        db_path=db_path,
    )

    assert latest[0]["period"] == "2025-12-31"
    assert latest[0]["metrics"]["roe"] == pytest.approx(200.0 / 2500.0)
    assert latest[0]["metrics"]["pe"] == pytest.approx(12.0 * 100 / 200.0)

    assert history[0]["period"] == "2024-12-31"
    assert history[0]["metrics"]["roe"] == pytest.approx(160.0 / 2000.0)
    assert history[0]["metrics"]["pe"] == pytest.approx(10.0 * 100 / 160.0)


# ---------------------------------------------------------------------------
# NULL 与缺失标记
# ---------------------------------------------------------------------------

def test_screen_stocks_null_metrics_do_not_pass_filter(tmp_path):
    """指标为 NULL 的股票不会通过 >=、<=、!= 等条件。"""
    db_path = tmp_path / "screen.duckdb"
    _create_database(
        db_path,
        stock_rows=[
            _stock_row("601088", "中国神华"),
            _stock_row("600519", "贵州茅台"),
        ],
        financial_rows=[
            # 601088：亏损 + 缺报表标记，PE/ROE/毛利率/PB 均不可用
            _financial_row(
                code="601088",
                revenue=0.0,
                net_profit=-50.0,
                equity=0.0,
                gross_profit=100.0,
                income_missing=True,
                balance_missing=True,
            ),
            # 600519：正常数据
            _financial_row(
                code="600519",
                revenue=2000.0,
                net_profit=500.0,
                equity=5000.0,
                gross_profit=1800.0,
            ),
        ],
        price_rows=[
            ("601088", date(2025, 12, 31), 10.0),
            ("600519", date(2025, 12, 31), 50.0),
        ],
    )

    for filters in (
        [{"metric": "pe", "op": "!=", "value": 0}],
        [{"metric": "roe", "op": ">=", "value": 0}],
        [{"metric": "gross_margin", "op": "<=", "value": 1}],
        [{"metric": "pb", "op": ">=", "value": 0}],
    ):
        result = screen_stocks(filters, db_path=db_path)
        assert [item["code"] for item in result] == ["600519"]


def test_screen_stocks_excludes_stock_without_price(tmp_path):
    """没有可用行情的股票，PE/PB 为 NULL，不会通过估值条件。"""
    db_path = tmp_path / "screen.duckdb"
    _create_database(
        db_path,
        stock_rows=[
            _stock_row("601088", "中国神华"),
            _stock_row("600519", "贵州茅台"),
        ],
        financial_rows=[
            _financial_row(code="601088"),
            _financial_row(code="600519"),
        ],
        price_rows=[("600519", date(2025, 12, 31), 50.0)],
    )

    result = screen_stocks(
        [{"metric": "pb", "op": "<=", "value": 100}],
        db_path=db_path,
    )

    assert [item["code"] for item in result] == ["600519"]


def test_screen_stocks_empty_financial_table_returns_empty_list(tmp_path):
    """财务表为空时没有可筛选股票，返回空列表而不是异常。"""
    db_path = tmp_path / "empty.duckdb"
    _create_database(db_path)

    result = screen_stocks(
        [{"metric": "roe", "op": ">=", "value": 0}],
        db_path=db_path,
    )

    assert result == []


# ---------------------------------------------------------------------------
# SQL 构建与可审计性
# ---------------------------------------------------------------------------

def test_build_screen_sql_uses_whitelist_and_bound_parameters():
    """构建出的 SQL 只包含白名单公式和占位符，用户值全部在 params 中。"""
    filters = [
        {"metric": "roe", "op": ">=", "value": 0.1},
        {"metric": "pe", "op": "<=", "value": 20},
        {"metric": "pb", "op": "==", "value": 1.5},
    ]

    sql, params = build_screen_sql(filters, "2025-12-31", limit=10)

    assert "WHERE roe >= ? AND pe <= ? AND pb = ?" in sql
    assert "ORDER BY code ASC" in sql
    assert "LIMIT ?" in sql
    # 用户输入的筛选值不应直接出现在 SQL 文本中。
    assert "0.1" not in sql
    assert "20" not in sql.replace("LIMIT ?", "")

    assert params == [
        date(2025, 12, 31),
        date(2024, 12, 31),
        date(2024, 12, 31),
        date(2025, 12, 31),
        0.1,
        20,
        1.5,
        10,
    ]


def test_build_screen_sql_supports_all_metrics_and_operators():
    """所有白名单指标和比较符都能生成合法 SQL 与参数。"""
    operator_to_sql = {
        ">": ">",
        ">=": ">=",
        "<": "<",
        "<=": "<=",
        "==": "=",
        "!=": "!=",
    }
    for metric in SUPPORTED_METRICS:
        for operator, expected_sql_operator in operator_to_sql.items():
            sql, params = build_screen_sql(
                [{"metric": metric, "op": operator, "value": 1}],
                "2025-12-31",
            )
            assert f"WHERE {metric} {expected_sql_operator} ?" in sql
            assert params[-2:] == [1, 20]


# ---------------------------------------------------------------------------
# 参数校验
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "filters",
    [
        None,
        [],
        (),
        "roe >= 0.1",
        {"metric": "roe", "op": ">=", "value": 0.1},
        ["not-a-dict"],
        [{"metric": "roe", "op": ">="}],
        [{"metric": "roe", "op": ">=", "value": 0.1, "extra": 1}],
        [{"metric": "unknown", "op": ">=", "value": 0.1}],
        [{"metric": 123, "op": ">=", "value": 0.1}],
        [{"metric": "roe", "op": "like", "value": 0.1}],
        [{"metric": "roe", "op": 1, "value": 0.1}],
        [{"metric": "roe", "op": ">=", "value": True}],
        [{"metric": "roe", "op": ">=", "value": "0.1"}],
        [{"metric": "roe", "op": ">=", "value": None}],
        [{"metric": "roe", "op": ">=", "value": math.nan}],
        [{"metric": "roe", "op": ">=", "value": math.inf}],
    ],
)
def test_screen_stocks_rejects_invalid_filters(tmp_path, filters):
    """非法筛选条件统一抛 ValueError，且不触碰数据库。"""
    db_path = tmp_path / "screen.duckdb"

    with pytest.raises(ValueError, match="filters|筛选条件"):
        screen_stocks(filters, db_path=db_path)

    assert not db_path.exists()


@pytest.mark.parametrize(
    "limit",
    [0, -1, True, False, 1.5, "20", None, MAX_LIMIT + 1],
)
def test_screen_stocks_rejects_invalid_limit(tmp_path, limit):
    """limit 必须是 1 到 MAX_LIMIT 的非 bool 正整数。"""
    db_path = tmp_path / "screen.duckdb"

    with pytest.raises(ValueError, match="limit"):
        screen_stocks(
            [{"metric": "roe", "op": ">=", "value": 0.1}],
            limit=limit,
            db_path=db_path,
        )

    assert not db_path.exists()


@pytest.mark.parametrize(
    "period",
    ["", "2025/12/31", "2025-02-30", "2025-1-1", "abcdefgh", 20251231],
)
def test_screen_stocks_rejects_invalid_period(tmp_path, period):
    """非法 period 在数据库检查前抛 ValueError。"""
    db_path = tmp_path / "screen.duckdb"

    with pytest.raises(ValueError, match="period"):
        screen_stocks(
            [{"metric": "roe", "op": ">=", "value": 0.1}],
            period=period,
            db_path=db_path,
        )

    assert not db_path.exists()


def test_build_screen_sql_validates_inputs():
    """SQL 构建函数本身也执行参数校验。"""
    with pytest.raises(ValueError, match="filters"):
        build_screen_sql([], "2025-12-31")
    with pytest.raises(ValueError, match="limit"):
        build_screen_sql(
            [{"metric": "roe", "op": ">=", "value": 0.1}],
            "2025-12-31",
            limit=0,
        )
    with pytest.raises(ValueError, match="period"):
        build_screen_sql(
            [{"metric": "roe", "op": ">=", "value": 0.1}],
            "2025-02-30",
        )


# ---------------------------------------------------------------------------
# 数据库异常
# ---------------------------------------------------------------------------

def test_screen_stocks_missing_database_raises_runtime_error(tmp_path):
    """数据库文件不存在：抛 RuntimeError，且不创建空库文件。"""
    db_path = tmp_path / "missing.duckdb"

    with pytest.raises(RuntimeError, match="财务数据库不存在"):
        screen_stocks(
            [{"metric": "roe", "op": ">=", "value": 0.1}],
            db_path=db_path,
        )

    assert not db_path.exists()


def test_screen_stocks_missing_tables_raises_runtime_error(tmp_path):
    """数据库存在但缺少业务表：包装为 RuntimeError。"""
    db_path = tmp_path / "empty.duckdb"
    conn = connect(db_path)
    conn.close()

    with pytest.raises(RuntimeError, match="查询财务数据失败"):
        screen_stocks(
            [{"metric": "roe", "op": ">=", "value": 0.1}],
            db_path=db_path,
        )
