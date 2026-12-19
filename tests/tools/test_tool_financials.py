"""财务查询工具测试。

所有测试使用 tmp_path 下的临时 DuckDB，不读取真实的
data/research_lens.duckdb，也不访问网络。

覆盖点：
1. 结构化返回：公司名称、报告期降序、字段类型、缺失值保持 None、可 JSON 序列化；
2. 期数行为：默认 4 期、请求期数超过实际行数时返回全部、空结果；
3. 参数校验：非法 code、非法 periods；
4. 异常处理：数据库文件不存在、数据库缺少业务表。
"""

import json
from datetime import date

import pytest

from app.data.db import connect, init_schema
from app.tools.financials import MAX_PERIODS, get_financials


# ---------------------------------------------------------------------------
# 测试数据构造
# ---------------------------------------------------------------------------

def _create_database(db_path, stock_rows=None, financial_rows=None):
    """创建带表结构的临时 DuckDB，并写入测试数据。

    参数
    ----
    db_path:
        临时数据库路径。
    stock_rows:
        列表，每项为 (code, name, industry, list_date, total_shares)。
    financial_rows:
        列表，每项依次对应 financial_report 的 13 列。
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
    finally:
        conn.close()


def _financial_row(code="601088", period=date(2025, 12, 31), **overrides):
    """构造一行完整的 financial_report 测试数据。"""
    values = {
        "code": code,
        "period": period,
        "revenue": 1000.0,
        "net_profit": 200.0,
        "total_assets": 5000.0,
        "total_liabilities": 2000.0,
        "equity": 2500.0,
        "minority_interest": 500.0,
        "operating_cash_flow": 300.0,
        "gross_profit": 400.0,
        "total_shares": 1_000_000,
        "income_missing": False,
        "balance_missing": False,
    }
    values.update(overrides)
    return (
        values["code"],
        values["period"],
        values["revenue"],
        values["net_profit"],
        values["total_assets"],
        values["total_liabilities"],
        values["equity"],
        values["minority_interest"],
        values["operating_cash_flow"],
        values["gross_profit"],
        values["total_shares"],
        values["income_missing"],
        values["balance_missing"],
    )


# ---------------------------------------------------------------------------
# 结构化返回
# ---------------------------------------------------------------------------

def test_get_financials_returns_structured_dict(tmp_path):
    """正常查询：返回公司名称、最近两期数据，字段类型与缺失值正确。"""
    db_path = tmp_path / "financials.duckdb"
    _create_database(
        db_path,
        stock_rows=[("601088", "中国神华", "煤炭", date(2007, 10, 9), 19_868_000_000)],
        financial_rows=[
            _financial_row(period=date(2024, 12, 31), revenue=800.0),
            _financial_row(period=date(2025, 3, 31), revenue=900.0),
            _financial_row(period=date(2025, 6, 30), revenue=950.0),
            _financial_row(
                period=date(2025, 12, 31),
                revenue=1000.0,
                net_profit=200.0,
                total_assets=None,
                total_liabilities=None,
                equity=None,
                minority_interest=None,
                operating_cash_flow=300.0,
                gross_profit=None,
                total_shares=None,
                income_missing=False,
                balance_missing=True,
            ),
        ],
    )

    result = get_financials("601088", 2, db_path=db_path)

    assert result["code"] == "601088"
    assert result["company_name"] == "中国神华"
    assert [item["period"] for item in result["periods"]] == [
        "2025-12-31",
        "2025-06-30",
    ]

    latest = result["periods"][0]
    assert latest == {
        "period": "2025-12-31",
        "revenue": 1000.0,
        "net_profit": 200.0,
        "total_assets": None,
        "total_liabilities": None,
        "equity": None,
        "minority_interest": None,
        "operating_cash_flow": 300.0,
        "gross_profit": None,
        "total_shares": None,
        "income_missing": False,
        "balance_missing": True,
    }
    assert isinstance(latest["revenue"], float)
    assert isinstance(latest["income_missing"], bool)
    assert isinstance(latest["balance_missing"], bool)

    # 工具返回值需要能直接交给 LLM/JSON 层，不能包含 date 等非原生类型。
    encoded = json.dumps(result, ensure_ascii=False)
    assert "中国神华" in encoded

    # 第二新的数据也完整透传。
    previous = result["periods"][1]
    assert previous["period"] == "2025-06-30"
    assert previous["revenue"] == 950.0
    assert previous["total_shares"] == 1_000_000
    assert previous["balance_missing"] is False


def test_get_financials_defaults_to_four_periods(tmp_path):
    """默认 periods=4：有 5 期数据时只返回最新 4 期，且降序排列。"""
    db_path = tmp_path / "financials.duckdb"
    periods = [
        date(2024, 3, 31),
        date(2024, 6, 30),
        date(2024, 9, 30),
        date(2024, 12, 31),
        date(2025, 3, 31),
    ]
    _create_database(
        db_path,
        stock_rows=[("600519", "贵州茅台", "白酒", date(2001, 8, 27), 1_256_197_800)],
        financial_rows=[_financial_row(code="600519", period=p) for p in periods],
    )

    result = get_financials("600519", db_path=db_path)

    assert [item["period"] for item in result["periods"]] == [
        "2025-03-31",
        "2024-12-31",
        "2024-09-30",
        "2024-06-30",
    ]


def test_get_financials_returns_all_when_fewer_rows_than_requested(tmp_path):
    """请求期数超过实际行数：返回全部现有数据，不报错也不补空行。"""
    db_path = tmp_path / "financials.duckdb"
    _create_database(
        db_path,
        stock_rows=[("300750", "宁德时代", "电池", date(2018, 6, 11), 4_399_000_000)],
        financial_rows=[
            _financial_row(code="300750", period=date(2024, 12, 31)),
            _financial_row(code="300750", period=date(2025, 3, 31)),
        ],
    )

    result = get_financials("300750", 10, db_path=db_path)

    assert len(result["periods"]) == 2
    assert [item["period"] for item in result["periods"]] == [
        "2025-03-31",
        "2024-12-31",
    ]


def test_get_financials_accepts_surrounding_whitespace(tmp_path):
    """code 首尾空白会被规范化去掉，返回体中的 code 为规范形式。"""
    db_path = tmp_path / "financials.duckdb"
    _create_database(
        db_path,
        stock_rows=[("601088", "中国神华", "煤炭", None, None)],
        financial_rows=[_financial_row(code="601088")],
    )

    result = get_financials("  601088  ", 1, db_path=db_path)

    assert result["code"] == "601088"
    assert len(result["periods"]) == 1


def test_get_financials_unknown_code_returns_empty_result(tmp_path):
    """股票代码合法但库中无数据：返回空 periods，不抛异常。"""
    db_path = tmp_path / "financials.duckdb"
    _create_database(db_path)

    result = get_financials("999999", db_path=db_path)

    assert result == {
        "code": "999999",
        "company_name": None,
        "periods": [],
    }


def test_get_financials_stock_without_financials_keeps_company_name(tmp_path):
    """stock 表有公司但 financial_report 无数据：保留公司名称，periods 为空。"""
    db_path = tmp_path / "financials.duckdb"
    _create_database(
        db_path,
        stock_rows=[("601088", "中国神华", "煤炭", None, None)],
        financial_rows=[],
    )

    result = get_financials("601088", db_path=db_path)

    assert result == {
        "code": "601088",
        "company_name": "中国神华",
        "periods": [],
    }


def test_get_financials_only_returns_requested_code(tmp_path):
    """多公司数据共存时，只返回请求股票代码对应的数据。"""
    db_path = tmp_path / "financials.duckdb"
    _create_database(
        db_path,
        stock_rows=[
            ("601088", "中国神华", "煤炭", None, None),
            ("600519", "贵州茅台", "白酒", None, None),
        ],
        financial_rows=[
            _financial_row(code="601088", period=date(2025, 3, 31), revenue=1000.0),
            _financial_row(code="600519", period=date(2025, 3, 31), revenue=2000.0),
        ],
    )

    result = get_financials("601088", 4, db_path=db_path)

    assert result["company_name"] == "中国神华"
    assert len(result["periods"]) == 1
    assert result["periods"][0]["revenue"] == 1000.0


# ---------------------------------------------------------------------------
# 参数校验
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "code",
    [
        None,
        601088,
        601088.0,
        "",
        "   ",
        "60108",
        "6010880",
        "601088.SH",
        "SH601088",
        "abcdef",
        "６０１０８８",
        "601 088",
    ],
)
def test_get_financials_rejects_invalid_code(tmp_path, code):
    """非法 code：统一抛 ValueError，且不会检查/创建数据库。"""
    db_path = tmp_path / "financials.duckdb"

    with pytest.raises(ValueError, match="code 必须是 6 位数字字符串"):
        get_financials(code, db_path=db_path)

    # 参数错误发生在数据库检查之前，临时库文件不应被创建。
    assert not db_path.exists()


@pytest.mark.parametrize(
    "periods",
    [
        0,
        -1,
        True,
        False,
        1.5,
        "4",
        None,
        MAX_PERIODS + 1,
    ],
)
def test_get_financials_rejects_invalid_periods(tmp_path, periods):
    """非法 periods：非 int、bool、越界都抛 ValueError。"""
    db_path = tmp_path / "financials.duckdb"
    _create_database(db_path)

    with pytest.raises(ValueError, match="periods"):
        get_financials("601088", periods, db_path=db_path)


def test_get_financials_accepts_boundary_periods(tmp_path):
    """periods 边界值 1 和 MAX_PERIODS 合法。"""
    db_path = tmp_path / "financials.duckdb"
    _create_database(
        db_path,
        stock_rows=[("601088", "中国神华", "煤炭", None, None)],
        financial_rows=[_financial_row(code="601088")],
    )

    assert len(get_financials("601088", 1, db_path=db_path)["periods"]) == 1
    assert (
        len(get_financials("601088", MAX_PERIODS, db_path=db_path)["periods"]) == 1
    )


# ---------------------------------------------------------------------------
# 数据库异常
# ---------------------------------------------------------------------------

def test_get_financials_missing_database_raises_runtime_error(tmp_path):
    """数据库文件不存在：抛 RuntimeError，且不创建空库文件。"""
    db_path = tmp_path / "missing.duckdb"

    with pytest.raises(RuntimeError, match="财务数据库不存在"):
        get_financials("601088", db_path=db_path)

    assert not db_path.exists()


def test_get_financials_missing_tables_raises_runtime_error(tmp_path):
    """数据库文件存在但缺少业务表：包装为 RuntimeError 并保留原因。"""
    db_path = tmp_path / "empty.duckdb"
    # 只创建空数据库文件，不调用 init_schema()。
    conn = connect(db_path)
    conn.close()

    with pytest.raises(RuntimeError, match="查询财务数据失败"):
        get_financials("601088", db_path=db_path)


def test_get_financials_corrupted_database_raises_runtime_error(tmp_path):
    """数据库文件内容损坏：包装为 RuntimeError，而不是泄漏 DuckDB 异常。"""
    db_path = tmp_path / "corrupted.duckdb"
    db_path.write_bytes(b"not a duckdb database")

    with pytest.raises(RuntimeError, match="查询财务数据失败"):
        get_financials("601088", db_path=db_path)
