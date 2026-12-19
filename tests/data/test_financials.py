"""W1.4 财务转换与入库测试。

测试分四组：
1. 正常映射：11 个财务字段 + 2 个缺失标记；
2. 降级：利润表缺失、资产负债表缺失、两表都缺、三源全缺；
3. 口径：abstract 成本陷阱、利润表优先级、归母权益优先级、日期过滤；
4. 入库：幂等 upsert、NaN→NULL、stock.name 非空校验。

所有数据库测试都用 tmp_path 创建临时 DuckDB，不碰 data/research_lens.duckdb；
网络接口不参与单元测试，fetch_* 用假 DataFrame 代替。
"""

from datetime import date

import pandas as pd
import pytest

from app.data.db import connect, init_schema
from app.data.financials import (
    FINANCIAL_COLUMNS,
    STOCK_COLUMNS,
    insert_financial_report,
    insert_stock,
    transform_financials,
)


# ---------------------------------------------------------------------------
# 公共构造器
# ---------------------------------------------------------------------------

def make_income(
    period: str = "20231231",
    revenue: float = 1000.0,
    cost: float = 600.0,
    net_profit: float = 200.0,
) -> pd.DataFrame:
    """构造一份最小的利润表：收入 1000、成本 600、归母净利 200。"""
    return pd.DataFrame(
        {
            "报告日": [period],
            "营业收入": [revenue],
            "营业成本": [cost],
            "归属于母公司所有者的净利润": [net_profit],
        }
    )


def make_balance(
    period: str = "20231231",
    assets: float = 5000.0,
    liabilities: float = 2000.0,
    total_equity: float = 3000.0,
    minority: float = 500.0,
    shares: int = 1_000_000,
    parent_equity: float | None = None,
) -> pd.DataFrame:
    """构造一份最小的资产负债表。

    默认：资产 5000 = 负债 2000 + 总权益 3000，少数股东权益 500，
    所以反推的归母权益 = 3000 - 500 = 2500。
    传 parent_equity 时额外提供“归属于母公司股东权益合计”，用于测试优先级。
    """
    data = {
        "报告日": [period],
        "资产总计": [assets],
        "负债合计": [liabilities],
        "所有者权益(或股东权益)合计": [total_equity],
        "少数股东权益": [minority],
        "实收资本(或股本)": [shares],
    }
    if parent_equity is not None:
        data["归属于母公司股东权益合计"] = [parent_equity]
    return pd.DataFrame(data)


def make_abstract(period: str = "20231231") -> pd.DataFrame:
    """构造一份最小的 abstract 常用指标表。

    注意“营业成本”故意写成 800，而利润表成本是 600：
    测试用它验证毛利率必须用利润表的 600，而不是 abstract 的 800。
    """
    return pd.DataFrame(
        {
            "选项": ["常用指标"] * 6,
            "指标": [
                "营业总收入",
                "归母净利润",
                "经营现金流量净额",
                "营业成本",
                "总资产",
                "总负债",
            ],
            period: [1000.0, 200.0, 300.0, 800.0, 5000.0, 2000.0],
        }
    )


# ---------------------------------------------------------------------------
# 正常映射
# ---------------------------------------------------------------------------

def test_transform_maps_all_columns():
    """测试完整三源输入下的 13 列标准映射。

    输入：abstract + 利润表 + 资产负债表，2023 年报。
    预期：
    - 输出 13 列、1 行；
    - 收入/净利/毛利/资产/负债/权益/现金流/股本逐一映射正确；
    - 两个缺失标记都是 FALSE。
    """
    df = transform_financials(
        "601088",
        make_abstract(),
        make_income(),
        make_balance(),
        "20230101",
        "20231231",
    )

    assert list(df.columns) == FINANCIAL_COLUMNS
    assert len(df.columns) == 13
    assert len(df) == 1

    row = df.iloc[0]
    assert row["period"] == date(2023, 12, 31)
    assert row["revenue"] == 1000.0
    assert row["net_profit"] == 200.0
    assert row["gross_profit"] == 400.0
    assert row["total_assets"] == 5000.0
    assert row["total_liabilities"] == 2000.0
    assert row["equity"] == 2500.0
    assert row["minority_interest"] == 500.0
    assert row["operating_cash_flow"] == 300.0
    assert row["total_shares"] == 1_000_000
    assert bool(row["income_missing"]) is False
    assert bool(row["balance_missing"]) is False


def test_cost_trap_uses_income_statement_cost():
    """测试 abstract 成本陷阱：毛利只能用利润表营业成本。

    输入：
    - abstract 的“营业成本”= 800（实际是营业总成本）；
    - 利润表营业成本 = 600，营业收入 = 1000。
    预期：gross_profit = 400；
    不能等于 200（1000 - 800，这是错误口径）。
    """
    df = transform_financials(
        "601088",
        make_abstract(),
        make_income(cost=600.0),
        make_balance(),
        "20230101",
        "20231231",
    )
    assert df["gross_profit"].iloc[0] == 400.0
    assert df["gross_profit"].iloc[0] != 200.0  # 1000 - abstract 800 是错误口径


def test_income_statement_wins_over_abstract():
    """测试利润表优先级：利润表有值时不能被 abstract 覆盖。

    输入：abstract 收入/净利故意写成 9999/8888，
    利润表收入/净利为 1000/200。
    预期：revenue = 1000、net_profit = 200。
    """
    abstract = make_abstract()
    abstract.loc[abstract["指标"] == "营业总收入", "20231231"] = 9999.0
    abstract.loc[abstract["指标"] == "归母净利润", "20231231"] = 8888.0

    df = transform_financials(
        "601088",
        abstract,
        make_income(revenue=1000.0, net_profit=200.0),
        make_balance(),
        "20230101",
        "20231231",
    )
    assert df["revenue"].iloc[0] == 1000.0
    assert df["net_profit"].iloc[0] == 200.0


def test_equity_prefers_parent_equity():
    """测试归母权益优先级。

    输入：资产负债表同时提供归母权益 2600、
    总权益 3000、少数股东权益 500。
    预期：equity = 2600，而不是 3000 - 500 = 2500。
    """
    df = transform_financials(
        "601088",
        make_abstract(),
        make_income(),
        make_balance(parent_equity=2600.0),
        "20230101",
        "20231231",
    )
    # 优先归母权益 2600，而不是 3000 - 500 = 2500
    assert df["equity"].iloc[0] == 2600.0


def test_accounting_identity():
    """测试会计恒等式。

    输入：资产 5000、负债 2000、归母权益 2500、少数股东权益 500。
    预期：资产 = 负债 + 归母权益 + 少数股东权益；
    允许 1 万元以内的取整误差。
    """
    df = transform_financials(
        "601088",
        make_abstract(),
        make_income(),
        make_balance(),
        "20230101",
        "20231231",
    )
    row = df.iloc[0]
    assert abs(
        row["total_assets"]
        - (row["total_liabilities"] + row["equity"] + row["minority_interest"])
    ) <= 10_000


def test_date_range_filter():
    """测试报告期过滤。

    输入：利润表和资产负债表各含 2022、2023 两期。
    预期：start_date=20230101、end_date=20231231 时，
    只保留 2023-12-31，2022 期被过滤掉。
    """
    income = pd.concat(
        [make_income("20221231"), make_income("20231231")],
        ignore_index=True,
    )
    balance = pd.concat(
        [make_balance("20221231"), make_balance("20231231")],
        ignore_index=True,
    )

    df = transform_financials(
        "601088",
        make_abstract(),
        income,
        balance,
        "20230101",
        "20231231",
    )
    assert len(df) == 1
    assert df["period"].iloc[0] == date(2023, 12, 31)


# ---------------------------------------------------------------------------
# 降级
# ---------------------------------------------------------------------------

def test_income_missing_falls_back_to_abstract():
    """测试利润表缺失时的降级。

    输入：利润表为空，abstract 有收入/净利/现金流，
    资产负债表正常。
    预期：
    - 收入、归母净利、经营现金流来自 abstract；
    - 毛利为 NULL（没有利润表成本，不能计算）；
    - income_missing=TRUE，balance_missing=FALSE。
    """
    df = transform_financials(
        "601088",
        make_abstract(),
        pd.DataFrame(),
        make_balance(),
        "20230101",
        "20231231",
    )

    assert not df.empty
    row = df.iloc[0]
    assert row["revenue"] == 1000.0
    assert row["net_profit"] == 200.0
    assert row["operating_cash_flow"] == 300.0
    assert pd.isna(row["gross_profit"])  # 没有利润表成本，毛利不能算
    assert bool(row["income_missing"]) is True
    assert bool(row["balance_missing"]) is False


def test_balance_missing_falls_back_assets_and_liabilities():
    """测试资产负债表缺失时的降级。

    输入：资产负债表为空，abstract 有总资产/总负债，
    利润表正常。
    预期：
    - 总资产、总负债来自 abstract；
    - 归母权益、少数股东权益、期末股本为 NULL；
    - balance_missing=TRUE，income_missing=FALSE。
    """
    df = transform_financials(
        "601088",
        make_abstract(),
        make_income(),
        pd.DataFrame(),
        "20230101",
        "20231231",
    )

    assert not df.empty
    row = df.iloc[0]
    assert row["total_assets"] == 5000.0
    assert row["total_liabilities"] == 2000.0
    assert pd.isna(row["equity"])
    assert pd.isna(row["minority_interest"])
    assert pd.isna(row["total_shares"])
    assert row["gross_profit"] == 400.0
    assert bool(row["income_missing"]) is False
    assert bool(row["balance_missing"]) is True


def test_both_statements_missing_uses_abstract_only():
    """测试两表都缺、仅 abstract 可用的情况。

    输入：利润表、资产负债表为空，abstract 有常用指标。
    预期：
    - 生成一条 abstract-only 行；
    - 收入/净利/现金流/总资产/总负债有值；
    - 毛利/权益/少数股东权益/股本为 NULL；
    - income_missing 和 balance_missing 均为 TRUE。
    """
    df = transform_financials(
        "601088",
        make_abstract(),
        pd.DataFrame(),
        pd.DataFrame(),
        "20230101",
        "20231231",
    )

    assert not df.empty
    row = df.iloc[0]
    assert row["revenue"] == 1000.0
    assert row["net_profit"] == 200.0
    assert row["operating_cash_flow"] == 300.0
    assert row["total_assets"] == 5000.0
    assert row["total_liabilities"] == 2000.0
    assert pd.isna(row["gross_profit"])
    assert pd.isna(row["equity"])
    assert pd.isna(row["minority_interest"])
    assert pd.isna(row["total_shares"])
    assert bool(row["income_missing"]) is True
    assert bool(row["balance_missing"]) is True


def test_all_sources_missing_returns_empty_frame():
    """测试三源全缺时的兜底。

    输入：abstract、利润表、资产负债表全部为空。
    预期：返回空表，但保留 13 列标准结构，不抛异常。
    """
    df = transform_financials(
        "601088",
        pd.DataFrame(),
        pd.DataFrame(),
        pd.DataFrame(),
        "20230101",
        "20231231",
    )
    assert df.empty
    assert list(df.columns) == FINANCIAL_COLUMNS
    assert len(df.columns) == 13


# ---------------------------------------------------------------------------
# 入库
# ---------------------------------------------------------------------------

def test_insert_financial_report_is_idempotent_and_updates(tmp_path):
    """测试 financial_report 的幂等 upsert 与更新。

    输入：同一 (code, period) 连续插入两次，
    再修改 revenue / income_missing 后插第三次。
    预期：
    - 前两次插入后行数始终为 1；
    - 第三次不新增行，但 revenue 和 income_missing 被更新。
    """
    conn = connect(tmp_path / "test.duckdb")
    init_schema(conn)
    try:
        df = transform_financials(
            "601088",
            make_abstract(),
            make_income(),
            make_balance(),
            "20230101",
            "20231231",
        )

        assert insert_financial_report(conn, df) == 1
        assert insert_financial_report(conn, df) == 1  # 插两次

        count = conn.execute(
            "SELECT count(1) FROM financial_report"
        ).fetchall()[0][0]
        assert count == 1

        # 改值再插，验证 upsert 和标记一起更新
        df["revenue"] = [2000.0]
        df["income_missing"] = [True]
        insert_financial_report(conn, df)

        row = conn.execute(
            "SELECT revenue, income_missing FROM financial_report"
        ).fetchall()[0]
        assert row[0] == 2000.0
        assert row[1] is True
    finally:
        conn.close()


def test_missing_values_insert_as_null(tmp_path):
    """测试缺失值入库后是 NULL，而不是 0。

    输入：两表都缺时，transform 产生的
    gross_profit/equity/minority_interest/total_shares 为 NaN。
    预期：入库后这四列都 IS NULL；
    用 SQL count(*) 过滤 IS NULL 能查到 1 行。
    """
    conn = connect(tmp_path / "test.duckdb")
    init_schema(conn)
    try:
        df = transform_financials(
            "601088",
            make_abstract(),
            pd.DataFrame(),
            pd.DataFrame(),
            "20230101",
            "20231231",
        )
        insert_financial_report(conn, df)

        row = conn.execute(
            "SELECT gross_profit, equity, minority_interest, total_shares "
            "FROM financial_report"
        ).fetchall()[0]
        assert all(value is None for value in row)

        null_count = conn.execute(
            "SELECT count(*) FROM financial_report "
            "WHERE gross_profit IS NULL AND equity IS NULL "
            "AND minority_interest IS NULL AND total_shares IS NULL"
        ).fetchall()[0][0]
        assert null_count == 1
    finally:
        conn.close()


def test_insert_stock_is_idempotent(tmp_path):
    """测试 stock 的幂等 upsert。

    输入：同一 code 连续插入两次，再修改 name 插第三次。
    预期：
    - 前两次插入后行数始终为 1；
    - 第三次不新增行，但 name 被更新为“中国神华A”。
    """
    conn = connect(tmp_path / "test.duckdb")
    init_schema(conn)
    try:
        info = pd.DataFrame(
            [
                {
                    "code": "601088",
                    "name": "中国神华",
                    "industry": "煤炭",
                    "list_date": date(2007, 10, 9),
                    "total_shares": 1_000_000,
                }
            ],
            columns=STOCK_COLUMNS,
        )

        assert insert_stock(conn, info) == 1
        assert insert_stock(conn, info) == 1

        count = conn.execute("SELECT count(1) FROM stock").fetchall()[0][0]
        assert count == 1

        info["name"] = ["中国神华A"]
        insert_stock(conn, info)
        name = conn.execute(
            "SELECT name FROM stock WHERE code = '601088'"
        ).fetchall()[0][0]
        assert name == "中国神华A"
    finally:
        conn.close()


def test_insert_stock_preserves_existing_when_new_values_null(tmp_path):
    """stock upsert 不能用 NULL 覆盖已有的 industry/list_date/total_shares。"""
    conn = connect(tmp_path / "test.duckdb")
    init_schema(conn)
    try:
        first = pd.DataFrame(
            [
                {
                    "code": "601088",
                    "name": "中国神华",
                    "industry": "煤炭",
                    "list_date": date(2007, 10, 9),
                    "total_shares": 21689000000,
                }
            ],
            columns=STOCK_COLUMNS,
        )
        insert_stock(conn, first)

        second = pd.DataFrame(
            [
                {
                    "code": "601088",
                    "name": "中国神华",
                    "industry": None,
                    "list_date": None,
                    "total_shares": None,
                }
            ],
            columns=STOCK_COLUMNS,
        )
        insert_stock(conn, second)

        row = conn.execute(
            "SELECT industry, list_date, total_shares "
            "FROM stock WHERE code = '601088'"
        ).fetchall()[0]
        assert row == ("煤炭", date(2007, 10, 9), 21689000000)
    finally:
        conn.close()


def test_insert_stock_rejects_empty_name(tmp_path):
    """测试 stock.name 非空校验。

    输入：name=None 的单行 DataFrame。
    预期：insert_stock 抛 ValueError，拒绝写入；
    对应数据库约束 stock.name NOT NULL。
    """
    conn = connect(tmp_path / "test.duckdb")
    init_schema(conn)
    try:
        info = pd.DataFrame(
            [
                {
                    "code": "601088",
                    "name": None,
                    "industry": None,
                    "list_date": None,
                    "total_shares": None,
                }
            ],
            columns=STOCK_COLUMNS,
        )
        with pytest.raises(ValueError):
            insert_stock(conn, info)
    finally:
        conn.close()
