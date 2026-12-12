from __future__ import annotations

import sys
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")

from app.data.db import DEFAULT_DB_PATH, connect, init_schema
from app.data.download_data import fetch_prices, insert_price_daily
from app.data.financials import (
    FINANCIAL_START,
    fetch_financials,
    fetch_stock_info,
    insert_financial_report,
    insert_stock,
)
from app.data.pool import POOL_BY_CODE

PRICE_COLUMNS = ["code", "trade_date", "open", "high", "low", "close", "volume", "amount"]

def load_one(conn, code: str, start: str, end: str) -> dict:
    """加载一家公司的股票信息、行情、财务，返回统计结果。"""

    data = {}

    # 股票池兜底：即使东财股票信息接口限流，至少还能拿到名称和行业。
    # 不在股票池里的代码，用代码本身作为名称兜底，避免 stock.name 为空。
    item = POOL_BY_CODE.get(code)
    fallback_name = item["name"] if item else code
    fallback_industry = item["sector"] if item else None

    data["code"] = code
    data["name"] = fallback_name

    # init_schema 幂等迁移，不会清空已有数据
    init_schema(conn)

    # 第一步：股票基础信息。东财失败时 fetch_stock_info 内部会降级，
    # 用股票池名称/板块兜底，不会因为限流中断整个脚本。
    info = fetch_stock_info(
        code,
        fallback_name=fallback_name,
        fallback_industry=fallback_industry,
    )
    stock_rows = insert_stock(conn, info)
    print(
        f"股票基础信息：写入/更新 {stock_rows} 行 -> "
        f"{info.iloc[0]['name']}"
    )
    # 第二步：日线行情
    price_df = fetch_prices(code=code, start_date=start, end_date=end)
    insert_price_daily(conn, price_df)

    # 第三步：财务数据。fetch_financials 内部会重试、降级并打缺失标记；
    # insert_financial_report 负责 NaN→NULL 和 (code, period) 幂等 upsert。
    financials = fetch_financials(code, start, end)
    financial_rows = insert_financial_report(conn, financials)

    # 第四步：总股本回填。
    # 东财 push2 限流时 stock.total_shares 为 NULL；
    # 财报资产负债表里有“实收资本(或股本)”，用最新一期回填。
    # 注意：这是“最近报告期期末股本”，不是实时股本。
    shares = (
        financials["total_shares"].dropna()
        if not financials.empty
        else []
    )
    if info.iloc[0]["total_shares"] is None and len(shares) > 0:
        info.loc[0, "total_shares"] = int(shares.iloc[-1])
        insert_stock(conn, info)
        print(
            "stock.total_shares 已用财报期末股本回填："
            f"{info.iloc[0]['total_shares']}"
        )

    # 财务为空时不要继续跑后面的 SQL 自检；
    # 上方 warning 已经区分了“接口失败”与“数据源确实无数据”。
    if financials.empty:
        print("未获取到财务数据。")
        print(
            "若上方有 warning，说明接口失败；"
            "若没有，说明数据源确实没有该区间数据。"
        )
        return 1

    first_period = financials["period"].min()
    last_period = financials["period"].max()
    print(
        f"财务数据：写入/更新 {financial_rows} 行，"
        f"报告期 {first_period} ~ {last_period}"
    )

    # 自检 1：缺失标记分布。
    # income_missing/balance_missing 是 BOOLEAN，SUM(CASE WHEN ...) 统计 TRUE 的期数。
    # coalesce(..., 0) 处理“该公司一行都没有”时 SUM 返回 NULL 的情况。
    # 注意：DuckDB 查询统一用 fetchall()，不要用 fetchone()，
    # 否则可能留下未消费结果，导致后续 register 报 ResourceInUseException。
    income_missing, balance_missing = conn.execute(
        "SELECT "
        "coalesce(sum(CASE WHEN income_missing THEN 1 ELSE 0 END), 0), "
        "coalesce(sum(CASE WHEN balance_missing THEN 1 ELSE 0 END), 0) "
        "FROM financial_report WHERE code = ?",
        [code],
    ).fetchall()[0]
    print(
        f"缺失标记：利润表缺失 {income_missing} 期，"
        f"资产负债表缺失 {balance_missing} 期"
    )

    # 自检 2：关键字段 NULL 计数。
    # 用 count(*) FILTER (WHERE 条件) 统计满足条件的行数；
    # 正常公司如果利润表/资产负债表都取到，这里应主要是 0。
    nulls = conn.execute(
        "SELECT "
        "count(*) FILTER (WHERE revenue IS NULL), "
        "count(*) FILTER (WHERE net_profit IS NULL), "
        "count(*) FILTER (WHERE total_assets IS NULL), "
        "count(*) FILTER (WHERE total_liabilities IS NULL), "
        "count(*) FILTER (WHERE equity IS NULL), "
        "count(*) FILTER (WHERE operating_cash_flow IS NULL), "
        "count(*) FILTER (WHERE gross_profit IS NULL), "
        "count(*) FILTER (WHERE total_shares IS NULL) "
        "FROM financial_report WHERE code = ?",
        [code],
    ).fetchall()[0]
    labels = [
        "revenue",
        "net_profit",
        "total_assets",
        "total_liabilities",
        "equity",
        "operating_cash_flow",
        "gross_profit",
        "total_shares",
    ]
    print(
        "NULL 计数："
        + "，".join(
            f"{label}={count}" for label, count in zip(labels, nulls)
        )
    )

    # 自检 3：会计恒等式。
    # 资产 = 负债 + 归母权益 + 少数股东权益；
    # 四个字段必须都非空才校验，任一为空说明该期数据不完整，跳过而不是判违例。
    # 容差 1 万元：部分数据源按千元/百元取整，严格相等会误报。
    violations = conn.execute(
        "SELECT count(*) FROM financial_report "
        "WHERE code = ? "
        "AND total_assets IS NOT NULL "
        "AND total_liabilities IS NOT NULL "
        "AND equity IS NOT NULL "
        "AND minority_interest IS NOT NULL "
        "AND abs("
        "total_assets - (total_liabilities + equity + minority_interest)"
        ") > 10000",
        [code],
    ).fetchall()[0][0]
    print(f"会计恒等式违例：{violations} 期（容差 1 万元）")

    # 自检 4：2025 年报毛利率。
    # 必须用利润表口径的 gross_profit / revenue；
    # 如果 revenue 为 NULL/0 或 gross_profit 为 NULL，输出“数据缺失”，不硬算。
    margin_rows = conn.execute(
        "SELECT revenue, gross_profit FROM financial_report "
        "WHERE code = ? AND period = ?",
        [code, date(2025, 12, 31)],
    ).fetchall()
    if margin_rows:
        revenue, gross_profit = margin_rows[0]
        if revenue not in (None, 0) and gross_profit is not None:
            print(f"2025 年报毛利率：{gross_profit / revenue:.4%}")
        else:
            print("2025 年报毛利率：数据缺失")
    else:
        print("2025 年报毛利率：无 2025-12-31 数据")

    # 自检 5：库内行数。
    # 特别关注 price_daily：它用于确认本次财务加载没有清掉已有行情。
    # metric 在 W1.6 才生成，当前应为 0。
    financial_count, price_count, metric_count = conn.execute(
        "SELECT "
        "(SELECT count(*) FROM financial_report WHERE code = ?), "
        "(SELECT count(*) FROM price_daily WHERE code = ?), "
        "(SELECT count(*) FROM metric WHERE code = ?)",
        [code, code, code],
    ).fetchall()[0]
    print(
        f"库内行数：financial_report={financial_count}，"
        f"price_daily={price_count}，metric={metric_count}"
    )
    data["price_rows"] = price_count
    data["financial_rows"] = financial_count
    return data

if __name__ == "__main__":
    conn = connect()
    # code_list = ["688981", "601088", "601899", "600900", "601012"]
    code_list = ["601088"]
    for code in code_list:
        print(load_one(conn=conn, code=code, start="20220101", end=None))
    conn.close()