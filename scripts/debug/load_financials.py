"""单公司财务调试脚本。

用法：
    python scripts/debug/load_financials.py --code 601088 --end 20261231

说明：
    生产入口请使用 scripts/download_data.py。
    本脚本保留用于只调试财务、不拉行情的场景。

这个脚本做什么
--------------
1. 从股票池取公司名称/板块作为兜底；
2. 调东财接口补名称、行业、上市日、总股本（限流时自动降级）；
3. 调摘要 + 新浪利润表/资产负债表，转换成标准财务表；
4. 写入 stock / financial_report（按主键 upsert，重复运行不产生重复行）；
5. 打印缺失标记、NULL 计数、会计恒等式、2025 毛利率和库内行数，便于人工复核。

安全约束
--------
- 只写 stock / financial_report，不调用 reset_schema；
- 不会删除或重建 price_daily，已有行情数据保持不变；
- 数据库异常（例如 DBeaver 仍占用文件）会给出明确提示并退出。
"""

from __future__ import annotations

import argparse
import sys
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")

from app.data.db import DEFAULT_DB_PATH, connect, init_schema
from app.data.financials import (
    FINANCIAL_START,
    fetch_financials,
    fetch_stock_info,
    insert_financial_report,
    insert_stock,
)
from app.data.pool import POOL_BY_CODE


def parse_args() -> argparse.Namespace:
    """解析命令行参数。

    --code   : 6 位股票代码，默认 601088（中国神华）
    --start  : 起始报告期，默认 20220101（2022 年作为 2023 同比基期）
    --end    : 截止报告期，默认今天
    --db     : DuckDB 文件路径，默认 data/research_lens.duckdb
    """
    parser = argparse.ArgumentParser(description="加载单只 A 股财务数据到 DuckDB")
    parser.add_argument("--code", default="601088", help="6 位股票代码")
    parser.add_argument(
        "--start",
        default=FINANCIAL_START,
        help="起始报告期 YYYYMMDD",
    )
    parser.add_argument(
        "--end",
        default=date.today().strftime("%Y%m%d"),
        help="截止报告期 YYYYMMDD",
    )
    parser.add_argument(
        "--db",
        default=str(DEFAULT_DB_PATH),
        help="DuckDB 文件路径",
    )
    return parser.parse_args()


def main() -> int:
    """执行单只股票的财务加载，返回进程退出码。

    返回码：
    0 = 成功
    1 = 数据加载/转换失败
    2 = 数据库连接或建表失败（通常是 DBeaver 占用文件）
    """
    args = parse_args()

    # 股票池兜底：即使东财股票信息接口限流，至少还能拿到名称和行业。
    # 不在股票池里的代码，用代码本身作为名称兜底，避免 stock.name 为空。
    item = POOL_BY_CODE.get(args.code)
    fallback_name = item["name"] if item else args.code
    fallback_industry = item["sector"] if item else None

    # DuckDB 是单文件数据库，DBeaver 以写模式打开时会持有文件锁；
    try:
        conn = connect(args.db)
    except Exception as exc:
        print(f"无法连接数据库：{type(exc).__name__}: {exc}")
        return 2

    # 无论后面成功还是失败，finally 都会关闭连接，避免锁文件残留。
    try:
        # init_schema 会建表，并给已有库补 income_missing/balance_missing 两列。
        # 它是幂等迁移，不会清空已有数据。
        try:
            init_schema(conn)
        except Exception as exc:
            print(f"初始化表失败：{type(exc).__name__}: {exc}")
            print("如果 DBeaver 正打开该库，请先 Disconnect 并退出 DBeaver。")
            return 2

        try:
            # 第一步：股票基础信息。东财失败时 fetch_stock_info 内部会降级，
            # 用股票池名称/板块兜底，不会因为限流中断整个脚本。
            info = fetch_stock_info(
                args.code,
                fallback_name=fallback_name,
                fallback_industry=fallback_industry,
            )
            stock_rows = insert_stock(conn, info)
            print(
                f"股票基础信息：写入/更新 {stock_rows} 行 -> "
                f"{info.iloc[0]['name']}"
            )

            # 第二步：财务数据。fetch_financials 内部会重试、降级并打缺失标记；
            # insert_financial_report 负责 NaN→NULL 和 (code, period) 幂等 upsert。
            financials = fetch_financials(args.code, args.start, args.end)
            financial_rows = insert_financial_report(conn, financials)

            # 第三步：总股本回填。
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
        except Exception as exc:
            # 转换/写库失败：打印异常类型和原因，返回 1。
            print(f"加载失败：{type(exc).__name__}: {exc}")
            return 1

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
            [args.code],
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
            [args.code],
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
            [args.code],
        ).fetchall()[0][0]
        print(f"会计恒等式违例：{violations} 期（容差 1 万元）")

        # 自检 4：2025 年报毛利率。
        # 必须用利润表口径的 gross_profit / revenue；
        # 如果 revenue 为 NULL/0 或 gross_profit 为 NULL，输出“数据缺失”，不硬算。
        margin_rows = conn.execute(
            "SELECT revenue, gross_profit FROM financial_report "
            "WHERE code = ? AND period = ?",
            [args.code, date(2025, 12, 31)],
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
            [args.code, args.code, args.code],
        ).fetchall()[0]
        print(
            f"库内行数：financial_report={financial_count}，"
            f"price_daily={price_count}，metric={metric_count}"
        )
        return 0
    finally:
        conn.close()


if __name__ == "__main__":
    raise SystemExit(main())
