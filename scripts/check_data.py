"""财务数据质检脚本。

检查内容：
1. financial_report 的总行数；
2. 按股票代码统计报告期数量；
3. 会计恒等式：资产 = 负债 + 归母权益 + 少数股东权益（容差 10,000 元）；
4. 毛利率范围：0 <= gross_profit / revenue <= 1。

用法：
    python scripts/check_data.py
    python scripts/check_data.py --db data/research_lens.duckdb

返回码：
    0：全部检查通过
    1：发现数据异常，或没有可校验数据
    2：连接数据库或执行查询失败
"""

import argparse
import sys
from pathlib import Path

# 允许直接运行 "python scripts/check_data.py" 时，
# 能从项目根目录导入 app 包（否则 sys.path 里只有 scripts/）。
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.data.db import DEFAULT_DB_PATH, connect

# Windows 控制台默认编码不一定是 UTF-8；
# 这里显式切换 stdout/stderr，避免中文输出乱码。
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")

# 会计恒等式容差：部分数据源按千元/百元取整，严格相等会误报。
IDENTITY_TOLERANCE = 10_000

# 毛利率合理区间：正常经营下毛利不应超过收入，也不应为负。
# 负毛利在个别行业可能真实存在，但先作为异常拦截，交由人工复核。
GROSS_MARGIN_MIN = 0.0
GROSS_MARGIN_MAX = 1.0


def parse_args() -> argparse.Namespace:
    """解析命令行参数。

    返回：
        argparse.Namespace：包含 db 属性，表示 DuckDB 文件路径。

    说明：
        默认使用 app.data.db.DEFAULT_DB_PATH，
        这样不带参数运行时检查的就是项目主库。
    """
    parser = argparse.ArgumentParser(description="校验财务数据是否可信")
    parser.add_argument(
        "--db",
        default=str(DEFAULT_DB_PATH),
        help="DuckDB 文件路径",
    )
    return parser.parse_args()


def check_accounting_identity(conn) -> tuple[int, list[tuple]]:
    """检查会计恒等式。

    规则：
        total_assets = total_liabilities + equity + minority_interest

    容差：
        IDENTITY_TOLERANCE（10,000 元），用于兼容数据源取整。

    跳过规则：
        四个字段任意一个为 NULL 时，该期无法校验，直接跳过；
        这类数据通常会通过 income_missing / balance_missing 标记出来。

    参数：
        conn：DuckDB 连接。

    返回：
        (可校验期数, 违例行列表)
        违例行格式为 (code, period, total_assets, total_liabilities,
        equity, minority_interest)。
    """
    # 先统计“四个字段都齐全”的可校验期数。
    total = conn.execute(
        "SELECT count(*) "
        "FROM financial_report "
        "WHERE total_assets IS NOT NULL "
        "  AND total_liabilities IS NOT NULL "
        "  AND equity IS NOT NULL "
        "  AND minority_interest IS NOT NULL"
    ).fetchall()[0][0]

    violations: list[tuple] = []

    # 只有存在可校验数据时才查违例，避免空库时做无意义查询。
    if total > 0:
        # 恒等式两边差值超过容差，说明该期数据对不上。
        violations = conn.execute(
            "SELECT code, period, total_assets, total_liabilities, "
            "       equity, minority_interest "
            "FROM financial_report "
            "WHERE total_assets IS NOT NULL "
            "  AND total_liabilities IS NOT NULL "
            "  AND equity IS NOT NULL "
            "  AND minority_interest IS NOT NULL "
            "  AND ABS("
            "        total_assets - (total_liabilities + equity + minority_interest)"
            "      ) > ? "
            "ORDER BY code, period",
            [IDENTITY_TOLERANCE],
        ).fetchall()

    return total, violations


def check_gross_margin(conn) -> tuple[int, list[tuple]]:
    """检查毛利率是否落在合理区间。

    公式：
        gross_margin = gross_profit / revenue

    跳过规则：
        revenue 为 NULL、revenue 为 0、gross_profit 为 NULL 时，
        毛利率无法计算，直接跳过。

    异常规则：
        毛利率 < GROSS_MARGIN_MIN 或 > GROSS_MARGIN_MAX 视为异常。
        负毛利可能是真实业务，但先拦截并提示人工复核。

    参数：
        conn：DuckDB 连接。

    返回：
        (可校验期数, 越界行列表)
        越界行格式为 (code, period, revenue, gross_profit, gross_margin)。
    """
    # 先统计收入非空、收入非 0、毛利非空的可校验期数。
    total = conn.execute(
        "SELECT count(*) "
        "FROM financial_report "
        "WHERE revenue IS NOT NULL "
        "  AND revenue <> 0 "
        "  AND gross_profit IS NOT NULL"
    ).fetchall()[0][0]

    violations: list[tuple] = []

    # 只有存在可校验数据时才查越界行。
    if total > 0:
        violations = conn.execute(
            "SELECT code, period, revenue, gross_profit, "
            "       gross_profit / revenue AS gross_margin "
            "FROM financial_report "
            "WHERE revenue IS NOT NULL "
            "  AND revenue <> 0 "
            "  AND gross_profit IS NOT NULL "
            "  AND (gross_profit / revenue < ? "
            "       OR gross_profit / revenue > ?) "
            "ORDER BY code, period",
            [GROSS_MARGIN_MIN, GROSS_MARGIN_MAX],
        ).fetchall()

    return total, violations


def main() -> int:
    """执行数据质检主流程。

    执行流程：
    1. 连接 DuckDB；
    2. 统计 financial_report 总行数和每家公司报告期数量；
    3. 检查会计恒等式；
    4. 检查毛利率范围；
    5. 汇总结果，有异常返回 1。

    返回：
        0：全部检查通过；
        1：发现数据异常，或没有可校验数据；
        2：连接或查询失败。
    """
    conn = None
    try:
        args = parse_args()
        conn = connect(args.db)

        # 检查 1：financial_report 总行数。
        total = conn.execute(
            "SELECT count(*) FROM financial_report"
        ).fetchall()[0][0]
        print(f"financial_report 总行数：{total}")
        print("----------------------------------------")

        if total == 0:
            print("financial_report 没有数据，无法质检")
            return 1

        # 检查 2：按股票代码统计报告期数量。
        # 这里必须用 fetchall() 取回全部行，不能只取 [0]，
        # 否则多家公司时只会打印第一家。
        rows = conn.execute(
            "SELECT code, count(*) AS periods "
            "FROM financial_report "
            "GROUP BY code "
            "ORDER BY code"
        ).fetchall()

        for code, period_count in rows:
            print(f"{code}: {period_count} 期")

        print("----------------------------------------")

        # 检查 3：会计恒等式。
        checked, identity_violations = check_accounting_identity(conn)
        print(f"会计恒等式：检查 {checked} 期，违例 {len(identity_violations)} 期")
        for row in identity_violations:
            print(f"  {row}")

        # 检查 4：毛利率范围。
        checked, margin_violations = check_gross_margin(conn)
        print(f"毛利率：检查 {checked} 期，越界 {len(margin_violations)} 期")
        for row in margin_violations:
            print(f"  {row}")

        print("----------------------------------------")

        # 汇总：任一检查发现异常，都返回 1，便于批处理和 CI 判断。
        violation_count = len(identity_violations) + len(margin_violations)
        if violation_count > 0:
            print(f"检查未通过：发现 {violation_count} 个问题")
            return 1

        print("全部通过")
        return 0

    except Exception as exc:
        # 统一捕获连接/查询异常，打印异常类型和原因，返回非 0。
        print(f"检查失败：{type(exc).__name__}: {exc}")
        return 2
    finally:
        # 只有连接成功时才关闭，避免 connect() 失败导致 UnboundLocalError。
        if conn is not None:
            conn.close()


if __name__ == "__main__":
    raise SystemExit(main())
