"""批量加载股票行情与财务数据到 DuckDB。

用法：
    # 默认取股票池前 5 家
    python scripts/download_data.py

    # 指定股票代码
    python scripts/download_data.py --codes 601088,600519,000858

    # 本地东财持续限流时，跳过东财股票信息接口
    python scripts/download_data.py --codes 601088 --skip-eastmoney --sleep 0

    # 只跑一家，便于调试
    python scripts/download_data.py --codes 601088 --limit 1 --sleep 0

    # 本地已有行情但需要回补更早年度时，忽略本地最新交易日全量重抓
    python scripts/download_data.py --codes 601088 --price-start 20200101 --price-full

口径：
- 行情首次从 20200101 开始；后续只补最后交易日之后的区间；
- 传 ``--price-full`` 时忽略本地最新交易日，从 ``--price-start`` 开始重抓，
  用于给已有数据的公司回补更早历史行情（按 code + trade_date 幂等 upsert）；
- 财务从 20200101 开始，覆盖 2020 年以来的年度与季度报告期；
- 单只股票失败不中断整批；
- 每次加载写一条 logs.data_load_log，便于追溯。
"""

from __future__ import annotations

import argparse
import sys
import time
from datetime import date, datetime, timedelta
from pathlib import Path

import duckdb
import pandas as pd

# 允许直接运行 "python scripts/download_data.py" 时，
# 能从项目根目录导入 app 包。
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")

from app.data.db import DEFAULT_DB_PATH, connect, init_schema
from app.data.prices import fetch_prices, insert_price_daily
from app.data.financials import (
    FINANCIAL_START,
    fetch_financials,
    fetch_stock_info,
    insert_financial_report,
    insert_stock,
)
from app.data.load_log import insert_data_load_log, new_batch_id
from app.data.pool import POOL_BY_CODE, STOCK_POOL

# 行情覆盖 2020 年至今，供多年度趋势与因子回测使用；
# 财务与年报语料同样从 2020 年开始，保持年度口径一致。
PRICE_START = "20200101"


def parse_args() -> argparse.Namespace:
    """解析命令行参数。

    返回：
        argparse.Namespace：包含 codes、limit、price_start、price_full、
        financial_start、end、db、sleep、skip_eastmoney 等配置。
    """
    parser = argparse.ArgumentParser(description="批量加载 A 股行情与财务数据")
    parser.add_argument(
        "--codes",
        default="",
        help="逗号分隔的 6 位股票代码；为空时取股票池前 limit 家",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=5,
        help="未指定 --codes 时取前 N 家；<=0 表示全部",
    )
    parser.add_argument(
        "--price-start",
        default=PRICE_START,
        help="行情起始日期 YYYYMMDD",
    )
    parser.add_argument(
        "--price-full",
        action="store_true",
        help="忽略本地已有行情，从 --price-start 全量重抓（幂等 upsert），用于回补更早历史",
    )
    parser.add_argument(
        "--financial-start",
        default=None,
        help="财务起始报告期 YYYYMMDD；不传则自动增量，传值则按该起点重跑",
    )
    parser.add_argument(
        "--end",
        default=None,
        help="截止日期 YYYYMMDD；不传则由接口使用当天",
    )
    parser.add_argument(
        "--db",
        default=str(DEFAULT_DB_PATH),
        help="DuckDB 文件路径",
    )
    parser.add_argument(
        "--sleep",
        type=float,
        default=1.0,
        help="每家公司之间的等待秒数，默认 1 秒",
    )
    parser.add_argument(
        "--skip-eastmoney",
        action="store_true",
        help="跳过东财股票信息接口，直接用股票池兜底",
    )
    return parser.parse_args()


def select_codes(codes_arg: str, limit: int) -> list[str]:
    """确定本次要下载的股票代码列表。

    - 传了 --codes：按逗号拆分，保留非空项；
    - 没传 --codes：取股票池前 limit 家；limit <= 0 时取全部。
    """
    if codes_arg.strip():
        return [code.strip() for code in codes_arg.split(",") if code.strip()]
    if limit <= 0:
        return [item["code"] for item in STOCK_POOL]
    return [item["code"] for item in STOCK_POOL[:limit]]


def latest_trade_date(conn: duckdb.DuckDBPyConnection, code: str) -> date | None:
    """查询某只股票在 price_daily 中的最大交易日。

    返回：
        date：已有行情的最后交易日；
        None：该股票还没有行情数据。
    """
    query = "SELECT MAX(trade_date) FROM price_daily WHERE code = ?"
    result = conn.execute(query, [code]).fetchall()
    if not result or result[0][0] is None:
        return None
    return result[0][0]


def parse_ymd(value: str | date | None) -> date:
    """把 YYYYMMDD 字符串转成 date；None 表示今天。"""
    if value is None:
        return date.today()
    if isinstance(value, date):
        return value
    return datetime.strptime(str(value).strip(), "%Y%m%d").date()


def compute_price_window(
    latest: date | None,
    price_start: str,
    end: str | None,
    full: bool = False,
) -> tuple[date, bool]:
    """计算本次行情实际起点，以及是否跳过请求。

    规则：
    - full=True：忽略本地最新交易日，始终从 price_start 开始重抓，
      用于给已有数据的公司回补更早历史（按 code + trade_date 幂等覆盖）；
    - 没有历史行情：从 price_start 开始；
    - 已有历史行情：从 latest 的下一天开始；
    - 实际起点晚于截止日期：skipped=True，不请求接口。

    参数：
        latest：本地已有行情的最后交易日；无数据时为 None。
        price_start：请求的行情起始日期 YYYYMMDD。
        end：截止日期 YYYYMMDD；None 表示今天。
        full：是否忽略本地最新交易日全量回补；默认 False 保持增量语义。

    返回：
        (actual_start, skipped)
    """
    end_date = parse_ymd(end)
    if full or latest is None:
        actual_start = parse_ymd(price_start)
    else:
        actual_start = latest + timedelta(days=1)
    return actual_start, actual_start > end_date


def latest_financial_period(
    conn: duckdb.DuckDBPyConnection,
    code: str,
) -> date | None:
    """查询某只股票在 financial_report 中的最大报告期。

    返回：
        date：本地已有的最新报告期；
        None：该股票还没有财务数据。
    """
    query = "SELECT MAX(period) FROM financial_report WHERE code = ?"
    result = conn.execute(query, [code]).fetchall()
    if not result or result[0][0] is None:
        return None
    return result[0][0]


def compute_financial_start(
    latest: date | None,
    requested_start: str | None,
) -> date:
    """计算本次财务实际起点。

    规则：
    - 显式传了 --financial-start：严格按用户起点，用于全量重跑；
    - 没传：本地有数据从最新报告期开始（重处理最新期，防止重述）；
    - 没传且本地无数据：从 FINANCIAL_START（20200101）开始。
    """
    if requested_start:
        return parse_ymd(requested_start)
    if latest is None:
        return parse_ymd(FINANCIAL_START)
    return latest


def load_one(
    conn,
    code: str,
    price_start: str,
    financial_start: str | None,
    end: str | None,
    use_eastmoney: bool = True,
    price_full: bool = False,
) -> dict:
    """加载一家公司的股票信息、行情、财务，返回统计结果。

    参数：
        conn：DuckDB 连接。
        code：6 位股票代码。
        price_start：行情起始日期。
        financial_start：财务起始报告期；None 表示按本地最新报告期自动增量。
        end：截止日期；None 表示由接口使用当天。
        use_eastmoney：是否调用东财股票信息接口；False 时直接用股票池兜底。
        price_full：是否忽略本地最新交易日、从 price_start 全量重抓行情。

    返回：
        dict，包含 code、name、status、stock_rows、price_rows、
        financial_rows、warnings、stock_info_source、price_start_used、
        financial_start_used、error_message。

        status 取值：
        - ok：行情和财务都拿到；或已有历史行情、本次无新交易日；
        - partial：财务拿到，但行情为空且此前没有历史行情；
        - no_financials：财务为空。

    说明：
        本函数不打印过程日志，由 main() 统一输出摘要，
        这样批量下载时输出不会太乱。
    """

    latest = latest_trade_date(conn, code)

    # 已有 stock 字段作为兜底，避免跳过东财时用 NULL 覆盖 list_date / 总股本。
    existing_row = conn.execute(
        "SELECT name, industry, list_date, total_shares "
        "FROM stock WHERE code = ?",
        [code],
    ).fetchall()
    if existing_row:
        existing_name, existing_industry, existing_list_date, existing_shares = (
            existing_row[0]
        )
    else:
        existing_name = existing_industry = existing_list_date = None
        existing_shares = None

    item = POOL_BY_CODE.get(code)
    fallback_name = existing_name or (item["name"] if item else code)
    fallback_industry = (
        existing_industry or (item["sector"] if item else None)
    )

    info = fetch_stock_info(
        code,
        fallback_name=fallback_name,
        fallback_industry=fallback_industry,
        fallback_list_date=existing_list_date,
        fallback_total_shares=existing_shares,
        use_eastmoney=use_eastmoney,
    )
    stock_rows = insert_stock(conn, info)
    name = info.iloc[0]["name"]
    stock_info_source = info.attrs.get("stock_info_source", "unknown")

    # 行情增量：没有历史数据从 price_start 开始；
    # 已有历史数据从最后交易日下一天开始；已最新则跳过请求。
    actual_price_start, price_skipped = compute_price_window(
        latest, price_start, end, full=price_full
    )
    if price_skipped:
        price_df = pd.DataFrame()
    else:
        price_df = fetch_prices(
            code=code,
            start_date=actual_price_start.strftime("%Y%m%d"),
            end_date=end,
        )
    insert_price_daily(conn, price_df)

    # 财务增量：接口仍返回全部报告期，但本地只处理最新报告期及以后。
    local_financial_latest = latest_financial_period(conn, code)
    actual_financial_start = compute_financial_start(
        local_financial_latest, financial_start
    )
    financials = fetch_financials(
        code,
        actual_financial_start.strftime("%Y%m%d"),
        end,
    )
    financial_rows = insert_financial_report(conn, financials)

    warnings_list: list[str] = []
    if price_df.empty:
        # 有历史行情时，空结果通常表示没有新交易日（周末/节假日）；
        # 没有历史行情时，空结果才说明行情确实缺失。
        if latest is None:
            warnings_list.append("price_empty")
        else:
            warnings_list.append("price_up_to_date")
    if financials.empty:
        warnings_list.append("financial_empty")
    elif local_financial_latest is not None:
        remote_latest = financials["period"].max()
        if remote_latest > local_financial_latest:
            warnings_list.append(
                f"financial_new_period:{remote_latest.isoformat()}"
            )
        else:
            warnings_list.append("financial_up_to_date")

    # 东财限流或跳过时 stock.total_shares 可能为空；
    # 用财报最新一期期末股本回填，并记录到 warnings 便于追溯。
    if not financials.empty:
        shares = financials["total_shares"].dropna()
        if info.iloc[0]["total_shares"] is None and len(shares) > 0:
            info.loc[0, "total_shares"] = int(shares.iloc[-1])
            insert_stock(conn, info)
            warnings_list.append("total_shares_backfilled")

    if financials.empty:
        status = "no_financials"
    elif price_df.empty and latest is None:
        status = "partial"
    else:
        status = "ok"

    return {
        "code": code,
        "name": name,
        "status": status,
        "stock_rows": stock_rows,
        "price_rows": len(price_df),
        "financial_rows": financial_rows,
        "warnings": warnings_list,
        "stock_info_source": stock_info_source,
        "price_start_used": actual_price_start.strftime("%Y%m%d"),
        "financial_start_used": actual_financial_start.strftime("%Y%m%d"),
        "error_message": None,
    }


def main() -> int:
    """执行批量下载主流程。

    流程：
    1. 解析参数，确定股票列表；
    2. 连接数据库并初始化表结构（只执行一次）；
    3. 逐只加载，单只失败只记录，不中断整批；
    4. 每家公司写一条 logs.data_load_log；
    5. 打印成功/失败汇总。

    返回：
        0：全部成功；
        1：存在失败或数据不完整；
        2：参数错误、数据库连接或初始化失败。
    """
    args = parse_args()
    codes = select_codes(args.codes, args.limit)
    if not codes:
        print("没有可下载的股票代码。")
        return 2

    unknown = [code for code in codes if code not in POOL_BY_CODE]
    if unknown:
        print(f"股票池中不存在：{unknown}")
        return 2

    conn = None
    failures: list[tuple[str, str, str]] = []
    total = len(codes)
    batch_id = new_batch_id()

    try:
        conn = connect(args.db)
        init_schema(conn)

        if args.skip_eastmoney:
            print("东财股票信息：已跳过（--skip-eastmoney），使用股票池兜底")

        for index, code in enumerate(codes, start=1):
            started_at = datetime.now()
            started_clock = time.perf_counter()

            try:
                stats = load_one(
                    conn=conn,
                    code=code,
                    price_start=args.price_start,
                    financial_start=args.financial_start,
                    end=args.end,
                    use_eastmoney=not args.skip_eastmoney,
                    price_full=args.price_full,
                )
            except Exception as exc:
                # 单只股票异常不能中断整批；保留错误信息写日志。
                reason = f"{type(exc).__name__}: {exc}"
                stats = {
                    "code": code,
                    "name": POOL_BY_CODE.get(code, {}).get("name", code),
                    "status": "error",
                    "stock_rows": None,
                    "price_rows": None,
                    "financial_rows": None,
                    "warnings": [],
                    "stock_info_source": None,
                    "price_start_used": args.price_start,
                    "financial_start_used": (
                        args.financial_start or FINANCIAL_START
                    ),
                    "error_message": reason,
                }

            finished_at = datetime.now()
            duration_ms = int((time.perf_counter() - started_clock) * 1000)
            warning_text = (
                ",".join(stats["warnings"]) if stats["warnings"] else "-"
            )

            print(
                f"[{index}/{total}] {code} {stats['name']}："
                f"status={stats['status']} "
                f"price={stats['price_rows']} "
                f"financial={stats['financial_rows']} "
                f"warnings={warning_text} "
                f"source={stats['stock_info_source']}"
            )

            # 日志写入失败不能反过来阻断数据加载，只打印 warning。
            try:
                insert_data_load_log(
                    conn,
                    batch_id=batch_id,
                    task_type="download",
                    code=code,
                    status=stats["status"],
                    stock_rows=stats["stock_rows"],
                    price_rows=stats["price_rows"],
                    financial_rows=stats["financial_rows"],
                    warnings=stats["warnings"],
                    error_message=stats["error_message"],
                    stock_info_source=stats["stock_info_source"],
                    price_start=stats.get(
                        "price_start_used", args.price_start
                    ),
                    financial_start=stats.get(
                        "financial_start_used",
                        args.financial_start or FINANCIAL_START,
                    ),
                    end_date=args.end,
                    started_at=started_at,
                    finished_at=finished_at,
                    duration_ms=duration_ms,
                )
            except Exception as log_exc:
                print(
                    f"  [警告] data_load_log 写入失败："
                    f"{type(log_exc).__name__}: {log_exc}"
                )

            if stats["status"] != "ok":
                failures.append(
                    (code, stats["status"], stats["error_message"] or warning_text)
                )

            # 最后一家后面不需要等待。
            if index < total and args.sleep > 0:
                time.sleep(args.sleep)

    except Exception as exc:
        print(f"数据库连接或初始化失败：{type(exc).__name__}: {exc}")
        return 2
    finally:
        if conn is not None:
            conn.close()

    success_count = total - len(failures)
    print("----------------------------------------")
    print(
        f"完成：成功 {success_count}/{total}，失败 {len(failures)}，"
        f"batch_id={batch_id}"
    )
    if failures:
        print("失败/不完整列表：")
        for code, status, detail in failures:
            print(f"  - {code}: {status} ({detail})")
        return 1

    print("全部完成。下一步运行 python scripts/check_data.py 做数据质检。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
