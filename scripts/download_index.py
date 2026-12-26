"""下载并补录基准指数日线行情到 DuckDB。

用法：
    # 默认补录沪深300（000300），本地无数据时从 20230101 开始
    python scripts/download_index.py

    # 指定指数、起止日期和数据库
    python scripts/download_index.py --index-code 000300 \
        --start 20230101 --end 20261211 --db data/research_lens.duckdb

    # 忽略本地已有数据，从 --start 全量重抓（幂等 upsert）
    python scripts/download_index.py --full

口径：
- 数据源为腾讯证券指数日线接口（AkShare index_zh_daily_tx），与股票行情同源；
- 本地已有数据时默认只抓最后交易日之后的区间，已最新则跳过；
- 每次写入按 (index_code, trade_date) 幂等 upsert；
- 抓取或写入失败不返回半截数据，退出码非 0 便于脚本编排。
"""

from __future__ import annotations

import argparse
import sys
from datetime import date, datetime
from pathlib import Path

# 允许直接运行 "python scripts/download_index.py" 时，
# 能从项目根目录导入 app 包。
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")

import duckdb

from app.data.db import DEFAULT_DB_PATH, connect, init_schema
from app.data.index_prices import (
    BENCHMARK_INDEXES,
    compute_index_window,
    fetch_index_prices,
    insert_index_daily,
    to_index_symbol,
)

# 与股票行情 download_data.PRICE_START 保持一致的默认起始日期。
INDEX_START = "20230101"


def parse_args() -> argparse.Namespace:
    """解析命令行参数。

    返回
    ----
    argparse.Namespace
        包含 index_code、start、end、db、full 五个配置项。
    """
    parser = argparse.ArgumentParser(
        description="下载并补录基准指数日线行情到 DuckDB"
    )
    parser.add_argument(
        "--index-code",
        default="000300",
        help="6 位指数代码，默认 000300（沪深300）",
    )
    parser.add_argument(
        "--start",
        default=INDEX_START,
        help=f"无本地数据或 --full 时的起始日期 YYYYMMDD，默认 {INDEX_START}",
    )
    parser.add_argument(
        "--end",
        default=None,
        help="截止日期 YYYYMMDD；不传则使用今天",
    )
    parser.add_argument(
        "--db",
        default=str(DEFAULT_DB_PATH),
        help="DuckDB 文件路径",
    )
    parser.add_argument(
        "--full",
        action="store_true",
        help="忽略本地已有数据，从 --start 全量重抓（幂等 upsert）",
    )
    return parser.parse_args()


def latest_index_trade_date(
    conn: duckdb.DuckDBPyConnection,
    index_code: str,
) -> date | None:
    """查询某个指数在 index_daily 中的最大交易日。

    参数
    ----
    conn:
        已初始化的 DuckDB 连接。
    index_code:
        规范化后的 6 位指数代码。

    返回
    ----
    date | None
        已有行情的最后交易日；没有任何数据时返回 None。
    """
    rows = conn.execute(
        "SELECT MAX(trade_date) FROM index_daily WHERE index_code = ?",
        [index_code],
    ).fetchall()
    if not rows or rows[0][0] is None:
        return None
    return rows[0][0]


def main() -> int:
    """执行指数行情补录主流程。

    返回码
    ------
    0：抓取成功，或本地数据已是最新无需抓取；
    1：网络抓取或写库失败；
    2：参数不合法，或数据库连接/初始化失败。
    """
    args = parse_args()

    # 先校验指数代码，避免连上数据库后才发现参数错误。
    try:
        normalized_code = args.index_code.strip()
        symbol = to_index_symbol(normalized_code)
    except ValueError as exc:
        print(f"参数不合法：{exc}")
        return 2

    name = BENCHMARK_INDEXES.get(normalized_code, normalized_code)
    end_text = args.end or datetime.now().strftime("%Y%m%d")

    conn = None
    try:
        conn = connect(args.db)
        init_schema(conn)
    except Exception as exc:
        print(f"数据库连接或初始化失败：{type(exc).__name__}: {exc}")
        if conn is not None:
            conn.close()
        return 2

    try:
        latest = latest_index_trade_date(conn, normalized_code)
        try:
            actual_start, skipped = compute_index_window(
                latest,
                args.start,
                args.end,
                full=args.full,
            )
        except ValueError as exc:
            print(f"参数不合法：{exc}")
            return 2

        if skipped:
            print(
                f"{normalized_code} {name} 已是最新"
                f"（本地最新 {latest}，截止 {end_text}），无需抓取。"
            )
            return 0

        start_text = actual_start.strftime("%Y%m%d")
        print(
            f"开始抓取 {normalized_code} {name}（{symbol}）："
            f"{start_text} ~ {end_text}"
        )

        try:
            price_df = fetch_index_prices(
                normalized_code,
                start_text,
                args.end,
            )
            rows = insert_index_daily(conn, price_df)
        except Exception as exc:
            print(f"抓取或写入失败：{type(exc).__name__}: {exc}")
            return 1

        total, min_date, max_date = conn.execute(
            "SELECT COUNT(*), MIN(trade_date), MAX(trade_date) "
            "FROM index_daily WHERE index_code = ?",
            [normalized_code],
        ).fetchall()[0]

        if rows == 0:
            print(
                f"本次抓取 0 行（区间内没有新的交易日）；"
                f"本地 {normalized_code} 共 {total} 行，"
                f"范围 {min_date} ~ {max_date}。"
            )
        else:
            print(
                f"完成：本次写入/更新 {rows} 行；"
                f"本地 {normalized_code} 共 {total} 行，"
                f"范围 {min_date} ~ {max_date}。"
            )
        return 0
    finally:
        conn.close()


if __name__ == "__main__":
    raise SystemExit(main())
