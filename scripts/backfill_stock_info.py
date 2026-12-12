"""补齐 stock 表缺失字段。

背景：
    东财 stock_individual_info_em 在本地环境持续限流。
    主流程已经支持用股票池和财报兜底，但 list_date 仍可能为空。
    本脚本使用交易所官方接口补上市日期，并用财报补总股本。

补数优先级：
    name          : 已有值 -> 股票池名称
    industry      : 已有值 -> 股票池 sector
    total_shares  : 已有值 -> 最新 financial_report.total_shares
                    -> 交易所官方总股本（深/北）
    list_date     : 已有值 -> 交易所官方上市日期

原则：
    - 只补 NULL / 空字符串，不覆盖已有值；
    - 不访问东财；
    - 可重复运行；
    - 每次补数写 logs.data_load_log，task_type='backfill_stock'。

用法：
    python scripts/backfill_stock_info.py --all
    python scripts/backfill_stock_info.py --codes 601088,600519
    python scripts/backfill_stock_info.py --all --dry-run
"""

from __future__ import annotations

import argparse
import sys
import time
from datetime import date, datetime
from pathlib import Path

import akshare as ak
import pandas as pd

# 允许直接运行 "python scripts/backfill_stock_info.py" 时，
# 能从项目根目录导入 app 包。
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")

from app.data.db import DEFAULT_DB_PATH, connect, init_schema
from app.data.load_log import insert_data_load_log, new_batch_id
from app.data.pool import POOL_BY_CODE

STOCK_FIELDS = ("name", "industry", "list_date", "total_shares")


def parse_args() -> argparse.Namespace:
    """解析命令行参数。

    --all     : 补齐 stock 表全部公司
    --codes   : 只补指定公司，逗号分隔
    --dry-run : 只打印计划，不写 stock，不写日志
    --db      : DuckDB 路径
    """
    parser = argparse.ArgumentParser(description="补齐 stock 表缺失字段")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument(
        "--all",
        action="store_true",
        help="补齐 stock 表全部公司",
    )
    group.add_argument(
        "--codes",
        default="",
        help="逗号分隔的 6 位股票代码",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="只打印计划，不写库、不写日志",
    )
    parser.add_argument(
        "--db",
        default=str(DEFAULT_DB_PATH),
        help="DuckDB 文件路径",
    )
    return parser.parse_args()


def _normalize_code(value) -> str:
    """把交易所返回的代码统一成 6 位字符串。

    交易所接口有时返回整数 600000，有时返回字符串 "600000"；
    统一 zfill(6) 后再和股票池代码比较。
    """
    text = str(value).strip()
    if text.endswith(".0"):
        text = text[:-2]
    return text.zfill(6)


def _parse_date(value) -> date | None:
    """解析交易所返回的上市日期，失败返回 None。"""
    if value is None:
        return None
    parsed = pd.to_datetime(value, errors="coerce")
    if pd.isna(parsed):
        return None
    return parsed.date()


def _to_int(value) -> int | None:
    """把总股本转成整数；兼容带千分位的字符串。"""
    if value is None:
        return None
    text = str(value).strip().replace(",", "")
    if not text:
        return None
    try:
        return int(float(text))
    except (TypeError, ValueError):
        return None


def _collect_exchange_rows(
    df: pd.DataFrame,
    code_col: str,
    date_col: str,
    share_col: str | None,
    requested: set[str],
    dates: dict[str, date],
    shares: dict[str, int],
) -> None:
    """从交易所 DataFrame 中提取本次请求代码的上市日期和总股本。"""
    if df is None or df.empty or code_col not in df.columns:
        return

    columns = [code_col]
    if date_col in df.columns:
        columns.append(date_col)
    if share_col and share_col in df.columns:
        columns.append(share_col)

    for row in df[columns].itertuples(index=False, name=None):
        code = _normalize_code(row[0])
        if code not in requested:
            continue
        offset = 1
        if date_col in df.columns:
            listing_date = _parse_date(row[offset])
            if listing_date is not None:
                dates[code] = listing_date
            offset += 1
        if share_col and share_col in df.columns:
            total_shares = _to_int(row[offset])
            if total_shares is not None:
                shares[code] = total_shares


def load_exchange_stock_data(
    codes: list[str],
) -> tuple[dict[str, date], dict[str, int], list[str]]:
    """按交易所加载上市日期和总股本。

    返回：
        (code -> list_date, code -> total_shares, warnings)

    只请求本次涉及的交易所，避免无意义调用。
    """
    requested = {code for code in codes}
    dates: dict[str, date] = {}
    shares: dict[str, int] = {}
    warnings_list: list[str] = []

    sh_main = [
        code for code in requested
        if code.startswith("6") and not code.startswith("688")
    ]
    sh_kcb = [code for code in requested if code.startswith("688")]
    sz_codes = [code for code in requested if code.startswith(("0", "3"))]
    bj_codes = [code for code in requested if code.startswith(("4", "8", "92"))]

    if sh_main:
        try:
            df = ak.stock_info_sh_name_code(symbol="主板A股")
            _collect_exchange_rows(
                df, "证券代码", "上市日期", None,
                set(sh_main), dates, shares,
            )
        except Exception as exc:
            warnings_list.append(f"sh_main_failed:{type(exc).__name__}")

    if sh_kcb:
        try:
            df = ak.stock_info_sh_name_code(symbol="科创板")
            _collect_exchange_rows(
                df, "证券代码", "上市日期", None,
                set(sh_kcb), dates, shares,
            )
        except Exception as exc:
            warnings_list.append(f"sh_kcb_failed:{type(exc).__name__}")

    if sz_codes:
        try:
            df = ak.stock_info_sz_name_code(symbol="A股列表")
            _collect_exchange_rows(
                df, "A股代码", "A股上市日期", "A股总股本",
                set(sz_codes), dates, shares,
            )
        except Exception as exc:
            warnings_list.append(f"sz_failed:{type(exc).__name__}")

    if bj_codes:
        try:
            df = ak.stock_info_bj_name_code()
            _collect_exchange_rows(
                df, "证券代码", "上市日期", "总股本",
                set(bj_codes), dates, shares,
            )
        except Exception as exc:
            warnings_list.append(f"bj_failed:{type(exc).__name__}")

    return dates, shares, warnings_list


def load_latest_financial_shares(conn) -> dict[str, int]:
    """查询每家公司最新一期非空 total_shares。

    同一家公司可能有多个报告期；按 period 倒序取第一条非空值。
    """
    rows = conn.execute(
        "SELECT code, total_shares "
        "FROM ("
        "  SELECT code, total_shares, "
        "         row_number() OVER ("
        "             PARTITION BY code ORDER BY period DESC"
        "         ) AS rn "
        "  FROM financial_report "
        "  WHERE total_shares IS NOT NULL"
        ") t "
        "WHERE rn = 1"
    ).fetchall()
    return {str(code): int(shares) for code, shares in rows}


def _load_stock_rows(conn, codes: list[str] | None) -> dict[str, dict]:
    """读取 stock 当前行；codes=None 表示全部。"""
    rows = conn.execute(
        "SELECT code, name, industry, list_date, total_shares "
        "FROM stock ORDER BY code"
    ).fetchall()
    result = {
        str(code): {
            "name": name,
            "industry": industry,
            "list_date": list_date,
            "total_shares": total_shares,
        }
        for code, name, industry, list_date, total_shares in rows
    }
    if codes is None:
        return result
    return {code: result[code] for code in codes if code in result}


def _is_blank(value) -> bool:
    """判断字段是否为空：NULL 或空字符串。"""
    return value is None or (isinstance(value, str) and not value.strip())


def backfill_stock_info(
    conn,
    codes: list[str] | None = None,
    dry_run: bool = False,
    batch_id: str | None = None,
) -> dict:
    """补齐 stock 表缺失字段并写日志。

    参数：
        conn：DuckDB 连接。
        codes：要补的代码列表；None 表示 stock 表全部公司。
        dry_run：True 时只计算计划，不写 stock、不写日志。
        batch_id：日志批次 ID；None 时自动生成。

    返回：
        dict，包含 total、updated、ok、partial、errors、details、
        exchange_warnings。
    """
    if batch_id is None:
        batch_id = new_batch_id()

    stock_rows = _load_stock_rows(conn, codes)
    target_codes = sorted(stock_rows) if codes is None else list(codes)
    financial_shares = load_latest_financial_shares(conn)

    # 先判断哪些公司需要交易所数据，避免为不需要的代码请求接口。
    need_exchange: list[str] = []
    for code in target_codes:
        current = stock_rows.get(code, {})
        if _is_blank(current.get("list_date")):
            need_exchange.append(code)
        elif _is_blank(current.get("total_shares")) and code not in financial_shares:
            need_exchange.append(code)

    exchange_dates: dict[str, date] = {}
    exchange_shares: dict[str, int] = {}
    exchange_warnings: list[str] = []
    if need_exchange:
        exchange_dates, exchange_shares, exchange_warnings = (
            load_exchange_stock_data(need_exchange)
        )

    details: list[dict] = []
    updated_count = 0
    ok_count = 0
    partial_count = 0
    error_count = 0

    for code in target_codes:
        started_at = datetime.now()
        started_clock = time.perf_counter()
        warnings_list: list[str] = []
        stock_rows_written = 0
        updates: dict = {}
        status = "ok"

        try:
            current = stock_rows.get(code, {})
            is_new = code not in stock_rows
            pool_item = POOL_BY_CODE.get(code, {})

            # 只计算缺失字段，已有值不进入 updates。
            if _is_blank(current.get("name")):
                fallback_name = pool_item.get("name")
                if fallback_name:
                    updates["name"] = fallback_name
            if _is_blank(current.get("industry")):
                fallback_industry = pool_item.get("sector")
                if fallback_industry:
                    updates["industry"] = fallback_industry
            if _is_blank(current.get("total_shares")):
                shares = financial_shares.get(code) or exchange_shares.get(code)
                if shares is not None:
                    updates["total_shares"] = int(shares)
            if _is_blank(current.get("list_date")):
                listing_date = exchange_dates.get(code)
                if listing_date is not None:
                    updates["list_date"] = listing_date

            final = {
                "name": current.get("name"),
                "industry": current.get("industry"),
                "list_date": current.get("list_date"),
                "total_shares": current.get("total_shares"),
            }
            final.update(updates)

            # stock.name 是 NOT NULL；新行没有名称时不能插入。
            if is_new and _is_blank(final.get("name")):
                status = "partial"
                warnings_list.append("name_unresolved")
            else:
                if updates and not dry_run:
                    if is_new:
                        conn.execute(
                            "INSERT INTO stock "
                            "(code, name, industry, list_date, total_shares) "
                            "VALUES (?, ?, ?, ?, ?)",
                            [
                                code,
                                final["name"],
                                final["industry"],
                                final["list_date"],
                                final["total_shares"],
                            ],
                        )
                    else:
                        set_clause = ", ".join(
                            f"{field} = ?" for field in updates
                        )
                        conn.execute(
                            f"UPDATE stock SET {set_clause} WHERE code = ?",
                            [*updates.values(), code],
                        )
                    stock_rows_written = 1
                    updated_count += 1

                for field in STOCK_FIELDS:
                    if _is_blank(final.get(field)):
                        warnings_list.append(f"{field}_unresolved")

                status = "partial" if warnings_list else "ok"

        except Exception as exc:
            status = "error"
            error_count += 1
            warnings_list.append(f"{type(exc).__name__}: {exc}")

        finished_at = datetime.now()
        duration_ms = int((time.perf_counter() - started_clock) * 1000)

        if status == "ok":
            ok_count += 1
        elif status == "partial":
            partial_count += 1

        # dry-run 只展示计划，不写日志。
        if not dry_run:
            try:
                insert_data_load_log(
                    conn,
                    batch_id=batch_id,
                    task_type="backfill_stock",
                    code=code,
                    status=status,
                    stock_rows=stock_rows_written,
                    warnings=warnings_list,
                    stock_info_source="backfill",
                    started_at=started_at,
                    finished_at=finished_at,
                    duration_ms=duration_ms,
                )
            except Exception as log_exc:
                warnings_list.append(
                    f"data_load_log_failed:{type(log_exc).__name__}"
                )

        details.append(
            {
                "code": code,
                "status": status,
                "updates": updates,
                "warnings": warnings_list,
                "stock_rows": stock_rows_written,
            }
        )

    return {
        "batch_id": batch_id,
        "total": len(target_codes),
        "updated": updated_count,
        "ok": ok_count,
        "partial": partial_count,
        "errors": error_count,
        "details": details,
        "exchange_warnings": exchange_warnings,
    }


def main() -> int:
    """执行补数 CLI。

    返回：
        0：全部补齐；
        1：存在未补齐字段或异常；
        2：参数、连接或初始化失败。
    """
    args = parse_args()
    codes = None
    if args.codes:
        codes = [code.strip() for code in args.codes.split(",") if code.strip()]
        if not codes:
            print("--codes 不能为空")
            return 2

    conn = None
    try:
        conn = connect(args.db)
        init_schema(conn)
        result = backfill_stock_info(
            conn,
            codes=codes,
            dry_run=args.dry_run,
        )
    except Exception as exc:
        print(f"补数失败：{type(exc).__name__}: {exc}")
        return 2
    finally:
        if conn is not None:
            conn.close()

    for item in result["details"]:
        prefix = "[dry-run] " if args.dry_run else ""
        updates = ",".join(item["updates"]) if item["updates"] else "-"
        warnings_text = (
            ",".join(item["warnings"]) if item["warnings"] else "-"
        )
        print(
            f"{prefix}{item['code']}：status={item['status']} "
            f"updated={updates} warnings={warnings_text}"
        )

    if result["exchange_warnings"]:
        print(
            "交易所数据告警："
            + ",".join(result["exchange_warnings"])
        )

    planned = sum(1 for item in result["details"] if item["updates"])
    print("----------------------------------------")
    if args.dry_run:
        print(
            f"完成：公司 {result['total']}，计划补数 {planned}，"
            f"ok {result['ok']}，partial {result['partial']}，"
            f"error {result['errors']}，batch_id={result['batch_id']}"
        )
    else:
        print(
            f"完成：公司 {result['total']}，补齐 {result['updated']}，"
            f"ok {result['ok']}，partial {result['partial']}，"
            f"error {result['errors']}，batch_id={result['batch_id']}"
        )
    if args.dry_run:
        print("dry-run：未写 stock，未写日志")

    if result["partial"] or result["errors"]:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
