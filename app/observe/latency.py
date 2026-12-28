"""延迟统计（端到端与节点级 P50 / P95）。

本模块只读查询主库 DuckDB 中已持久化的 Trace 数据，不新增埋点、不修改表结构：

- 端到端延迟：``logs.trace_run.duration_ms``（一次请求的总耗时）；
- 节点级延迟：``logs.trace_span`` 中 ``kind = 'node'`` 的 span 耗时
  （按节点名分组；工具 span 不计入）。

统计口径
--------
1. **统计窗口**：按 ``started_at DESC, trace_id DESC`` 取最近 N 条
   ``logs.trace_run``（默认 N=20），与 Trace / 用量查询保持一致；
2. **端到端样本**：所选请求的 ``duration_ms``；``status`` 为 ``ok`` 或
   ``error`` 的请求都计入，无效值（None / 负数 / 非有限数）跳过；
3. **节点级样本**：只取上述请求对应 ``trace_id`` 下 ``kind = 'node'`` 的
   span，按节点名分组；每次节点执行（含重试产生的重复节点）各算一个样本；
4. **分位数**：与端到端评测 metrics 相同的线性插值口径，
   ``rank = (n - 1) * p / 100``，在相邻排序值之间线性插值，保留 2 位小数；
   单样本时 P50 = P95 = 该值；无有效样本时返回 None；
5. **统计字段**：``count / average_ms / p50_ms / p95_ms / min_ms / max_ms``；
6. **排序**：``by_node`` 按 ``p95_ms`` 降序、``average_ms`` 降序、节点名升序，
   慢节点排在前面；
7. **空数据**：数据库文件或表不存在时返回空结果，不创建空库文件；
   ``limit`` 必须为正整数（拒绝 bool）。

命令行
------
::

    python -m app.observe.latency summary
    python -m app.observe.latency summary --limit 10 --db data/research_lens.duckdb
"""

from __future__ import annotations

import argparse
import math
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from app.data import db as db_module
from app.observe.trace import resolve_trace_db_path

# 命令行 summary 默认统计最近多少条请求。
DEFAULT_LATENCY_LIMIT = 20

# 延迟统计（均值、分位数、最小/最大值）保留的小数位数（毫秒）。
LATENCY_DECIMALS = 2

__all__ = [
    "DEFAULT_LATENCY_LIMIT",
    "LATENCY_DECIMALS",
    "format_latency_summary",
    "main",
    "parse_args",
    "percentile",
    "summarize_latency",
]


# ---------------------------------------------------------------------------
# 分位数与统计计算
# ---------------------------------------------------------------------------


def _is_finite_number(value: object) -> bool:
    """判断值是否为非 bool 的有限数字。"""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    return math.isfinite(float(value))


def percentile(values: Sequence[object], percentile: float) -> float | None:
    """计算线性插值分位数。

    参数
    ----
    values:
        数值序列；非数值、bool、NaN / Inf 会被忽略。
    percentile:
        百分位，范围 0-100（例如 50 表示 P50、95 表示 P95）；必须是
        非 bool 的有限数值。

    返回
    ----
    float | None
        线性插值分位数，保留 2 位小数；没有有效数值时返回 None。

    异常
    ----
    ValueError
        ``percentile`` 不是有限数（含 bool）或不在 0-100 范围内时抛出。

    说明
    ----
    采用 ``rank = (n - 1) * p / 100``，在相邻排序值之间线性插值，
    与端到端评测 metrics 的百分位口径保持一致。
    """
    if not _is_finite_number(percentile) or not 0 <= float(percentile) <= 100:
        raise ValueError("percentile 必须是 0-100 之间的有限数值")

    numbers = sorted(
        float(value) for value in values if _is_finite_number(value)
    )
    if not numbers:
        return None
    if len(numbers) == 1:
        return round(numbers[0], LATENCY_DECIMALS)

    p = float(percentile)
    if p <= 0:
        return round(numbers[0], LATENCY_DECIMALS)
    if p >= 100:
        return round(numbers[-1], LATENCY_DECIMALS)

    rank = (len(numbers) - 1) * p / 100.0
    lower = math.floor(rank)
    upper = math.ceil(rank)
    if lower == upper:
        return round(numbers[lower], LATENCY_DECIMALS)

    fraction = rank - lower
    interpolated = (
        numbers[lower] * (1.0 - fraction) + numbers[upper] * fraction
    )
    return round(interpolated, LATENCY_DECIMALS)


def _summarize_durations(values: Sequence[object]) -> dict[str, Any]:
    """汇总一组耗时（毫秒）的样本数、均值与分位数。

    参数
    ----
    values:
        原始耗时序列，可能包含 None、bool、非数值、负数或非有限数。

    返回
    ----
    dict[str, Any]
        包含 ``count``、``average_ms``、``p50_ms``、``p95_ms``、
        ``min_ms``、``max_ms``；``count`` 为 0 时其余字段为 None。

    说明
    ----
    只有非 bool、有限且 ``>= 0`` 的数值会计入样本；均值与极值保留
    2 位小数，分位数复用 ``percentile()``。
    """
    valid_values = [
        float(value)
        for value in values
        if _is_finite_number(value) and float(value) >= 0
    ]
    count = len(valid_values)
    if count == 0:
        return {
            "count": 0,
            "average_ms": None,
            "p50_ms": None,
            "p95_ms": None,
            "min_ms": None,
            "max_ms": None,
        }

    return {
        "count": count,
        "average_ms": round(sum(valid_values) / count, LATENCY_DECIMALS),
        "p50_ms": percentile(valid_values, 50),
        "p95_ms": percentile(valid_values, 95),
        "min_ms": round(min(valid_values), LATENCY_DECIMALS),
        "max_ms": round(max(valid_values), LATENCY_DECIMALS),
    }


# ---------------------------------------------------------------------------
# 数据库查询与汇总
# ---------------------------------------------------------------------------


def _connect_existing(db_path: str | Path | None) -> Any | None:
    """打开已存在的 DuckDB 连接；文件不存在时返回 None（不创建文件）。"""
    path = resolve_trace_db_path(db_path)
    if not path.is_file():
        return None
    return db_module.connect(path)


def _table_exists(conn: Any, table_name: str) -> bool:
    """判断 logs schema 下是否已存在指定表。"""
    count = conn.execute(
        "SELECT count(*) FROM information_schema.tables "
        "WHERE table_schema = 'logs' AND table_name = ?",
        [table_name],
    ).fetchone()[0]
    return bool(count)


def _empty_summary() -> dict[str, Any]:
    """构造无数据时的延迟汇总结构。"""
    return {
        "request_count": 0,
        "end_to_end": _summarize_durations([]),
        "by_node": [],
    }


def _fetch_recent_runs(conn: Any, limit: int) -> list[dict[str, Any]]:
    """按开始时间倒序读取最近 limit 条 trace_run 的耗时信息。"""
    if not _table_exists(conn, "trace_run"):
        return []

    cursor = conn.execute(
        """
        SELECT trace_id, status, duration_ms, started_at
        FROM logs.trace_run
        ORDER BY started_at DESC, trace_id DESC
        LIMIT ?
        """,
        [limit],
    )
    columns = [description[0] for description in cursor.description]
    return [dict(zip(columns, row)) for row in cursor.fetchall()]


def _fetch_node_spans(
    conn: Any,
    trace_ids: Sequence[str],
) -> list[dict[str, Any]]:
    """读取一组 trace_id 对应的节点 span（仅 kind = 'node'）。

    说明
    ----
    只取 ``kind = 'node'`` 的 span；工具 span（``kind = 'tool'``）不参与
    节点级延迟统计。表不存在或 trace_ids 为空时返回空列表。
    """
    if not trace_ids or not _table_exists(conn, "trace_span"):
        return []

    placeholders = ", ".join(["?"] * len(trace_ids))
    cursor = conn.execute(
        f"""
        SELECT trace_id, seq, name, duration_ms
        FROM logs.trace_span
        WHERE kind = 'node' AND trace_id IN ({placeholders})
        ORDER BY trace_id ASC, seq ASC
        """,
        list(trace_ids),
    )
    columns = [description[0] for description in cursor.description]
    return [dict(zip(columns, row)) for row in cursor.fetchall()]


def summarize_latency(
    limit: int = DEFAULT_LATENCY_LIMIT,
    *,
    db_path: str | Path | None = None,
) -> dict[str, Any]:
    """汇总最近若干次请求的端到端与节点级延迟。

    参数
    ----
    limit:
        统计最近多少条 ``logs.trace_run`` 请求，必须是正整数（拒绝 bool）。
    db_path:
        可选的 DuckDB 路径；None 时使用默认主库。文件或表不存在时返回
        空汇总，不创建新数据库文件。

    返回
    ----
    dict[str, Any]
        统计结果字典::

            {
                "request_count": 4,
                "end_to_end": {
                    "count": 4,
                    "average_ms": 250.0,
                    "p50_ms": 250.0,
                    "p95_ms": 385.0,
                    "min_ms": 100.0,
                    "max_ms": 400.0,
                },
                "by_node": [
                    {
                        "node": "compose",
                        "count": 4,
                        "average_ms": 70.0,
                        "p50_ms": 70.0,
                        "p95_ms": 97.0,
                        "min_ms": 40.0,
                        "max_ms": 100.0,
                    },
                    ...
                ],
            }

        - ``request_count``：最近 ``limit`` 条 ``trace_run`` 请求数；
        - ``end_to_end``：所选请求 ``duration_ms`` 的汇总，``count`` 是有效
          耗时样本数；
        - ``by_node``：按节点分组的 span 耗时汇总，按 ``p95_ms`` 降序、
          ``average_ms`` 降序、节点名升序排列；
        - 没有数据时 ``request_count=0``、``end_to_end.count=0``、
          ``by_node=[]``，其余统计值为 None。

    异常
    ----
    ValueError
        ``limit`` 不是正整数（含 bool）时抛出。
    """
    if isinstance(limit, bool) or not isinstance(limit, int) or limit <= 0:
        raise ValueError("limit 必须是正整数")

    conn = _connect_existing(db_path)
    if conn is None:
        return _empty_summary()
    try:
        runs = _fetch_recent_runs(conn, limit)
        if not runs:
            return _empty_summary()

        # 端到端耗时取 trace_run.duration_ms；节点耗时来自同一批 trace_id 的 span。
        end_to_end = _summarize_durations(
            [run.get("duration_ms") for run in runs]
        )
        trace_ids = [
            run["trace_id"]
            for run in runs
            if isinstance(run.get("trace_id"), str) and run["trace_id"]
        ]
        spans = _fetch_node_spans(conn, trace_ids)

        durations_by_node: dict[str, list[Any]] = {}
        for span in spans:
            raw_name = span.get("name")
            node_name = (
                raw_name.strip()
                if isinstance(raw_name, str) and raw_name.strip()
                else "unknown"
            )
            durations_by_node.setdefault(node_name, []).append(
                span.get("duration_ms")
            )

        # 按节点聚合耗时并优先展示 P95 最慢的节点，便于快速定位性能瓶颈。
        by_node: list[dict[str, Any]] = []
        for node_name, durations in durations_by_node.items():
            stats = _summarize_durations(durations)
            by_node.append({"node": node_name, **stats})
        by_node.sort(
            key=lambda item: (
                -(
                    item["p95_ms"]
                    if item["p95_ms"] is not None
                    else -1.0
                ),
                -(
                    item["average_ms"]
                    if item["average_ms"] is not None
                    else -1.0
                ),
                item["node"],
            )
        )

        return {
            "request_count": len(runs),
            "end_to_end": end_to_end,
            "by_node": by_node,
        }
    finally:
        conn.close()


# ---------------------------------------------------------------------------
# 命令行展示
# ---------------------------------------------------------------------------


def _format_ms(value: Any) -> str:
    """把毫秒值格式化为 2 位小数 + ms；缺失或非法值显示 ``-``。"""
    if not _is_finite_number(value):
        return "-"
    return f"{float(value):.{LATENCY_DECIMALS}f}ms"


def _format_stats_line(stats: Mapping[str, Any], *, prefix: str = "") -> str:
    """把一组延迟统计格式化为单行摘要文本。"""
    return (
        f"{prefix}count={stats.get('count', 0)} | "
        f"average={_format_ms(stats.get('average_ms'))} | "
        f"P50={_format_ms(stats.get('p50_ms'))} | "
        f"P95={_format_ms(stats.get('p95_ms'))} | "
        f"min={_format_ms(stats.get('min_ms'))} | "
        f"max={_format_ms(stats.get('max_ms'))}"
    )


def format_latency_summary(data: Mapping[str, Any]) -> str:
    """格式化延迟汇总报告输出。

    参数
    ----
    data:
        ``summarize_latency()`` 返回的字典。

    返回
    ----
    str
        多行文本；``request_count == 0`` 时返回 ``"暂无延迟记录。"``。
    """
    raw_request_count = data.get("request_count", 0)
    request_count = (
        raw_request_count
        if isinstance(raw_request_count, int)
        and not isinstance(raw_request_count, bool)
        else 0
    )
    if request_count <= 0:
        return "暂无延迟记录。"

    raw_end_to_end = data.get("end_to_end")
    end_to_end: Mapping[str, Any] = (
        raw_end_to_end if isinstance(raw_end_to_end, Mapping) else {}
    )

    lines = [
        f"延迟汇总（最近 {request_count} 次请求）：",
        (
            f"请求数: {request_count} | "
            f"端到端有效样本: {end_to_end.get('count', 0)}"
        ),
        (
            f"端到端: average={_format_ms(end_to_end.get('average_ms'))} | "
            f"P50={_format_ms(end_to_end.get('p50_ms'))} | "
            f"P95={_format_ms(end_to_end.get('p95_ms'))} | "
            f"min={_format_ms(end_to_end.get('min_ms'))} | "
            f"max={_format_ms(end_to_end.get('max_ms'))}"
        ),
        "节点级（按 P95 降序）：",
    ]

    raw_by_node = data.get("by_node")
    by_node = raw_by_node if isinstance(raw_by_node, list) else []
    if not by_node:
        lines.append("  （无）")
    else:
        for item in by_node:
            if not isinstance(item, Mapping):
                continue
            node_name = item.get("node")
            label = (
                node_name
                if isinstance(node_name, str) and node_name.strip()
                else "unknown"
            )
            lines.append(f"  - {label}: {_format_stats_line(item)}")
    return "\n".join(lines)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """解析延迟统计命令参数。

    参数
    ----
    argv:
        命令行参数列表（不含程序名）；None 时使用 ``sys.argv``。

    返回
    ----
    argparse.Namespace
        包含 ``command``、``limit``、``db`` 字段。
    """
    parser = argparse.ArgumentParser(
        prog="python -m app.observe.latency",
        description="ResearchLens 延迟统计：端到端与节点级 P50 / P95",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    summary_parser = subparsers.add_parser(
        "summary",
        help="汇总最近若干次请求的端到端与节点级延迟",
    )
    summary_parser.add_argument(
        "--limit",
        type=int,
        default=DEFAULT_LATENCY_LIMIT,
        help=f"统计最近多少条请求，默认 {DEFAULT_LATENCY_LIMIT}",
    )
    summary_parser.add_argument(
        "--db",
        default=None,
        help="DuckDB 路径，默认 data/research_lens.duckdb",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    """延迟统计命令行入口。

    参数
    ----
    argv:
        命令行参数列表（不含程序名）；None 时使用 ``sys.argv``。

    返回
    ----
    int
        - 正常返回 0（没有数据时打印“暂无延迟记录。”也返回 0）；
        - ``--limit`` 非法返回 2；
        - 查询异常返回 1。
    """
    args = parse_args(argv)

    if args.command == "summary":
        try:
            summary = summarize_latency(args.limit, db_path=args.db)
        except ValueError as exc:
            print(f"参数错误：{exc}", file=sys.stderr)
            return 2
        except Exception as exc:  # noqa: BLE001 - CLI 统一转换为退出码
            print(
                f"查询延迟统计失败：{type(exc).__name__}: {exc}",
                file=sys.stderr,
            )
            return 1
        print(format_latency_summary(summary))
        return 0

    print(f"未知命令：{args.command}", file=sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
