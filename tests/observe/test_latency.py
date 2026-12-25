"""延迟统计（端到端与节点级 P50 / P95）测试。

测试目标：
1. 分位数：线性插值、单样本、空序列、非法百分位、忽略非法数值；
2. 聚合：最近 N 条 trace_run 的端到端延迟，与同窗口节点 span 的节点级延迟；
3. 口径：重试节点分别计样本、工具 span 排除、error 请求计入、异常耗时跳过；
4. 边界：缺库 / 空库 / 缺 trace_span 表 / limit 非法；
5. 集成：真实 trace_session + trace_node 写入的数据可被正确读取；
6. 命令行：summary 输出、空库与非法参数返回码、参数解析。

全部使用 tmp_path 创建临时 DuckDB，不读取也不修改主库。
"""

from __future__ import annotations

from datetime import datetime, timedelta

import pytest

from app.data.db import connect, init_schema
from app.observe.latency import (
    DEFAULT_LATENCY_LIMIT,
    format_latency_summary,
    main as latency_main,
    parse_args as latency_parse_args,
    percentile,
    summarize_latency,
)
from app.observe.trace import trace_node, trace_session


# ---------------------------------------------------------------------------
# 测试辅助
# ---------------------------------------------------------------------------


@pytest.fixture
def latency_db_path(tmp_path):
    """创建已初始化全部表的临时 DuckDB 文件。"""
    path = tmp_path / "latency.duckdb"
    conn = connect(path)
    try:
        init_schema(conn)
    finally:
        conn.close()
    return path


def _insert_run(
    conn,
    *,
    trace_id: str,
    duration_ms,
    started_at: datetime,
    status: str = "ok",
) -> None:
    """写入一条 trace_run 记录。"""
    conn.execute(
        """
        INSERT INTO logs.trace_run (
            trace_id, thread_id, question, status, duration_ms,
            started_at, finished_at
        )
        VALUES (?, ?, ?, ?, ?, ?, ?)
        """,
        [
            trace_id,
            "th",
            f"问题 {trace_id}",
            status,
            duration_ms,
            started_at,
            started_at,
        ],
    )


def _insert_node_span(
    conn,
    *,
    span_id: str,
    trace_id: str,
    seq: int,
    name: str,
    duration_ms,
    started_at: datetime,
    kind: str = "node",
) -> None:
    """写入一条 trace_span 记录。"""
    conn.execute(
        """
        INSERT INTO logs.trace_span (
            span_id, trace_id, seq, kind, name, status,
            started_at, finished_at, duration_ms
        )
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        [
            span_id,
            trace_id,
            seq,
            kind,
            name,
            "ok",
            started_at,
            started_at,
            duration_ms,
        ],
    )


def _seed_latency_traces(db_path) -> None:
    """写入 4 条请求 + 对应节点/工具 span，用于精确校验聚合结果。

    - trace lat-1..lat-4 端到端耗时：100 / 200 / 300 / 400（lat-4 为 error）；
    - 节点耗时：router 10 / 20 / 30 / 40；compose 40 / 60 / 80 / 100；
    - lat-1 / lat-2 额外包含一个耗时很大的 tool span，应被节点级统计排除。
    """
    base = datetime(2026, 12, 25, 10, 0, 0)
    conn = connect(db_path)
    try:
        durations = [100.0, 200.0, 300.0, 400.0]
        for index, duration in enumerate(durations, start=1):
            started = base + timedelta(seconds=index)
            trace_id = f"lat-{index}"
            _insert_run(
                conn,
                trace_id=trace_id,
                duration_ms=duration,
                started_at=started,
                status="error" if index == 4 else "ok",
            )
            _insert_node_span(
                conn,
                span_id=f"span-router-{index}",
                trace_id=trace_id,
                seq=1,
                name="router",
                duration_ms=10.0 * index,
                started_at=started,
            )
            _insert_node_span(
                conn,
                span_id=f"span-compose-{index}",
                trace_id=trace_id,
                seq=2,
                name="compose",
                duration_ms=20.0 + 20.0 * index,
                started_at=started,
            )
            if index in (1, 2):
                _insert_node_span(
                    conn,
                    span_id=f"span-tool-{index}",
                    trace_id=trace_id,
                    seq=3,
                    name="get_financials",
                    duration_ms=5000.0 * index,
                    started_at=started,
                    kind="tool",
                )
    finally:
        conn.close()


# ---------------------------------------------------------------------------
# 分位数
# ---------------------------------------------------------------------------


def test_percentile_linear_interpolation():
    """线性插值分位数与端到端评测 metrics 口径一致。"""
    values = [100, 200, 300, 400]
    assert percentile(values, 50) == 250.0
    assert percentile(values, 95) == 385.0
    assert percentile(values, 0) == 100.0
    assert percentile(values, 100) == 400.0


def test_percentile_single_value_and_empty():
    """单样本返回自身（保留 2 位小数）；空序列返回 None。"""
    assert percentile([123.456], 95) == 123.46
    assert percentile([], 50) is None
    assert percentile([None, True, "x"], 95) is None


def test_percentile_ignores_non_numeric_and_non_finite_values():
    """非数值、bool、NaN / Inf 被忽略，只对有效数字排序插值。"""
    values = [100, "bad", True, float("nan"), float("inf"), None, 200]
    assert percentile(values, 50) == 150.0
    assert percentile(values, 95) == 195.0


@pytest.mark.parametrize(
    "bad_percentile",
    [-1, 101, float("nan"), float("inf"), True, "50", None],
)
def test_percentile_rejects_invalid_percentile(bad_percentile):
    """百分位必须是 0-100 的非 bool 有限数值。"""
    with pytest.raises(ValueError, match="percentile"):
        percentile([1.0, 2.0], bad_percentile)


# ---------------------------------------------------------------------------
# 端到端与节点级聚合
# ---------------------------------------------------------------------------


def test_summarize_latency_end_to_end_and_node_level(latency_db_path):
    """校验端到端与节点级 count/average/P50/P95/min/max 与排序。"""
    _seed_latency_traces(latency_db_path)

    summary = summarize_latency(4, db_path=latency_db_path)

    assert summary["request_count"] == 4
    assert summary["end_to_end"] == {
        "count": 4,
        "average_ms": 250.0,
        "p50_ms": 250.0,
        "p95_ms": 385.0,
        "min_ms": 100.0,
        "max_ms": 400.0,
    }

    by_node = summary["by_node"]
    assert [item["node"] for item in by_node] == ["compose", "router"]
    assert by_node[0] == {
        "node": "compose",
        "count": 4,
        "average_ms": 70.0,
        "p50_ms": 70.0,
        "p95_ms": 97.0,
        "min_ms": 40.0,
        "max_ms": 100.0,
    }
    assert by_node[1] == {
        "node": "router",
        "count": 4,
        "average_ms": 25.0,
        "p50_ms": 25.0,
        "p95_ms": 38.5,
        "min_ms": 10.0,
        "max_ms": 40.0,
    }
    # tool span（get_financials）不参与节点级统计
    assert "get_financials" not in [item["node"] for item in by_node]


def test_summarize_latency_respects_limit_window(latency_db_path):
    """limit 只统计最近 N 条请求，以及这些请求对应的节点 span。"""
    _seed_latency_traces(latency_db_path)

    summary = summarize_latency(2, db_path=latency_db_path)

    assert summary["request_count"] == 2
    assert summary["end_to_end"] == {
        "count": 2,
        "average_ms": 350.0,
        "p50_ms": 350.0,
        "p95_ms": 395.0,
        "min_ms": 300.0,
        "max_ms": 400.0,
    }

    by_node = summary["by_node"]
    assert [item["node"] for item in by_node] == ["compose", "router"]
    assert by_node[0] == {
        "node": "compose",
        "count": 2,
        "average_ms": 90.0,
        "p50_ms": 90.0,
        "p95_ms": 99.0,
        "min_ms": 80.0,
        "max_ms": 100.0,
    }
    assert by_node[1] == {
        "node": "router",
        "count": 2,
        "average_ms": 35.0,
        "p50_ms": 35.0,
        "p95_ms": 39.5,
        "min_ms": 30.0,
        "max_ms": 40.0,
    }


def test_summarize_latency_counts_each_retry_node_execution(latency_db_path):
    """同一请求内重试产生的重复节点每次执行各算一个样本。"""
    base = datetime(2026, 12, 25, 11, 0, 0)
    conn = connect(latency_db_path)
    try:
        _insert_run(
            conn,
            trace_id="retry-1",
            duration_ms=500.0,
            started_at=base,
        )
        for seq, duration in ((1, 100.0), (2, 300.0)):
            _insert_node_span(
                conn,
                span_id=f"retry-span-{seq}",
                trace_id="retry-1",
                seq=seq,
                name="act",
                duration_ms=duration,
                started_at=base,
            )
    finally:
        conn.close()

    summary = summarize_latency(db_path=latency_db_path)

    assert summary["request_count"] == 1
    assert summary["end_to_end"]["count"] == 1
    assert summary["end_to_end"]["p95_ms"] == 500.0

    assert len(summary["by_node"]) == 1
    act = summary["by_node"][0]
    assert act["node"] == "act"
    assert act["count"] == 2
    assert act["average_ms"] == 200.0
    assert act["p50_ms"] == 200.0
    assert act["p95_ms"] == 290.0
    assert act["min_ms"] == 100.0
    assert act["max_ms"] == 300.0


def test_summarize_latency_skips_invalid_durations(tmp_path):
    """None / 负数等非法耗时被跳过；全为非法值的节点排在最后。"""
    db_path = tmp_path / "invalid.duckdb"
    conn = connect(db_path)
    try:
        init_schema(conn)
        base = datetime(2026, 12, 25, 12, 0, 0)
        _insert_run(
            conn,
            trace_id="bad-null",
            duration_ms=None,
            started_at=base,
        )
        _insert_node_span(
            conn,
            span_id="bad-null-span",
            trace_id="bad-null",
            seq=1,
            name="router",
            duration_ms=None,
            started_at=base,
        )
        _insert_run(
            conn,
            trace_id="bad-neg",
            duration_ms=-5.0,
            started_at=base + timedelta(seconds=1),
        )
        _insert_node_span(
            conn,
            span_id="bad-neg-span",
            trace_id="bad-neg",
            seq=1,
            name="router",
            duration_ms=-1.0,
            started_at=base,
        )
        _insert_run(
            conn,
            trace_id="good-1",
            duration_ms=50.0,
            started_at=base + timedelta(seconds=2),
        )
        _insert_node_span(
            conn,
            span_id="good-router",
            trace_id="good-1",
            seq=1,
            name="router",
            duration_ms=20.0,
            started_at=base,
        )
        _insert_node_span(
            conn,
            span_id="good-broken",
            trace_id="good-1",
            seq=2,
            name="broken",
            duration_ms=None,
            started_at=base,
        )
    finally:
        conn.close()

    summary = summarize_latency(db_path=db_path)

    assert summary["request_count"] == 3
    assert summary["end_to_end"] == {
        "count": 1,
        "average_ms": 50.0,
        "p50_ms": 50.0,
        "p95_ms": 50.0,
        "min_ms": 50.0,
        "max_ms": 50.0,
    }
    assert [item["node"] for item in summary["by_node"]] == ["router", "broken"]
    router = summary["by_node"][0]
    assert router["count"] == 1
    assert router["average_ms"] == 20.0
    assert router["p95_ms"] == 20.0
    broken = summary["by_node"][1]
    assert broken == {
        "node": "broken",
        "count": 0,
        "average_ms": None,
        "p50_ms": None,
        "p95_ms": None,
        "min_ms": None,
        "max_ms": None,
    }


# ---------------------------------------------------------------------------
# 空数据与容错
# ---------------------------------------------------------------------------


def test_summarize_latency_missing_database_returns_empty(tmp_path):
    """数据库文件不存在时返回空汇总且不创建文件。"""
    missing = tmp_path / "missing.duckdb"
    summary = summarize_latency(db_path=missing)
    assert summary == {
        "request_count": 0,
        "end_to_end": {
            "count": 0,
            "average_ms": None,
            "p50_ms": None,
            "p95_ms": None,
            "min_ms": None,
            "max_ms": None,
        },
        "by_node": [],
    }
    assert not missing.exists()


def test_summarize_latency_empty_database_returns_empty(tmp_path):
    """空库（无业务数据）返回空汇总。"""
    empty_db = tmp_path / "empty.duckdb"
    conn = connect(empty_db)
    try:
        init_schema(conn)
    finally:
        conn.close()

    summary = summarize_latency(db_path=empty_db)
    assert summary["request_count"] == 0
    assert summary["end_to_end"]["count"] == 0
    assert summary["by_node"] == []


def test_summarize_latency_without_trace_span_table(latency_db_path):
    """只有 trace_run 没有 trace_span 表时仍统计端到端，节点列表为空。"""
    base = datetime(2026, 12, 25, 13, 0, 0)
    conn = connect(latency_db_path)
    try:
        _insert_run(
            conn,
            trace_id="only-run",
            duration_ms=123.456,
            started_at=base,
        )
        conn.execute("DROP TABLE logs.trace_span")
    finally:
        conn.close()

    summary = summarize_latency(db_path=latency_db_path)
    assert summary["request_count"] == 1
    assert summary["end_to_end"]["count"] == 1
    assert summary["end_to_end"]["p95_ms"] == 123.46
    assert summary["by_node"] == []


def test_summarize_latency_raw_empty_db_without_tables(tmp_path):
    """数据库文件存在但没有任何表时返回空汇总，不报错。"""
    raw_db = tmp_path / "raw.duckdb"
    conn = connect(raw_db)
    conn.close()

    summary = summarize_latency(db_path=raw_db)
    assert summary["request_count"] == 0
    assert summary["by_node"] == []


@pytest.mark.parametrize("limit", [0, -1, True, "1", 1.5])
def test_summarize_latency_rejects_invalid_limit(tmp_path, limit):
    """limit 非正整数（含 bool）时抛 ValueError。"""
    with pytest.raises(ValueError, match="limit"):
        summarize_latency(limit, db_path=tmp_path / "invalid.duckdb")


# ---------------------------------------------------------------------------
# 真实 Trace 集成
# ---------------------------------------------------------------------------


def test_summarize_latency_reads_real_trace_session_data(tmp_path):
    """trace_session + trace_node 写入的数据可直接被延迟统计读取。"""
    db_path = tmp_path / "real_trace.duckdb"

    def retrieve_node(state):
        return {"docs": []}

    wrapped = trace_node("retrieve", retrieve_node)
    with trace_session(
        trace_id="lat-real-1",
        question="真实 Trace 延迟",
        db_path=db_path,
    ):
        wrapped({"question": "真实 Trace 延迟"})

    summary = summarize_latency(db_path=db_path)

    assert summary["request_count"] == 1
    assert summary["end_to_end"]["count"] == 1
    assert summary["end_to_end"]["average_ms"] is not None
    assert summary["end_to_end"]["p95_ms"] is not None
    assert [item["node"] for item in summary["by_node"]] == ["retrieve"]
    assert summary["by_node"][0]["count"] == 1
    assert summary["by_node"][0]["p50_ms"] is not None
    assert summary["by_node"][0]["p95_ms"] is not None


# ---------------------------------------------------------------------------
# 命令行
# ---------------------------------------------------------------------------


def test_cli_summary_prints_latency_report(latency_db_path, capsys):
    """latency summary 打印端到端与节点级 P50 / P95。"""
    _seed_latency_traces(latency_db_path)

    exit_code = latency_main(
        ["summary", "--limit", "4", "--db", str(latency_db_path)]
    )

    output = capsys.readouterr().out
    assert exit_code == 0
    assert "延迟汇总（最近 4 次请求）：" in output
    assert "请求数: 4 | 端到端有效样本: 4" in output
    assert (
        "端到端: average=250.00ms | P50=250.00ms | P95=385.00ms | "
        "min=100.00ms | max=400.00ms"
    ) in output
    assert "节点级（按 P95 降序）：" in output
    assert (
        "- compose: count=4 | average=70.00ms | P50=70.00ms | "
        "P95=97.00ms | min=40.00ms | max=100.00ms"
    ) in output
    assert (
        "- router: count=4 | average=25.00ms | P50=25.00ms | "
        "P95=38.50ms | min=10.00ms | max=40.00ms"
    ) in output


def test_cli_summary_empty_database_and_no_creation(tmp_path, capsys):
    """无数据时打印“暂无延迟记录。”返回 0，且不创建数据库文件。"""
    missing = tmp_path / "missing.duckdb"

    exit_code = latency_main(["summary", "--db", str(missing)])

    assert exit_code == 0
    assert "暂无延迟记录。" in capsys.readouterr().out
    assert not missing.exists()


def test_cli_summary_invalid_limit_returns_2(tmp_path, capsys):
    """--limit 非正整数时打印参数错误并返回 2。"""
    exit_code = latency_main(
        ["summary", "--limit", "0", "--db", str(tmp_path / "x.duckdb")]
    )
    assert exit_code == 2
    assert "参数错误" in capsys.readouterr().err


def test_format_latency_summary_handles_empty_and_missing_fields():
    """格式化函数对空数据与缺失字段使用占位文案，不抛异常。"""
    assert format_latency_summary({"request_count": 0}) == "暂无延迟记录。"
    text = format_latency_summary(
        {
            "request_count": 1,
            "end_to_end": {"count": 0},
            "by_node": [],
        }
    )
    assert "端到端: average=- | P50=- | P95=- | min=- | max=-" in text
    assert "  （无）" in text


def test_parse_args_defaults_and_subcommands():
    """parse_args 解析 summary 子命令与默认参数。"""
    summary_args = latency_parse_args(["summary"])
    assert summary_args.command == "summary"
    assert summary_args.limit == DEFAULT_LATENCY_LIMIT
    assert summary_args.db is None

    custom_args = latency_parse_args(
        ["summary", "--limit", "5", "--db", "x.duckdb"]
    )
    assert custom_args.limit == 5
    assert custom_args.db == "x.duckdb"

    with pytest.raises(SystemExit):
        latency_parse_args([])
