"""Trace 保留清理（cleanup_traces 与命令行 cleanup）测试。

全部使用 tmp_path 里的临时 DuckDB，不读取或修改主库。覆盖：

1. 按天数清理（older_than_days）的时间边界与联动删除 span / llm_usage；
2. 保留最新 N 条（keep_latest）及时间相同按 trace_id 倒序的稳定顺序；
3. dry-run 只统计不删除；
4. 数据库 / trace_run 表不存在时不创建文件并返回 0；
5. 参数校验与事务回滚；
6. CLI cleanup 子命令、parse_args 与格式化输出。
"""

from __future__ import annotations

from datetime import datetime, timedelta
from typing import Any

import pytest

import app.observe.trace as trace_module
from app.data.db import connect
from app.observe.trace import (
    TraceSession,
    cleanup_traces,
    format_cleanup_result,
    load_trace,
    main as trace_main,
    parse_args as trace_parse_args,
    persist_trace,
)


def _add_trace(
    db_path,
    trace_id: str,
    started_at: datetime,
    *,
    spans: int = 1,
    usage: int = 1,
) -> None:
    """向临时库写入一条带可控开始时间的 Trace（含 span / usage）。"""
    session = TraceSession(
        trace_id=trace_id,
        thread_id=f"thread-{trace_id}",
        question=f"问题-{trace_id}",
    )
    session.started_at = started_at
    for index in range(spans):
        span_id = session.start_span(kind="node", name=f"node-{index}")
        session.end_span(span_id, status="ok")
    for index in range(usage):
        session.add_usage_event(
            {
                "usage_id": f"{trace_id}-usage-{index}",
                "model": "fake-model",
                "prompt_tokens": 1,
                "completion_tokens": 1,
                "total_tokens": 2,
            }
        )
    persist_trace(session, db_path=db_path)


def _scalar(db_path, sql: str, params: list[Any] | None = None) -> Any:
    """执行只读标量查询并返回第一列第一行。"""
    conn = connect(db_path)
    try:
        row = conn.execute(sql, params or []).fetchone()
        return row[0] if row else None
    finally:
        conn.close()


# ---------------------------------------------------------------------------
# 清理规则
# ---------------------------------------------------------------------------

def test_cleanup_older_than_days_deletes_old_run_spans_and_usage(tmp_path):
    """按天数清理：删除早于截止时间的 run 及其 span / usage，保留其他记录。"""
    db_path = tmp_path / "cleanup_old.duckdb"
    now = datetime(2026, 12, 26, 12, 0, 0)
    _add_trace(db_path, "trace-old", now - timedelta(days=31), spans=2, usage=1)
    _add_trace(db_path, "trace-boundary", now - timedelta(days=30), spans=1, usage=1)
    _add_trace(db_path, "trace-recent", now - timedelta(days=29), spans=1, usage=1)

    result = cleanup_traces(
        older_than_days=30,
        db_path=db_path,
        now=now,
    )

    assert result == {
        "dry_run": False,
        "older_than_days": 30,
        "keep_latest": None,
        "matched_runs": 1,
        "matched_spans": 2,
        "matched_usage": 1,
        "deleted_runs": 1,
        "deleted_spans": 2,
        "deleted_usage": 1,
    }
    assert load_trace("trace-old", db_path=db_path) is None
    # 恰好等于截止时间的记录按严格“早于”保留。
    assert load_trace("trace-boundary", db_path=db_path) is not None
    assert load_trace("trace-recent", db_path=db_path) is not None
    assert _scalar(
        db_path,
        "SELECT count(*) FROM logs.trace_span WHERE trace_id = ?",
        ["trace-old"],
    ) == 0
    assert _scalar(
        db_path,
        "SELECT count(*) FROM logs.llm_usage WHERE trace_id = ?",
        ["trace-old"],
    ) == 0
    # 其他 trace 的明细不受影响。
    assert _scalar(
        db_path,
        "SELECT count(*) FROM logs.trace_run",
    ) == 2
    assert _scalar(
        db_path,
        "SELECT count(*) FROM logs.trace_span WHERE trace_id = ?",
        ["trace-recent"],
    ) == 1
    assert _scalar(
        db_path,
        "SELECT count(*) FROM logs.llm_usage WHERE trace_id = ?",
        ["trace-boundary"],
    ) == 1
    assert "清理完成" in format_cleanup_result(result)


def test_cleanup_keep_latest_keeps_newest_and_uses_trace_id_tiebreak(tmp_path):
    """keep_latest 保留最新 N 条；时间相同时按 trace_id 降序取最新。"""
    db_path = tmp_path / "cleanup_latest.duckdb"
    base = datetime(2026, 12, 26, 10, 0, 0)
    _add_trace(db_path, "trace-a", base - timedelta(hours=2))
    _add_trace(db_path, "trace-b", base - timedelta(hours=1))
    _add_trace(db_path, "trace-c", base)

    result = cleanup_traces(keep_latest=2, db_path=db_path)

    assert result["matched_runs"] == 1
    assert result["deleted_runs"] == 1
    assert load_trace("trace-a", db_path=db_path) is None
    assert load_trace("trace-b", db_path=db_path) is not None
    assert load_trace("trace-c", db_path=db_path) is not None

    tie_db = tmp_path / "cleanup_tie.duckdb"
    same_time = datetime(2026, 12, 26, 9, 0, 0)
    _add_trace(tie_db, "trace-x", same_time)
    _add_trace(tie_db, "trace-y", same_time)
    tie_result = cleanup_traces(keep_latest=1, db_path=tie_db)
    assert tie_result["deleted_runs"] == 1
    assert load_trace("trace-x", db_path=tie_db) is None
    assert load_trace("trace-y", db_path=tie_db) is not None


def test_cleanup_dry_run_counts_without_deleting(tmp_path):
    """dry_run 只返回匹配数量，不修改任何记录。"""
    db_path = tmp_path / "cleanup_dry.duckdb"
    now = datetime(2026, 12, 26, 12, 0, 0)
    _add_trace(db_path, "trace-old", now - timedelta(days=40), spans=2, usage=1)
    _add_trace(db_path, "trace-new", now - timedelta(days=1))

    result = cleanup_traces(
        older_than_days=30,
        dry_run=True,
        db_path=db_path,
        now=now,
    )

    assert result["dry_run"] is True
    assert result["matched_runs"] == 1
    assert result["matched_spans"] == 2
    assert result["matched_usage"] == 1
    assert result["deleted_runs"] == 0
    assert result["deleted_spans"] == 0
    assert result["deleted_usage"] == 0
    assert load_trace("trace-old", db_path=db_path) is not None
    assert _scalar(db_path, "SELECT count(*) FROM logs.trace_run") == 2
    assert "dry-run" in format_cleanup_result(result)


def test_cleanup_missing_db_or_table_returns_zero_without_creating_file(
    tmp_path,
):
    """数据库文件或 trace_run 表不存在时返回 0 结果，不创建新文件。"""
    missing = tmp_path / "missing.duckdb"
    result = cleanup_traces(older_than_days=30, db_path=missing)
    assert result["matched_runs"] == 0
    assert result["deleted_runs"] == 0
    assert not missing.exists()

    empty_db = tmp_path / "no_trace_table.duckdb"
    conn = connect(empty_db)
    try:
        conn.execute("CREATE TABLE dummy (id INTEGER)")
    finally:
        conn.close()
    result2 = cleanup_traces(keep_latest=1, db_path=empty_db)
    assert result2["matched_runs"] == 0
    assert result2["deleted_runs"] == 0
    assert _scalar(empty_db, "SELECT count(*) FROM dummy") == 0
    assert format_cleanup_result(result2) == "没有匹配的 Trace 记录。"


@pytest.mark.parametrize(
    "kwargs",
    [
        {"older_than_days": 30, "keep_latest": 10},
        {},
        {"older_than_days": 0},
        {"older_than_days": -5},
        {"older_than_days": True},
        {"older_than_days": "30"},
        {"keep_latest": 0},
        {"keep_latest": -1},
        {"keep_latest": False},
        {"keep_latest": "10"},
        {"older_than_days": 30, "now": "2026-12-26"},
    ],
)
def test_cleanup_validates_arguments(tmp_path, kwargs):
    """条件互斥/必填、正整数与 now 类型校验失败时抛 ValueError。"""
    with pytest.raises(ValueError):
        cleanup_traces(db_path=tmp_path / "x.duckdb", **kwargs)


def test_cleanup_rolls_back_when_delete_fails(tmp_path, monkeypatch):
    """删除中途异常时回滚事务，原 run / span / usage 均保持不变。"""
    db_path = tmp_path / "cleanup_rollback.duckdb"
    now = datetime(2026, 12, 26, 12, 0, 0)
    _add_trace(db_path, "trace-old", now - timedelta(days=40), spans=1, usage=1)

    class _FailOnRunDeleteConnection:
        def __init__(self, inner):
            self._inner = inner
            self.rollback_called = False

        def execute(self, sql: str, params=None):
            if "DELETE FROM logs.trace_run" in sql:
                raise RuntimeError("模拟删除 trace_run 失败")
            if "ROLLBACK" in sql:
                self.rollback_called = True
            return self._inner.execute(sql, params or [])

        def close(self):
            self._inner.close()

    real_conn = connect(db_path)
    wrapper = _FailOnRunDeleteConnection(real_conn)
    original_connect = trace_module._connect_existing_trace_db
    monkeypatch.setattr(
        trace_module,
        "_connect_existing_trace_db",
        lambda db_path=None: wrapper,
    )

    with pytest.raises(RuntimeError, match="模拟删除 trace_run 失败"):
        cleanup_traces(older_than_days=30, db_path=db_path, now=now)

    assert wrapper.rollback_called is True
    # 恢复连接助手后再做只读校验（load_trace 内部也复用该助手）。
    monkeypatch.setattr(
        trace_module,
        "_connect_existing_trace_db",
        original_connect,
    )
    # 事务回滚后数据保持完整。
    assert _scalar(db_path, "SELECT count(*) FROM logs.trace_run") == 1
    assert _scalar(db_path, "SELECT count(*) FROM logs.trace_span") == 1
    assert _scalar(db_path, "SELECT count(*) FROM logs.llm_usage") == 1
    assert load_trace("trace-old", db_path=db_path) is not None


# ---------------------------------------------------------------------------
# 命令行
# ---------------------------------------------------------------------------

def test_cli_cleanup_dry_run_and_execute(tmp_path, capsys):
    """CLI cleanup 支持 dry-run 与真实删除，并打印中文摘要。"""
    db_path = tmp_path / "cli_cleanup.duckdb"
    now = datetime.now()
    _add_trace(db_path, "trace-old", now - timedelta(days=40), spans=2, usage=1)
    _add_trace(db_path, "trace-new", now - timedelta(days=1))

    dry_code = trace_main(
        [
            "cleanup",
            "--older-than-days",
            "30",
            "--dry-run",
            "--db",
            str(db_path),
        ]
    )
    dry_output = capsys.readouterr().out
    assert dry_code == 0
    assert "dry-run" in dry_output
    assert "匹配 Trace 1 条" in dry_output
    assert load_trace("trace-old", db_path=db_path) is not None

    real_code = trace_main(
        ["cleanup", "--older-than-days", "30", "--db", str(db_path)]
    )
    real_output = capsys.readouterr().out
    assert real_code == 0
    assert "清理完成：删除 Trace 1 条" in real_output
    assert load_trace("trace-old", db_path=db_path) is None
    assert load_trace("trace-new", db_path=db_path) is not None

    keep_code = trace_main(
        ["cleanup", "--keep-latest", "1", "--dry-run", "--db", str(db_path)]
    )
    keep_output = capsys.readouterr().out
    assert keep_code == 0
    assert "匹配 Trace 0 条" in keep_output or "没有匹配" in keep_output


def test_cli_cleanup_invalid_value_returns_2(tmp_path, capsys):
    """参数值非正整数时返回退出码 2 并输出中文错误。"""
    db_path = tmp_path / "cli_invalid.duckdb"
    code = trace_main(
        ["cleanup", "--older-than-days", "0", "--db", str(db_path)]
    )
    captured = capsys.readouterr()
    assert code == 2
    assert "参数错误" in captured.err


def test_cli_cleanup_execution_error_returns_1(tmp_path, monkeypatch, capsys):
    """清理执行异常返回退出码 1。"""
    def fail_cleanup(**kwargs):
        raise RuntimeError("磁盘只读")

    monkeypatch.setattr(trace_module, "cleanup_traces", fail_cleanup)
    code = trace_main(["cleanup", "--older-than-days", "30"])
    captured = capsys.readouterr()
    assert code == 1
    assert "清理 Trace 失败" in captured.err


def test_parse_args_cleanup_subcommand_and_mutually_exclusive():
    """cleanup 子命令解析字段；互斥参数冲突或缺失时 argparse 退出。"""
    parsed = trace_parse_args(["cleanup", "--older-than-days", "30"])
    assert parsed.command == "cleanup"
    assert parsed.older_than_days == 30
    assert parsed.keep_latest is None
    assert parsed.dry_run is False
    assert parsed.db is None

    parsed_keep = trace_parse_args(
        ["cleanup", "--keep-latest", "5", "--dry-run", "--db", "tmp.duckdb"]
    )
    assert parsed_keep.keep_latest == 5
    assert parsed_keep.older_than_days is None
    assert parsed_keep.dry_run is True
    assert parsed_keep.db == "tmp.duckdb"

    with pytest.raises(SystemExit):
        trace_parse_args(
            ["cleanup", "--older-than-days", "30", "--keep-latest", "5"]
        )
    with pytest.raises(SystemExit):
        trace_parse_args(["cleanup"])
