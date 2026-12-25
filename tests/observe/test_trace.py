"""Trace 记录与工具审计持久化测试。

测试目标：
1. 建表：init_schema / ensure_trace_schema 创建 logs.trace_run 与
   logs.trace_span，reset_schema 保留 Trace 表与历史记录；
2. TraceSession / trace_node：节点 span 的输入输出摘要、耗时、异常状态；
3. 工具守卫集成：tool_guard 在 Trace 会话中记录 tool span，父 span 指向
   所属节点，覆盖 ok / invalid_arguments / timeout / error 四种状态；
4. 图集成：build_graph(trace_enabled=True) 记录完整节点链路、工具 span、
   重试链路、节点/图异常；默认关闭时不写库；
5. 持久化与查询：persist_trace、load_trace、list_recent_traces 的字段、
   排序、限额、旧库补建与容错（持久化失败不影响主流程）；
6. 命令行：list / show 与参数解析。

全部使用 tmp_path 创建临时 DuckDB，不读取也不修改主库。
"""

from __future__ import annotations

import json
import logging
import re
import time
from collections.abc import Mapping
from typing import Any

import pytest

import app.agent.graph as graph_module
from app.agent.graph import build_graph
from app.data.db import (
    connect,
    ensure_trace_schema,
    init_schema,
    reset_schema,
)
from app.observe import trace as trace_module
from app.observe.trace import (
    DEFAULT_LIST_LIMIT,
    MAX_TRACE_TEXT_LENGTH,
    TracedGraph,
    TraceSession,
    format_trace_detail,
    format_trace_list,
    load_trace,
    list_recent_traces,
    main as trace_main,
    new_trace_id,
    parse_args as trace_parse_args,
    persist_trace,
    record_tool_span,
    trace_node,
    trace_session,
)
from app.tools.guard import tool_guard


TRACE_ID_PATTERN = re.compile(r"\d{8}_\d{6}_[0-9a-f]{8}")


# ---------------------------------------------------------------------------
# 测试辅助
# ---------------------------------------------------------------------------


@pytest.fixture
def trace_db_path(tmp_path):
    """创建已初始化全部表（含 Trace 表）的临时 DuckDB 文件路径。"""
    path = tmp_path / "trace.duckdb"
    conn = connect(path)
    try:
        init_schema(conn)
    finally:
        conn.close()
    return path


class _FakeInvokeGraph:
    """模拟已编译图：记录 invoke 参数，返回预置结果或抛出预置异常。"""

    def __init__(
        self,
        *,
        result: dict[str, Any] | None = None,
        error: BaseException | None = None,
    ) -> None:
        self.result = (
            result
            if result is not None
            else {
                "answer": "ok",
                "intent": "fact",
                "verify_passed": True,
                "retry_count": 0,
                "question": "测试问题",
            }
        )
        self.error = error
        self.calls: list[dict[str, Any]] = []

    def invoke(
        self,
        payload: Any,
        config: Any = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """记录调用参数并返回预置结果 / 抛出预置异常。"""
        self.calls.append(
            {"payload": payload, "config": config, "kwargs": kwargs}
        )
        if self.error is not None:
            raise self.error
        result = dict(self.result)
        if isinstance(payload, Mapping) and "trace_id" in payload:
            # 模拟 LangGraph：输入里的 trace_id 会出现在最终状态中。
            result.setdefault("trace_id", payload["trace_id"])
        return result

    def get_state(self, config: Any) -> dict[str, Any]:
        """用于验证 TracedGraph 的属性透传。"""
        return {"echo_config": config}

    @property
    def checkpointer(self) -> str:
        """用于验证 TracedGraph 的属性透传。"""
        return "fake-checkpointer"


def _install_fake_graph_nodes(
    monkeypatch,
    *,
    verify_node=None,
) -> None:
    """把图模块的节点替换为确定性假节点，避免真实 LLM / 检索 / 工具。

    其中假 ``act`` 节点调用一个带 ``tool_guard`` 的本地工具，用于验证
    节点 span 与 tool span 的父子关联；真实 ``verify_node``（未传入
    verify_node 时）对 ``"mock answer"`` 会校验通过。
    """
    monkeypatch.setattr(graph_module, "router", lambda state: {"intent": "fact"})
    monkeypatch.setattr(
        graph_module,
        "plan_node",
        lambda state: {
            "plan": [
                {
                    "step": "retrieve",
                    "tool": "search_disclosures",
                    "reason": "检索",
                },
                {
                    "step": "act",
                    "tool": "get_financials",
                    "reason": "财务",
                },
                {
                    "step": "compose",
                    "tool": None,
                    "reason": "生成",
                },
            ]
        },
    )
    monkeypatch.setattr(graph_module, "parse_params", lambda state: {})

    def fake_retrieve(state):
        return {
            "docs": [
                {
                    "doc_id": "mock-001",
                    "page": 1,
                    "text": "mock 公告片段",
                    "score": 0.9,
                }
            ],
            "citations": [{"doc_id": "mock-001", "page": 1}],
        }

    monkeypatch.setattr(graph_module, "retrieve_node", fake_retrieve)

    @tool_guard(timeout_seconds=5.0)
    def trace_probe_tool(code: str = "601088") -> str:
        """Trace 测试用的本地工具：返回简单字符串，不访问外部服务。"""
        return f"ok:{code}"

    def fake_act(state):
        return {
            "tool_results": [
                {
                    "tool": "trace_probe_tool",
                    "result": trace_probe_tool(code="601088"),
                }
            ]
        }

    monkeypatch.setattr(graph_module, "act_node", fake_act)
    monkeypatch.setattr(
        graph_module,
        "answer_node",
        lambda state: {"answer": "mock answer"},
    )
    if verify_node is not None:
        monkeypatch.setattr(graph_module, "verify_node", verify_node)


# ---------------------------------------------------------------------------
# 表结构
# ---------------------------------------------------------------------------


def test_init_schema_creates_trace_tables(tmp_path):
    """init_schema 创建 logs.trace_run 与 logs.trace_span 及预期字段。"""
    conn = connect(tmp_path / "schema.duckdb")
    try:
        init_schema(conn)
        columns = {
            table: {
                row[0]
                for row in conn.execute(
                    "SELECT column_name "
                    "FROM information_schema.columns "
                    "WHERE table_schema = 'logs' AND table_name = ?",
                    [table],
                ).fetchall()
            }
            for table in ("trace_run", "trace_span")
        }
    finally:
        conn.close()

    assert {
        "trace_id",
        "thread_id",
        "question",
        "status",
        "intent",
        "verify_passed",
        "retry_count",
        "duration_ms",
        "error_type",
        "error_message",
        "started_at",
        "finished_at",
        "created_at",
    } <= columns["trace_run"]
    assert {
        "span_id",
        "trace_id",
        "seq",
        "parent_span_id",
        "kind",
        "name",
        "status",
        "started_at",
        "finished_at",
        "duration_ms",
        "input_summary",
        "output_summary",
        "error_type",
        "error_message",
        "created_at",
    } <= columns["trace_span"]


def test_ensure_trace_schema_creates_only_logs_tables_on_fresh_db(tmp_path):
    """ensure_trace_schema 可在只有 logs 表的旧库上补建 Trace 表。"""
    db_path = tmp_path / "logs_only.duckdb"
    conn = connect(db_path)
    try:
        ensure_trace_schema(conn)
        ensure_trace_schema(conn)  # 幂等
        log_tables = {
            row[0]
            for row in conn.execute(
                "SELECT table_name FROM information_schema.tables "
                "WHERE table_schema = 'logs'"
            ).fetchall()
        }
        main_tables = {
            row[0] for row in conn.execute("SHOW TABLES").fetchall()
        }
    finally:
        conn.close()

    assert {"trace_run", "trace_span"} <= log_tables
    assert "stock" not in main_tables


def test_reset_schema_preserves_trace_tables_and_rows(trace_db_path):
    """reset_schema 只重建业务表，logs 中的 Trace 记录保留。"""
    with trace_session(
        trace_id="keep-trace",
        question="保留问题",
        db_path=trace_db_path,
    ) as session:
        span_id = session.start_span(kind="node", name="router")
        session.end_span(span_id)

    conn = connect(trace_db_path)
    try:
        reset_schema(conn)
        assert conn.execute("SELECT count(*) FROM logs.trace_run").fetchone()[0] == 1
        assert conn.execute("SELECT count(*) FROM logs.trace_span").fetchone()[0] == 1
        log_tables = {
            row[0]
            for row in conn.execute(
                "SELECT table_name FROM information_schema.tables "
                "WHERE table_schema = 'logs'"
            ).fetchall()
        }
        assert {"trace_run", "trace_span"} <= log_tables
        assert conn.execute("SELECT count(*) FROM stock").fetchone()[0] == 0
    finally:
        conn.close()


# ---------------------------------------------------------------------------
# trace_id 与 TraceSession
# ---------------------------------------------------------------------------


def test_new_trace_id_format_and_uniqueness():
    """trace_id 为时间前缀 + 8 位随机十六进制，短时间内不重复。"""
    ids = {new_trace_id() for _ in range(20)}
    assert len(ids) == 20
    assert all(TRACE_ID_PATTERN.fullmatch(item) for item in ids)


def test_trace_session_generates_id_and_persists_on_exit(tmp_path):
    """trace_session 自动生成 trace_id，正常退出时持久化 run 与 span。"""
    db_path = tmp_path / "session.duckdb"
    with trace_session(question="自动 ID 问题", db_path=db_path) as session:
        trace_id = session.trace_id
        span_id = session.start_span(
            kind="node",
            name="router",
            input_summary={"question": "自动 ID 问题"},
        )
        session.end_span(
            span_id,
            status="ok",
            output_summary={"intent": "fact"},
        )
        session.record_result(
            {"intent": "fact", "verify_passed": True, "retry_count": 0}
        )

    assert TRACE_ID_PATTERN.fullmatch(trace_id)
    loaded = load_trace(trace_id, db_path=db_path)
    assert loaded is not None
    run = loaded["run"]
    assert run["trace_id"] == trace_id
    assert run["thread_id"] is None
    assert run["question"] == "自动 ID 问题"
    assert run["status"] == "ok"
    assert run["intent"] == "fact"
    assert run["verify_passed"] is True
    assert run["retry_count"] == 0
    assert run["duration_ms"] >= 0
    assert run["error_type"] is None
    assert run["error_message"] is None
    assert run["started_at"] is not None
    assert run["finished_at"] is not None

    spans = loaded["spans"]
    assert len(spans) == 1
    span = spans[0]
    assert span["trace_id"] == trace_id
    assert span["seq"] == 1
    assert span["kind"] == "node"
    assert span["name"] == "router"
    assert span["status"] == "ok"
    assert span["parent_span_id"] is None
    assert span["duration_ms"] >= 0
    assert span["input_summary"] == {"question": "自动 ID 问题"}
    assert span["output_summary"] == {"intent": "fact"}


def test_trace_session_rejects_invalid_trace_id(tmp_path):
    """显式 trace_id 为空白字符串时抛 ValueError。"""
    with pytest.raises(ValueError, match="trace_id"):
        with trace_session(
            trace_id="   ",
            db_path=tmp_path / "invalid.duckdb",
        ):
            pass


def test_trace_session_marks_error_when_exception_escapes(tmp_path):
    """上下文内异常退出时，run 与未结束 span 都记录 error 与异常信息。"""
    db_path = tmp_path / "ctx_err.duckdb"
    with pytest.raises(ValueError, match="上下文异常"):
        with trace_session(
            trace_id="ctx-err",
            question="异常问题",
            db_path=db_path,
        ) as session:
            session.start_span(kind="node", name="act")
            raise ValueError("上下文异常")

    loaded = load_trace("ctx-err", db_path=db_path)
    run = loaded["run"]
    assert run["status"] == "error"
    assert run["error_type"] == "ValueError"
    assert run["error_message"] == "上下文异常"

    span = loaded["spans"][0]
    assert span["name"] == "act"
    assert span["status"] == "error"
    assert span["error_type"] == "ValueError"
    assert span["error_message"] == "上下文异常"
    assert span["finished_at"] is not None
    assert span["duration_ms"] >= 0


def test_trace_session_truncates_long_question_and_error(tmp_path):
    """超长问题与错误信息按 MAX_TRACE_TEXT_LENGTH 截断并保留省略号。"""
    db_path = tmp_path / "long.duckdb"
    long_question = "问" * (MAX_TRACE_TEXT_LENGTH + 100)
    long_error = "错" * (MAX_TRACE_TEXT_LENGTH + 100)

    with pytest.raises(RuntimeError):
        with trace_session(
            trace_id="long-trace",
            question=long_question,
            db_path=db_path,
        ):
            raise RuntimeError(long_error)

    run = load_trace("long-trace", db_path=db_path)["run"]
    assert len(run["question"]) == MAX_TRACE_TEXT_LENGTH
    assert run["question"].endswith("...")
    assert len(run["error_message"]) == MAX_TRACE_TEXT_LENGTH
    assert run["error_message"].endswith("...")
    assert run["status"] == "error"


def test_persist_trace_creates_schema_on_fresh_db(tmp_path):
    """persist_trace 在只有空的 DuckDB 文件时也会补建 Trace 表并落库。"""
    db_path = tmp_path / "fresh.duckdb"
    session = TraceSession(
        trace_id="fresh-trace",
        thread_id="th-fresh",
        question="新库问题",
        db_path=db_path,
    )
    span_id = session.start_span(kind="node", name="plan")
    session.end_span(span_id, output_summary={"plan": []})

    persist_trace(session)

    assert db_path.is_file()
    loaded = load_trace("fresh-trace", db_path=db_path)
    assert loaded["run"]["trace_id"] == "fresh-trace"
    assert loaded["run"]["thread_id"] == "th-fresh"
    assert loaded["run"]["status"] == "ok"
    assert loaded["run"]["duration_ms"] >= 0
    span = loaded["spans"][0]
    assert span["name"] == "plan"
    assert span["input_summary"] is None
    assert span["output_summary"] == {"plan": []}

    # 直接检查原始列：摘要字段以 JSON 文本保存。
    conn = connect(db_path)
    try:
        raw = conn.execute(
            "SELECT input_summary, output_summary FROM logs.trace_span"
        ).fetchone()
    finally:
        conn.close()
    assert raw[0] is None
    assert json.loads(raw[1]) == {"plan": []}


def test_persist_trace_keeps_unfinished_spans_closed(tmp_path):
    """手动 start_span 后未 end_span 时，finish 会把 span 关闭为 ok。"""
    db_path = tmp_path / "open_span.duckdb"
    session = TraceSession(trace_id="open-span", db_path=db_path)
    session.start_span(kind="node", name="retrieve")

    persist_trace(session)

    loaded = load_trace("open-span", db_path=db_path)
    span = loaded["spans"][0]
    assert span["status"] == "ok"
    assert span["finished_at"] is not None
    assert span["duration_ms"] >= 0
    assert loaded["run"]["status"] == "ok"


def test_summary_over_limit_is_stored_as_valid_truncated_json(tmp_path):
    """摘要 JSON 超长时保存为带 truncated/preview 的合法 JSON 对象。"""
    db_path = tmp_path / "big_summary.duckdb"
    session = TraceSession(trace_id="big-summary", db_path=db_path)
    big_value = [
        ["长" * 500 for _ in range(10)]
        for _ in range(10)
    ]
    span_id = session.start_span(
        kind="node",
        name="retrieve",
        input_summary=big_value,
    )
    session.end_span(span_id)

    persist_trace(session)

    summary = load_trace("big-summary", db_path=db_path)["spans"][0][
        "input_summary"
    ]
    assert summary["truncated"] is True
    assert isinstance(summary["preview"], str)
    assert len(summary["preview"]) > 0


# ---------------------------------------------------------------------------
# trace_node
# ---------------------------------------------------------------------------


def test_trace_node_without_session_calls_function_directly():
    """没有 Trace 会话时 trace_node 是透明包装，不记录也不改变返回值。"""
    calls: list[Any] = []

    def node(state):
        calls.append(state)
        return {"intent": "fact"}

    wrapped = trace_node("router", node)
    payload = {"question": "普通调用"}
    assert wrapped(payload) == {"intent": "fact"}
    assert calls == [payload]


def test_trace_node_records_summary_and_error_span(tmp_path):
    """trace_node 记录输入状态摘要、输出摘要与节点异常。"""
    db_path = tmp_path / "node_spans.duckdb"

    def ok_node(state):
        return {"intent": "fact", "usage": {"total_tokens": 12}}

    with trace_session(trace_id="node-ok", db_path=db_path):
        wrapped_ok = trace_node("router", ok_node)
        assert wrapped_ok(
            {
                "question": "茅台 ROE",
                "docs": [{"text": "x"}],
            }
        )["intent"] == "fact"

    loaded_ok = load_trace("node-ok", db_path=db_path)
    span = loaded_ok["spans"][0]
    assert span["kind"] == "node"
    assert span["name"] == "router"
    assert span["status"] == "ok"
    assert span["input_summary"]["question"] == "茅台 ROE"
    assert span["input_summary"]["docs_count"] == 1
    assert span["output_summary"]["intent"] == "fact"
    assert span["output_summary"]["usage"] == {"total_tokens": 12}

    def failing_node(state):
        raise RuntimeError("节点炸了")

    with pytest.raises(RuntimeError, match="节点炸了"):
        with trace_session(trace_id="node-err", db_path=db_path):
            wrapped_fail = trace_node("act", failing_node)
            wrapped_fail({"question": "失败问题"})

    loaded_err = load_trace("node-err", db_path=db_path)
    run = loaded_err["run"]
    assert run["status"] == "error"
    assert run["error_type"] == "RuntimeError"
    assert run["error_message"] == "节点炸了"
    err_span = loaded_err["spans"][0]
    assert err_span["name"] == "act"
    assert err_span["status"] == "error"
    assert err_span["error_type"] == "RuntimeError"
    assert err_span["error_message"] == "节点炸了"


# ---------------------------------------------------------------------------
# 工具守卫集成
# ---------------------------------------------------------------------------


def test_record_tool_span_without_session_returns_none():
    """没有 Trace 会话时 record_tool_span 为空操作并返回 None。"""
    assert (
        record_tool_span(
            tool="get_financials",
            status="ok",
            duration_ms=1.5,
            arguments={"code": "601088"},
            timeout_seconds=10.0,
        )
        is None
    )


def test_tool_guard_without_trace_session_still_returns_result():
    """未开启 Trace 时工具守卫行为不变，仍正常返回结果。"""

    @tool_guard(timeout_seconds=1.0)
    def plain_tool(value: int) -> int:
        return value * 2

    assert plain_tool(value=3) == 6


def test_tool_guard_records_tool_span_under_current_node(tmp_path):
    """tool_guard 记录的 tool span 挂在当前节点 span 下，并保存脱敏参数。"""
    db_path = tmp_path / "tool_ok.duckdb"

    @tool_guard(timeout_seconds=5.0)
    def sample_tool(code: str, count: int = 1) -> dict[str, Any]:
        return {"code": code, "count": count}

    def act_like(state):
        return {
            "tool_results": [
                sample_tool(code="601088", count=2),
            ]
        }

    wrapped = trace_node("act", act_like)
    with trace_session(trace_id="tool-ok", db_path=db_path):
        wrapped({"question": "工具调用"})

    loaded = load_trace("tool-ok", db_path=db_path)
    spans = loaded["spans"]
    assert [span["kind"] for span in spans] == ["node", "tool"]
    node_span, tool_span = spans

    assert tool_span["name"] == "sample_tool"
    assert tool_span["parent_span_id"] == node_span["span_id"]
    assert tool_span["status"] == "ok"
    assert tool_span["duration_ms"] >= 0
    assert tool_span["error_type"] is None
    assert tool_span["input_summary"]["arguments"] == {
        "code": "601088",
        "count": 2,
    }
    assert tool_span["input_summary"]["timeout_seconds"] == 5.0
    assert tool_span["seq"] > node_span["seq"]


def test_tool_guard_records_all_error_statuses(tmp_path):
    """工具守卫把 timeout / invalid_arguments / error 状态写入 tool span。"""
    db_path = tmp_path / "tool_statuses.duckdb"

    @tool_guard(timeout_seconds=0.02)
    def slow_tool(seconds: float = 1.0) -> str:
        time.sleep(seconds)
        return "done"

    @tool_guard(timeout_seconds=1.0)
    def picky_tool(value: int) -> int:
        if value < 0:
            raise ValueError("value 不能为负")
        if value == 0:
            raise RuntimeError("运行期失败")
        return value

    def node(state):
        calls = [
            lambda: slow_tool(seconds=0.2),
            lambda: picky_tool(value=-1),
            lambda: picky_tool(value=0),
            lambda: picky_tool(),
        ]
        for call in calls:
            try:
                call()
            except Exception:
                pass
        return {"answer": "done"}

    wrapped = trace_node("act", node)
    with trace_session(trace_id="tool-statuses", db_path=db_path):
        wrapped({"question": "工具失败状态"})

    loaded = load_trace("tool-statuses", db_path=db_path)
    tool_spans = [
        span for span in loaded["spans"] if span["kind"] == "tool"
    ]
    assert [span["name"] for span in tool_spans] == [
        "slow_tool",
        "picky_tool",
        "picky_tool",
        "picky_tool",
    ]
    assert [span["status"] for span in tool_spans] == [
        "timeout",
        "invalid_arguments",
        "error",
        "invalid_arguments",
    ]
    assert [span["error_type"] for span in tool_spans] == [
        "ToolTimeoutError",
        "ValueError",
        "RuntimeError",
        "ValueError",
    ]
    assert tool_spans[0]["error_message"].startswith("工具执行超时")
    assert tool_spans[1]["error_message"] == "value 不能为负"
    assert tool_spans[2]["error_message"] == "运行期失败"
    assert tool_spans[3]["error_message"].startswith("工具参数不合法")


# ---------------------------------------------------------------------------
# TracedGraph 单元测试
# ---------------------------------------------------------------------------


def test_traced_graph_invokes_and_persists_explicit_trace_id(tmp_path):
    """TracedGraph 注入 trace_id、记录 run，并透传 get_state/checkpointer。"""
    db_path = tmp_path / "traced_graph.duckdb"
    fake = _FakeInvokeGraph(
        result={
            "answer": "ok",
            "intent": "fact",
            "verify_passed": True,
            "retry_count": 1,
            "question": "测试问题",
        }
    )
    graph = TracedGraph(fake, trace_db_path=db_path)

    result = graph.invoke(
        {"question": "测试问题", "trace_id": "custom-trace-001"},
        config={"configurable": {"thread_id": "th-1"}},
    )

    assert result["trace_id"] == "custom-trace-001"
    assert fake.calls[0]["payload"] == {
        "question": "测试问题",
        "trace_id": "custom-trace-001",
    }
    assert fake.calls[0]["config"] == {"configurable": {"thread_id": "th-1"}}

    loaded = load_trace("custom-trace-001", db_path=db_path)
    assert loaded is not None
    run = loaded["run"]
    assert run["trace_id"] == "custom-trace-001"
    assert run["thread_id"] == "th-1"
    assert run["question"] == "测试问题"
    assert run["status"] == "ok"
    assert run["intent"] == "fact"
    assert run["verify_passed"] is True
    assert run["retry_count"] == 1
    assert run["duration_ms"] >= 0
    assert run["error_type"] is None
    assert run["error_message"] is None
    assert loaded["spans"] == []

    # 非 invoke 属性透传到底层图对象。
    assert graph.get_state({"configurable": {"thread_id": "th-1"}}) == {
        "echo_config": {"configurable": {"thread_id": "th-1"}}
    }
    assert graph.checkpointer == "fake-checkpointer"
    assert graph.graph is fake


def test_traced_graph_generates_trace_id_when_absent(tmp_path):
    """输入未带 trace_id 时生成新 ID，并写回输入与结果状态。"""
    db_path = tmp_path / "generated.duckdb"
    fake = _FakeInvokeGraph(
        result={
            "answer": "ok",
            "question": "自动 ID",
            "verify_passed": True,
            "retry_count": 0,
        }
    )
    graph = TracedGraph(fake, trace_db_path=db_path)

    result = graph.invoke(
        {"question": "自动 ID"},
        config={"configurable": {"thread_id": "th-gen"}},
    )

    trace_id = result["trace_id"]
    assert TRACE_ID_PATTERN.fullmatch(trace_id)
    assert fake.calls[0]["payload"]["trace_id"] == trace_id
    run = load_trace(trace_id, db_path=db_path)["run"]
    assert run["trace_id"] == trace_id
    assert run["intent"] is None
    assert run["status"] == "ok"


def test_traced_graph_records_error_and_reraises(tmp_path):
    """底层图抛异常时原始异常继续抛出，run 记录 error 与异常信息。"""
    db_path = tmp_path / "traced_error.duckdb"
    fake = _FakeInvokeGraph(error=RuntimeError("模型超时"))
    graph = TracedGraph(fake, trace_db_path=db_path)

    with pytest.raises(RuntimeError, match="模型超时"):
        graph.invoke(
            {"question": "失败问题", "trace_id": "err-trace"},
            config={"configurable": {"thread_id": "th-err"}},
        )

    loaded = load_trace("err-trace", db_path=db_path)
    run = loaded["run"]
    assert run["status"] == "error"
    assert run["error_type"] == "RuntimeError"
    assert run["error_message"] == "模型超时"
    assert run["finished_at"] is not None


def test_traced_graph_survives_trace_persistence_failure(
    monkeypatch,
    tmp_path,
    caplog,
):
    """Trace 持久化失败只记 warning，不影响图返回结果。"""
    def broken_persist(session, *, db_path=None):
        raise RuntimeError("写库失败")

    monkeypatch.setattr(trace_module, "persist_trace", broken_persist)
    fake = _FakeInvokeGraph(
        result={
            "answer": "ok",
            "question": "持久化失败",
            "verify_passed": True,
            "retry_count": 0,
        }
    )
    graph = TracedGraph(fake, trace_db_path=tmp_path / "broken.duckdb")

    with caplog.at_level(logging.WARNING, logger=trace_module.__name__):
        result = graph.invoke(
            {"question": "持久化失败"},
            config={"configurable": {"thread_id": "th-broken"}},
        )

    assert result["answer"] == "ok"
    assert "Trace 持久化失败" in caplog.text


# ---------------------------------------------------------------------------
# 图集成
# ---------------------------------------------------------------------------


def test_build_graph_trace_disabled_by_default_does_not_write_db(
    monkeypatch,
    tmp_path,
):
    """默认 build_graph 不开启 Trace，不写库也不向状态注入 trace_id。"""
    db_path = tmp_path / "should_not_exist.duckdb"
    _install_fake_graph_nodes(monkeypatch)

    graph = build_graph(trace_db_path=db_path)

    assert not isinstance(graph, TracedGraph)
    result = graph.invoke(
        {"question": "关闭 Trace"},
        config={"configurable": {"thread_id": "no-trace-thread"}},
    )
    assert "trace_id" not in result
    assert not db_path.exists()


def test_build_graph_with_trace_enabled_records_full_chain(
    monkeypatch,
    tmp_path,
):
    """开启 Trace 后一次完整调用记录所有节点 span、tool span 与 run 摘要。"""
    db_path = tmp_path / "graph_trace.duckdb"
    _install_fake_graph_nodes(monkeypatch)

    graph = build_graph(trace_enabled=True, trace_db_path=db_path)
    assert isinstance(graph, TracedGraph)

    result = graph.invoke(
        {"question": "测试 Trace 链路"},
        config={"configurable": {"thread_id": "trace-thread-1"}},
    )

    trace_id = result["trace_id"]
    assert TRACE_ID_PATTERN.fullmatch(trace_id)
    assert result["verify_passed"] is True
    assert result["retry_count"] == 0

    loaded = load_trace(trace_id, db_path=db_path)
    assert loaded is not None
    run = loaded["run"]
    assert run["trace_id"] == trace_id
    assert run["thread_id"] == "trace-thread-1"
    assert run["question"] == "测试 Trace 链路"
    assert run["status"] == "ok"
    assert run["intent"] == "fact"
    assert run["verify_passed"] is True
    assert run["retry_count"] == 0
    assert run["duration_ms"] >= 0
    assert run["error_type"] is None

    spans = loaded["spans"]
    assert [span["seq"] for span in spans] == list(range(1, len(spans) + 1))

    node_spans = [span for span in spans if span["kind"] == "node"]
    assert [span["name"] for span in node_spans] == [
        "prepare_turn",
        "router",
        "plan",
        "parse_params",
        "retrieve",
        "act",
        "answer",
        "verify",
    ]
    assert all(span["status"] == "ok" for span in node_spans)
    assert all(span["parent_span_id"] is None for span in node_spans)
    assert all(span["input_summary"] is not None for span in node_spans)
    assert all(isinstance(span["output_summary"], dict) for span in node_spans)

    tool_spans = [span for span in spans if span["kind"] == "tool"]
    assert len(tool_spans) == 1
    tool_span = tool_spans[0]
    act_span = next(span for span in node_spans if span["name"] == "act")
    assert tool_span["name"] == "trace_probe_tool"
    assert tool_span["parent_span_id"] == act_span["span_id"]
    assert tool_span["status"] == "ok"
    assert tool_span["input_summary"]["arguments"] == {"code": "601088"}
    assert tool_span["input_summary"]["timeout_seconds"] == 5.0

    verify_span = next(span for span in node_spans if span["name"] == "verify")
    assert verify_span["input_summary"]["retry_count"] == 0
    assert verify_span["output_summary"]["verify_passed"] is True
    answer_span = next(span for span in node_spans if span["name"] == "answer")
    assert answer_span["output_summary"]["answer_preview"] == "mock answer"

    # 代理透传 get_state：checkpoint 中保留了 trace_id。
    snapshot = graph.get_state(
        {"configurable": {"thread_id": "trace-thread-1"}}
    )
    assert snapshot.values["trace_id"] == trace_id


def test_traced_graph_records_retry_chain(monkeypatch, tmp_path):
    """verify 首次失败后重试：完整记录 prepare_retry 与重复节点 span。"""
    db_path = tmp_path / "retry_trace.duckdb"
    verify_calls = {"count": 0}

    def fake_verify(state):
        verify_calls["count"] += 1
        if verify_calls["count"] == 1:
            return {
                "verify_passed": False,
                "verify_errors": ["数字不一致"],
                "retry_target": "act",
            }
        return {
            "verify_passed": True,
            "verify_errors": [],
            "retry_target": "",
        }

    _install_fake_graph_nodes(monkeypatch, verify_node=fake_verify)
    graph = build_graph(trace_enabled=True, trace_db_path=db_path)

    result = graph.invoke(
        {"question": "触发重试"},
        config={"configurable": {"thread_id": "retry-thread"}},
    )

    assert result["verify_passed"] is True
    assert result["retry_count"] == 1

    loaded = load_trace(result["trace_id"], db_path=db_path)
    run = loaded["run"]
    assert run["status"] == "ok"
    assert run["verify_passed"] is True
    assert run["retry_count"] == 1

    node_spans = [span for span in loaded["spans"] if span["kind"] == "node"]
    assert [span["name"] for span in node_spans] == [
        "prepare_turn",
        "router",
        "plan",
        "parse_params",
        "retrieve",
        "act",
        "answer",
        "verify",
        "prepare_retry",
        "act",
        "answer",
        "verify",
    ]
    verify_spans = [span for span in node_spans if span["name"] == "verify"]
    assert verify_spans[0]["status"] == "ok"
    assert verify_spans[0]["output_summary"]["verify_passed"] is False
    assert verify_spans[0]["output_summary"]["verify_errors"] == ["数字不一致"]
    assert verify_spans[1]["output_summary"]["verify_passed"] is True

    tool_spans = [span for span in loaded["spans"] if span["kind"] == "tool"]
    act_spans = [span for span in node_spans if span["name"] == "act"]
    assert len(tool_spans) == 2
    assert [span["parent_span_id"] for span in tool_spans] == [
        span["span_id"] for span in act_spans
    ]


def test_traced_graph_records_node_and_run_error(monkeypatch, tmp_path):
    """节点抛异常时原始异常传播，run 与失败节点 span 都记录 error。"""
    db_path = tmp_path / "graph_error.duckdb"
    _install_fake_graph_nodes(monkeypatch)

    def broken_router(state):
        raise RuntimeError("路由崩了")

    monkeypatch.setattr(graph_module, "router", broken_router)
    graph = build_graph(trace_enabled=True, trace_db_path=db_path)

    with pytest.raises(RuntimeError, match="路由崩了"):
        graph.invoke(
            {"question": "失败链路", "trace_id": "graph-err-trace"},
            config={"configurable": {"thread_id": "err-thread"}},
        )

    loaded = load_trace("graph-err-trace", db_path=db_path)
    run = loaded["run"]
    assert run["status"] == "error"
    assert run["error_type"] == "RuntimeError"
    assert run["error_message"] == "路由崩了"
    assert run["thread_id"] == "err-thread"

    spans = loaded["spans"]
    assert [span["name"] for span in spans] == ["prepare_turn", "router"]
    assert spans[0]["status"] == "ok"
    assert spans[1]["status"] == "error"
    assert spans[1]["error_type"] == "RuntimeError"
    assert spans[1]["error_message"] == "路由崩了"


# ---------------------------------------------------------------------------
# 查询与 CLI
# ---------------------------------------------------------------------------


def test_list_recent_traces_orders_by_started_at_desc_and_limits(trace_db_path):
    """list_recent_traces 返回最近的运行记录并按 limit 截断。"""
    for trace_id in ("t-1", "t-2", "t-3"):
        with trace_session(
            trace_id=trace_id,
            question=f"问题 {trace_id}",
            db_path=trace_db_path,
        ) as session:
            session.record_result(
                {"intent": "fact", "verify_passed": True, "retry_count": 0}
            )

    traces = list_recent_traces(db_path=trace_db_path)
    assert [item["trace_id"] for item in traces] == ["t-3", "t-2", "t-1"]
    assert "spans" not in traces[0]

    limited = list_recent_traces(2, db_path=trace_db_path)
    assert [item["trace_id"] for item in limited] == ["t-3", "t-2"]


def test_list_and_load_trace_return_empty_without_creating_db(tmp_path):
    """数据库文件不存在时查询返回空结果，且不创建空文件。"""
    missing = tmp_path / "missing.duckdb"
    assert list_recent_traces(db_path=missing) == []
    assert load_trace("none", db_path=missing) is None
    assert not missing.exists()


def test_load_trace_returns_none_when_trace_not_found(trace_db_path):
    """数据库存在但没有对应 trace_id 时返回 None。"""
    assert load_trace("not-exist", db_path=trace_db_path) is None


@pytest.mark.parametrize("limit", [0, -1, True, "1", 1.5])
def test_list_recent_traces_rejects_invalid_limit(tmp_path, limit):
    """limit 非正整数（含 bool）时抛 ValueError。"""
    with pytest.raises(ValueError, match="limit"):
        list_recent_traces(limit, db_path=tmp_path / "invalid.duckdb")


@pytest.mark.parametrize("trace_id", ["", "   "])
def test_load_trace_rejects_blank_trace_id(tmp_path, trace_id):
    """load_trace 的 trace_id 为空字符串时抛 ValueError。"""
    with pytest.raises(ValueError, match="trace_id"):
        load_trace(trace_id, db_path=tmp_path / "invalid.duckdb")


def _seed_cli_trace(db_path) -> None:
    """写入一条带节点 span 的成功 Trace，供 CLI 展示测试使用。"""
    with trace_session(
        trace_id="cli-trace-1",
        thread_id="th-cli",
        question="中国神华 2025 年 ROE 是多少？",
        db_path=db_path,
    ) as session:
        span_id = session.start_span(
            kind="node",
            name="router",
            input_summary={"question": "中国神华 2025 年 ROE 是多少？"},
        )
        session.end_span(
            span_id,
            status="ok",
            output_summary={"intent": "fact"},
        )
        session.record_result(
            {"intent": "fact", "verify_passed": True, "retry_count": 0}
        )


def test_cli_list_shows_trace_summary(trace_db_path, capsys):
    """trace list 打印最近记录的状态、耗时、会话与问题摘要。"""
    _seed_cli_trace(trace_db_path)

    exit_code = trace_main(["list", "--db", str(trace_db_path)])

    output = capsys.readouterr().out
    assert exit_code == 0
    assert "cli-trace-1" in output
    assert "status=ok" in output
    assert "thread=th-cli" in output
    assert "中国神华 2025 年 ROE 是多少？" in output


def test_cli_show_prints_run_and_spans(trace_db_path, capsys):
    """trace show 打印 run 摘要及 span 名称、状态与输入输出摘要。"""
    _seed_cli_trace(trace_db_path)

    exit_code = trace_main(["show", "cli-trace-1", "--db", str(trace_db_path)])

    output = capsys.readouterr().out
    assert exit_code == 0
    assert "Trace: cli-trace-1" in output
    assert "question: 中国神华 2025 年 ROE 是多少？" in output
    assert "[node] router" in output
    assert 'output: {"intent": "fact"}' in output


def test_cli_list_empty_and_show_missing(tmp_path, capsys):
    """无 Trace 记录时 list 返回 0；show 找不到时打印错误并返回 1。"""
    missing = tmp_path / "missing.duckdb"

    assert trace_main(["list", "--db", str(missing)]) == 0
    assert "暂无 Trace 记录" in capsys.readouterr().out

    assert trace_main(["show", "nope", "--db", str(missing)]) == 1
    assert "未找到 Trace：nope" in capsys.readouterr().err


def test_cli_list_invalid_limit_returns_2(tmp_path, capsys):
    """list --limit 非正整数时打印参数错误并返回 2。"""
    exit_code = trace_main(
        ["list", "--limit", "0", "--db", str(tmp_path / "x.duckdb")]
    )
    assert exit_code == 2
    assert "参数错误" in capsys.readouterr().err


def test_parse_args_defaults_and_subcommands():
    """parse_args 解析 list / show 子命令与默认参数。"""
    list_args = trace_parse_args(["list"])
    assert list_args.command == "list"
    assert list_args.limit == DEFAULT_LIST_LIMIT
    assert list_args.db is None

    show_args = trace_parse_args(["show", "abc", "--db", "x.duckdb"])
    assert show_args.command == "show"
    assert show_args.trace_id == "abc"
    assert show_args.db == "x.duckdb"

    with pytest.raises(SystemExit):
        trace_parse_args([])


def test_format_helpers_handle_empty_and_missing_fields():
    """格式化函数对空列表与缺失字段使用占位文案，不抛异常。"""
    assert format_trace_list([]) == "暂无 Trace 记录。"
    detail = format_trace_detail({"run": {"trace_id": "t-x"}, "spans": []})
    assert "Trace: t-x" in detail
    assert "spans（0）" in detail
