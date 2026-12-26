"""Trace 流式/异步入口、并发安全与 FastAPI 接入测试。

全部使用假图、假异步图与临时 DuckDB，不访问真实 LLM / Qdrant / 主库。
覆盖：

1. TraceSession 多线程并发分配 span / 用量事件，seq 唯一连续、父子关系保留；
2. TracedGraph.stream / astream / ainvoke 的 trace_id 注入、结果记录、异常、
   提前关闭与持久化失败隔离；
3. 真实 build_graph(trace_enabled=True) 的 stream(updates) 全节点 span；
4. 并发流式请求的 TraceSession 上下文隔离；
5. TRACE_ENABLED / TRACE_DB_PATH 配置与 create_app 接入；
6. 真实 TracedGraph + /chat SSE 全链路落 Trace。
"""

from __future__ import annotations

import asyncio
import os
import threading
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import pytest
from fastapi.testclient import TestClient

import app.agent.graph as graph_module
import app.main as main_module
import app.observe.trace as trace_module
from app.agent.graph import build_graph
from app.config import Settings
from app.data.db import connect, init_schema
from app.observe.trace import (
    TracedGraph,
    TraceSession,
    get_current_session,
    list_recent_traces,
    load_trace,
    persist_trace,
)
from app.tools.guard import tool_guard


@pytest.fixture
def trace_db_path(tmp_path):
    """创建已初始化 Trace 表的临时 DuckDB 文件路径。"""
    path = tmp_path / "trace_stream.duckdb"
    conn = connect(path)
    try:
        init_schema(conn)
    finally:
        conn.close()
    return path


def _parse_sse(text: str) -> list[tuple[str, dict[str, Any]]]:
    """解析 SSE 文本为 (event, data) 列表，忽略心跳注释。"""
    import json

    events: list[tuple[str, dict[str, Any]]] = []
    event_name = ""
    for line in text.splitlines():
        if line.startswith("event: "):
            event_name = line[len("event: "):].strip()
        elif line.startswith("data: "):
            events.append((event_name, json.loads(line[len("data: "):])))
    return events


# ---------------------------------------------------------------------------
# TraceSession 并发安全
# ---------------------------------------------------------------------------

def test_trace_session_concurrent_spans_and_usage_are_thread_safe(trace_db_path):
    """多线程并发开始/结束 span 与记录用量时 seq 唯一连续、父子关系正确。"""
    session = TraceSession(trace_id="trace-concurrent", question="并发测试")

    def worker(index: int) -> None:
        parent_id = session.start_span(kind="node", name=f"node-{index}")
        child_id = session.start_span(
            kind="tool",
            name=f"tool-{index}",
            parent_span_id=parent_id,
        )
        session.end_span(child_id, status="ok")
        session.end_span(parent_id, status="ok")
        session.add_usage_event(
            {
                "usage_id": f"usage-{index}",
                "model": "fake-model",
                "prompt_tokens": 1,
                "completion_tokens": 1,
                "total_tokens": 2,
            }
        )

    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(worker, range(20)))

    spans, usage_events = session.snapshot()
    assert len(spans) == 40
    assert sorted(span.seq for span in spans) == list(range(1, 41))
    assert all(span.finished_at is not None for span in spans)
    # 每个 tool span 的 parent 都指向同 index 的 node span。
    node_by_name = {
        span.name: span for span in spans if span.kind == "node"
    }
    tool_by_name = {
        span.name: span for span in spans if span.kind == "tool"
    }
    for index in range(20):
        parent = node_by_name[f"node-{index}"]
        child = tool_by_name[f"tool-{index}"]
        assert child.parent_span_id == parent.span_id

    assert len(usage_events) == 20
    assert sorted(event["seq"] for event in usage_events) == list(range(1, 21))

    # 多线程并发 finish 幂等且落库完整。
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(lambda _: session.finish(), range(8)))
    persist_trace(session, db_path=trace_db_path)
    loaded = load_trace("trace-concurrent", db_path=trace_db_path)
    assert loaded is not None
    assert len(loaded["spans"]) == 40
    assert loaded["run"]["question"] == "并发测试"


# ---------------------------------------------------------------------------
# TracedGraph.stream
# ---------------------------------------------------------------------------

class _FakeStreamGraph:
    """模拟支持 stream / get_state 的图对象。"""

    def __init__(
        self,
        *,
        chunks: list[dict[str, Any]] | None = None,
        state: dict[str, Any] | None = None,
        error: BaseException | None = None,
        span_name: str | None = None,
    ) -> None:
        self.chunks = chunks if chunks is not None else [{"router": {"intent": "fact"}}]
        self.state = state
        self.error = error
        self.span_name = span_name
        self.calls: list[dict[str, Any]] = []
        self.closed = False

    def stream(self, payload: Any, config: Any = None, **kwargs: Any):
        self.calls.append(
            {"payload": payload, "config": config, "kwargs": kwargs}
        )

        def generator():
            try:
                if self.span_name:
                    session = get_current_session()
                    assert session is not None
                    span_id = session.start_span(
                        kind="node",
                        name=self.span_name,
                    )
                for chunk in self.chunks:
                    if self.error is not None:
                        raise self.error
                    yield chunk
                if self.span_name:
                    session.end_span(span_id, status="ok")
            finally:
                self.closed = True

        return generator()

    def get_state(self, config: Any) -> dict[str, Any]:
        return {"values": self.state or {}}


def test_traced_graph_stream_injects_trace_id_and_records_run(trace_db_path):
    """stream 原样透传 chunk、注入 trace_id，并从最终状态记录 run 字段。"""
    fake = _FakeStreamGraph(
        chunks=[{"prepare_turn": {}}, {"router": {"intent": "fact"}}],
        state={
            "intent": "fact",
            "verify_passed": True,
            "retry_count": 0,
            "answer": "ok",
        },
        span_name="router",
    )
    graph = TracedGraph(fake, trace_db_path=trace_db_path)
    config = {"configurable": {"thread_id": "thread-stream"}}

    chunks = list(
        graph.stream(
            {"question": "流式问题", "trace_id": "trace-stream-1"},
            config=config,
            stream_mode="updates",
        )
    )

    assert chunks == [{"prepare_turn": {}}, {"router": {"intent": "fact"}}]
    assert fake.calls[0]["payload"]["trace_id"] == "trace-stream-1"
    assert fake.calls[0]["payload"]["question"] == "流式问题"
    assert fake.calls[0]["config"] == config
    assert fake.calls[0]["kwargs"] == {"stream_mode": "updates"}
    assert fake.closed is True

    trace = load_trace("trace-stream-1", db_path=trace_db_path)
    assert trace is not None
    run = trace["run"]
    assert run["thread_id"] == "thread-stream"
    assert run["question"] == "流式问题"
    assert run["status"] == "ok"
    assert run["intent"] == "fact"
    assert run["verify_passed"] is True
    assert run["retry_count"] == 0
    assert [span["name"] for span in trace["spans"]] == ["router"]


def test_traced_graph_stream_generates_trace_id_when_absent(trace_db_path):
    """输入未提供 trace_id 时自动生成并写入 payload 与持久化记录。"""
    fake = _FakeStreamGraph(state={"intent": "fact"})
    graph = TracedGraph(fake, trace_db_path=trace_db_path)

    list(graph.stream({"question": "自动生成"}, config={
        "configurable": {"thread_id": "t-auto"}
    }))

    generated = fake.calls[0]["payload"]["trace_id"]
    assert isinstance(generated, str) and generated
    assert load_trace(generated, db_path=trace_db_path) is not None


def test_traced_graph_stream_records_error_and_reraises(trace_db_path):
    """流中途异常会标记 run / 未结束 span 为 error，并原样抛出异常。"""
    fake = _FakeStreamGraph(
        chunks=[{"router": {}}],
        error=RuntimeError("流式失败"),
        span_name="router",
    )
    graph = TracedGraph(fake, trace_db_path=trace_db_path)

    with pytest.raises(RuntimeError, match="流式失败"):
        list(
            graph.stream(
                {"question": "异常流", "trace_id": "trace-stream-error"},
                config={"configurable": {"thread_id": "t-error"}},
            )
        )

    trace = load_trace("trace-stream-error", db_path=trace_db_path)
    assert trace is not None
    assert trace["run"]["status"] == "error"
    assert trace["run"]["error_type"] == "RuntimeError"
    assert "流式失败" in trace["run"]["error_message"]
    assert trace["spans"][0]["status"] == "error"


def test_traced_graph_stream_early_close_is_recorded_as_ok(trace_db_path):
    """消费者提前 close() 迭代器：底层迭代器被关闭，Trace 正常落库不记错误。"""
    fake = _FakeStreamGraph(
        chunks=[{"router": {}}, {"plan": {}}],
        span_name="router",
    )
    graph = TracedGraph(fake, trace_db_path=trace_db_path)

    iterator = graph.stream(
        {"question": "提前关闭", "trace_id": "trace-stream-close"},
        config={"configurable": {"thread_id": "t-close"}},
    )
    first = next(iterator)
    assert first == {"router": {}}
    iterator.close()

    assert fake.closed is True
    trace = load_trace("trace-stream-close", db_path=trace_db_path)
    assert trace is not None
    assert trace["run"]["status"] == "ok"
    assert trace["run"]["error_type"] is None
    assert trace["run"]["question"] == "提前关闭"
    # 未结束的节点 span 由 finish() 收尾为 ok。
    assert trace["spans"][0]["status"] == "ok"
    assert trace["spans"][0]["finished_at"] is not None


def test_traced_graph_stream_survives_persistence_failure(
    trace_db_path,
    monkeypatch,
    caplog,
):
    """Trace 持久化失败只记 warning，stream 仍完整产出全部 chunk。"""
    def fail_persist(session, **kwargs):
        raise RuntimeError("落库失败")

    monkeypatch.setattr(trace_module, "persist_trace", fail_persist)
    fake = _FakeStreamGraph(chunks=[{"router": {}}, {"plan": {}}])
    graph = TracedGraph(fake, trace_db_path=trace_db_path)

    with caplog.at_level("WARNING", logger="app.observe.trace"):
        chunks = list(
            graph.stream(
                {"question": "持久化失败"},
                config={"configurable": {"thread_id": "t-fail"}},
            )
        )

    assert chunks == [{"router": {}}, {"plan": {}}]
    assert any("Trace 持久化失败" in record.message for record in caplog.records)


def test_traced_graph_stream_preserves_async_passthrough_attributes(trace_db_path):
    """get_state / checkpointer 等属性仍通过 __getattr__ 透传。"""
    fake = _FakeStreamGraph()
    graph = TracedGraph(fake, trace_db_path=trace_db_path)

    assert graph.get_state("cfg") == {"values": {}}


# ---------------------------------------------------------------------------
# 真实 build_graph(trace_enabled=True).stream 集成
# ---------------------------------------------------------------------------

def _install_fake_nodes(monkeypatch) -> None:
    """把图节点替换为确定性假节点，避免 LLM / 检索 / 工具外部依赖。"""
    monkeypatch.setattr(graph_module, "router", lambda state: {"intent": "fact"})
    monkeypatch.setattr(
        graph_module,
        "plan_node",
        lambda state: {
            "plan": [
                {"step": "retrieve", "tool": "search_disclosures", "reason": "检索"},
                {"step": "act", "tool": "get_financials", "reason": "财务"},
                {"step": "compose", "tool": None, "reason": "生成"},
            ]
        },
    )
    monkeypatch.setattr(graph_module, "parse_params", lambda state: {})
    monkeypatch.setattr(
        graph_module,
        "retrieve_node",
        lambda state: {
            "docs": [{"doc_id": "mock-001", "page": 1, "text": "mock", "score": 0.9}],
            "citations": [{"doc_id": "mock-001", "page": 1}],
        },
    )

    @tool_guard(timeout_seconds=5.0)
    def trace_stream_probe(code: str = "601088") -> str:
        return f"ok:{code}"

    monkeypatch.setattr(
        graph_module,
        "act_node",
        lambda state: {
            "tool_results": [
                {
                    "tool": "trace_stream_probe",
                    "result": trace_stream_probe(code="601088"),
                }
            ]
        },
    )
    monkeypatch.setattr(
        graph_module,
        "answer_node",
        lambda state: {"answer": "mock answer"},
    )


def test_real_build_graph_stream_records_all_node_and_tool_spans(
    monkeypatch,
    trace_db_path,
):
    """真实图的 stream(updates) 记录完整节点链路与工具 span，并写 run 结果。"""
    _install_fake_nodes(monkeypatch)
    graph = build_graph(trace_enabled=True, trace_db_path=trace_db_path)
    assert isinstance(graph, TracedGraph)

    chunks = list(
        graph.stream(
            {"question": "真实流式问题"},
            config={"configurable": {"thread_id": "t-real-stream"}},
            stream_mode="updates",
        )
    )

    node_names = [name for chunk in chunks for name in chunk.keys()]
    assert node_names == [
        "prepare_turn",
        "router",
        "plan",
        "parse_params",
        "retrieve",
        "act",
        "answer",
        "verify",
    ]

    traces = list_recent_traces(10, db_path=trace_db_path)
    assert len(traces) == 1
    run = traces[0]
    assert run["question"] == "真实流式问题"
    assert run["thread_id"] == "t-real-stream"
    assert run["status"] == "ok"
    assert run["intent"] == "fact"
    assert run["verify_passed"] is True
    assert run["retry_count"] == 0

    full = load_trace(run["trace_id"], db_path=trace_db_path)
    assert full is not None
    node_spans = [span for span in full["spans"] if span["kind"] == "node"]
    tool_spans = [span for span in full["spans"] if span["kind"] == "tool"]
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
    assert [span["name"] for span in tool_spans] == ["trace_stream_probe"]
    assert tool_spans[0]["parent_span_id"] in {
        span["span_id"] for span in node_spans if span["name"] == "act"
    }


def test_traced_graph_concurrent_streams_keep_trace_isolation(trace_db_path):
    """两个线程并发流式调用各自生成独立 Trace，问题与 span 不串。"""
    class _IsolatedGraph:
        def stream(self, payload: Any, config: Any = None, **kwargs: Any):
            def generator():
                session = get_current_session()
                assert session is not None
                span_id = session.start_span(
                    kind="node",
                    name=f"node-{payload['question']}",
                )
                # 放大并发交错窗口。
                threading.Event().wait(0.01)
                session.end_span(span_id, status="ok")
                yield {"router": {"question": payload["question"]}}

            return generator()

        def get_state(self, config: Any) -> dict[str, Any]:
            return {
                "values": {
                    "intent": "fact",
                    "verify_passed": True,
                    "retry_count": 0,
                }
            }

    graph = TracedGraph(_IsolatedGraph(), trace_db_path=trace_db_path)

    def run_trace(index: int) -> list[dict[str, Any]]:
        return list(
            graph.stream(
                {
                    "question": f"q-{index}",
                    "trace_id": f"trace-concurrent-{index}",
                },
                config={"configurable": {"thread_id": f"t-{index}"}},
            )
        )

    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(run_trace, [1, 2]))

    assert results == [
        [{"router": {"question": "q-1"}}],
        [{"router": {"question": "q-2"}}],
    ]
    for index in (1, 2):
        trace = load_trace(
            f"trace-concurrent-{index}",
            db_path=trace_db_path,
        )
        assert trace is not None
        assert trace["run"]["question"] == f"q-{index}"
        assert [span["name"] for span in trace["spans"]] == [
            f"node-q-{index}"
        ]


# ---------------------------------------------------------------------------
# 异步入口：astream / ainvoke
# ---------------------------------------------------------------------------

class _FakeAsyncGraph:
    """模拟支持 astream / aget_state / ainvoke 的异步图。"""

    def __init__(
        self,
        *,
        chunks: list[dict[str, Any]] | None = None,
        result: dict[str, Any] | None = None,
        error: BaseException | None = None,
    ) -> None:
        self.chunks = chunks if chunks is not None else [{"router": {}}]
        self.result = result or {
            "intent": "fact",
            "verify_passed": True,
            "retry_count": 0,
            "answer": "async-ok",
        }
        self.error = error
        self.closed = False
        self.calls: list[dict[str, Any]] = []

    async def astream(self, payload: Any, config: Any = None, **kwargs: Any):
        self.calls.append({"payload": payload, "config": config, "kwargs": kwargs})
        session = get_current_session()
        try:
            if session is not None:
                span_id = session.start_span(kind="node", name="async-node")
            for chunk in self.chunks:
                if self.error is not None:
                    raise self.error
                await asyncio.sleep(0)
                yield chunk
            if session is not None:
                session.end_span(span_id, status="ok")
        finally:
            self.closed = True

    async def aget_state(self, config: Any) -> dict[str, Any]:
        return {"values": self.result}

    async def ainvoke(self, payload: Any, config: Any = None, **kwargs: Any):
        self.calls.append({"payload": payload, "config": config, "kwargs": kwargs})
        if self.error is not None:
            raise self.error
        result = dict(self.result)
        if isinstance(payload, dict):
            result.setdefault("trace_id", payload.get("trace_id"))
        return result


def test_traced_graph_astream_and_ainvoke_record_traces(trace_db_path):
    """astream 与 ainvoke 正常执行时原样返回并持久化 Trace。"""
    async def scenario() -> None:
        stream_graph = _FakeAsyncGraph(
            chunks=[{"router": {}}, {"plan": {}}],
        )
        traced = TracedGraph(stream_graph, trace_db_path=trace_db_path)
        chunks = [
            chunk
            async for chunk in traced.astream(
                {"question": "异步流", "trace_id": "trace-async-stream"},
                config={"configurable": {"thread_id": "t-async"}},
                stream_mode="updates",
            )
        ]
        assert chunks == [{"router": {}}, {"plan": {}}]
        assert stream_graph.closed is True
        assert stream_graph.calls[0]["payload"]["trace_id"] == (
            "trace-async-stream"
        )

        invoke_graph = _FakeAsyncGraph()
        traced_invoke = TracedGraph(
            invoke_graph,
            trace_db_path=trace_db_path,
        )
        result = await traced_invoke.ainvoke(
            {"question": "异步调用", "trace_id": "trace-async-invoke"},
            config={"configurable": {"thread_id": "t-ainvoke"}},
        )
        assert result["answer"] == "async-ok"
        assert result["trace_id"] == "trace-async-invoke"

    asyncio.run(scenario())

    stream_trace = load_trace("trace-async-stream", db_path=trace_db_path)
    assert stream_trace is not None
    assert stream_trace["run"]["status"] == "ok"
    assert stream_trace["run"]["verify_passed"] is True
    assert [span["name"] for span in stream_trace["spans"]] == ["async-node"]

    invoke_trace = load_trace("trace-async-invoke", db_path=trace_db_path)
    assert invoke_trace is not None
    assert invoke_trace["run"]["question"] == "异步调用"
    assert invoke_trace["run"]["status"] == "ok"
    assert invoke_trace["run"]["intent"] == "fact"


def test_traced_graph_astream_error_and_early_aclose(trace_db_path):
    """astream 异常标记 error；提前 aclose 标记正常结束。"""
    async def scenario() -> None:
        error_graph = _FakeAsyncGraph(
            chunks=[{"router": {}}],
            error=RuntimeError("异步流失败"),
        )
        traced = TracedGraph(error_graph, trace_db_path=trace_db_path)
        with pytest.raises(RuntimeError, match="异步流失败"):
            async for _ in traced.astream(
                {"question": "异步异常", "trace_id": "trace-async-error"},
                config={"configurable": {"thread_id": "t-ae"}},
            ):
                pass

        close_graph = _FakeAsyncGraph(
            chunks=[{"router": {}}, {"plan": {}}],
        )
        traced_close = TracedGraph(close_graph, trace_db_path=trace_db_path)
        iterator = traced_close.astream(
            {"question": "异步提前关闭", "trace_id": "trace-async-close"},
            config={"configurable": {"thread_id": "t-ac"}},
        )
        first = await iterator.__anext__()
        assert first == {"router": {}}
        await iterator.aclose()
        assert close_graph.closed is True

    asyncio.run(scenario())

    error_trace = load_trace("trace-async-error", db_path=trace_db_path)
    assert error_trace is not None
    assert error_trace["run"]["status"] == "error"
    assert error_trace["run"]["error_type"] == "RuntimeError"
    assert error_trace["spans"][0]["status"] == "error"

    close_trace = load_trace("trace-async-close", db_path=trace_db_path)
    assert close_trace is not None
    assert close_trace["run"]["status"] == "ok"
    assert close_trace["run"]["error_type"] is None
    assert close_trace["spans"][0]["status"] == "ok"


def test_traced_graph_ainvoke_records_error(trace_db_path):
    """ainvoke 异常原样抛出并标记 run 为 error。"""
    async def scenario() -> None:
        error_graph = _FakeAsyncGraph(error=ValueError("异步调用失败"))
        traced = TracedGraph(error_graph, trace_db_path=trace_db_path)
        with pytest.raises(ValueError, match="异步调用失败"):
            await traced.ainvoke(
                {"question": "异步失败", "trace_id": "trace-ainvoke-error"},
                config={"configurable": {"thread_id": "t-aie"}},
            )

    asyncio.run(scenario())

    trace = load_trace("trace-ainvoke-error", db_path=trace_db_path)
    assert trace is not None
    assert trace["run"]["status"] == "error"
    assert trace["run"]["error_type"] == "ValueError"


# ---------------------------------------------------------------------------
# 配置与 FastAPI 接入
# ---------------------------------------------------------------------------

def test_trace_settings_defaults_and_env_override(monkeypatch):
    """TRACE_ENABLED / TRACE_DB_PATH 默认值与环境变量映射。"""
    parsed = Settings(_env_file=None)
    assert parsed.trace_enabled is True
    assert parsed.trace_db_path == ""

    monkeypatch.setenv("TRACE_ENABLED", "false")
    monkeypatch.setenv("TRACE_DB_PATH", "data/test_trace.duckdb")
    overridden = Settings(_env_file=None)
    assert overridden.trace_enabled is False
    assert overridden.trace_db_path == "data/test_trace.duckdb"


def test_create_app_passes_trace_settings_to_build_graph(monkeypatch, tmp_path):
    """create_app 默认按配置调用 build_graph(trace_enabled, trace_db_path)。"""
    calls: list[dict[str, Any]] = []

    def fake_build_graph(*, trace_enabled=False, trace_db_path=None):
        calls.append(
            {
                "trace_enabled": trace_enabled,
                "trace_db_path": trace_db_path,
            }
        )
        return object()

    monkeypatch.setattr(main_module, "build_graph", fake_build_graph)
    config = Settings(
        _env_file=None,
        app_db_path=os.path.join(str(tmp_path), "app_state.db"),
    )

    main_module.create_app(config)
    assert calls[-1] == {
        "trace_enabled": True,
        "trace_db_path": None,
    }

    disabled = Settings(
        _env_file=None,
        trace_enabled=False,
        trace_db_path="data/custom_trace.duckdb",
        app_db_path=os.path.join(str(tmp_path), "app_state2.db"),
    )
    main_module.create_app(disabled)
    assert calls[-1] == {
        "trace_enabled": False,
        "trace_db_path": "data/custom_trace.duckdb",
    }


def test_chat_sse_with_traced_graph_persists_trace(monkeypatch, tmp_path):
    """真实 TracedGraph + /chat SSE：流式请求结束后可在 Trace 库查到完整链路。"""
    _install_fake_nodes(monkeypatch)
    db_path = tmp_path / "chat_trace.duckdb"
    graph = build_graph(trace_enabled=True, trace_db_path=db_path)
    config = Settings(
        _env_file=None,
        app_db_path=os.path.join(str(tmp_path), "app_state.db"),
        trace_enabled=False,
        chat_timeout_seconds=5.0,
        chat_heartbeat_seconds=1.0,
    )
    application = main_module.create_app(config, graph_factory=lambda: graph)
    client = TestClient(application)
    registered = client.post(
        "/auth/register",
        json={"username": "traceuser", "password": "secret1"},
    )
    assert registered.status_code == 201

    response = client.post("/chat", json={"question": "流式 Trace 接口测试"})

    assert response.status_code == 200
    events = _parse_sse(response.text)
    answer_events = [data for name, data in events if name == "answer"]
    assert len(answer_events) == 1
    trace_id = answer_events[0].get("trace_id")
    assert isinstance(trace_id, str) and trace_id

    trace = load_trace(trace_id, db_path=db_path)
    assert trace is not None
    assert trace["run"]["question"] == "流式 Trace 接口测试"
    assert trace["run"]["status"] == "ok"
    assert trace["run"]["verify_passed"] is True
    node_names = [
        span["name"] for span in trace["spans"] if span["kind"] == "node"
    ]
    assert node_names == [
        "prepare_turn",
        "router",
        "plan",
        "parse_params",
        "retrieve",
        "act",
        "answer",
        "verify",
    ]
