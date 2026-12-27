"""`/chat` SSE 流式接口测试。

测试目标：
1. 请求校验：空白/缺失/超长 question、非法 thread_id 返回 422，合法请求透传；
2. SSE 格式：线格式、中文不转义、心跳注释行；
3. 成功链路：start → progress... → answer → done，摘要字段安全且不含答案正文；
4. 重试链路：重复 progress 但 answer 只发一次，取最终状态；
5. 异常、超时与断连：图异常 → error(stream_error)；超时 → error(timeout)；
   客户端断连后生成器提前结束；
6. 配置与路由：chat_timeout_seconds / chat_heartbeat_seconds 校验，OpenAPI
   包含 /chat。

全部使用假图与 TestClient，不访问真实 LLM / Qdrant / DuckDB。
"""

from __future__ import annotations

import asyncio
import json
import os
import re
import tempfile
import time
from typing import Any

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from app.api import chat as chat_module
from app.api.chat import (
    ChatRequest,
    HEARTBEAT_COMMENT,
    SSE_HEADERS,
    build_answer_payload,
    build_error_payload,
    format_sse_event,
    generate_thread_id,
    summarize_node_update,
)
from app.config import Settings
from app.main import create_app


# ---------------------------------------------------------------------------
# 测试辅助
# ---------------------------------------------------------------------------

THREAD_ID_PATTERN = re.compile(r"^chat-[0-9a-f]{12}$")


class _FakeSnapshot:
    """模拟 LangGraph 的 StateSnapshot（只提供 values 属性）。"""

    def __init__(self, values: dict[str, Any]) -> None:
        self.values = values


class _FakeGraph:
    """模拟带 stream / get_state 的图对象。"""

    def __init__(
        self,
        *,
        updates: list[dict[str, Any]] | None = None,
        final_state: dict[str, Any] | None = None,
        error: BaseException | None = None,
        delay: float = 0.0,
    ) -> None:
        self.updates = list(updates) if updates is not None else []
        self.final_state = (
            dict(final_state)
            if final_state is not None
            else {
                "answer": "最终答案 [1]",
                "citations": [{"doc_id": "doc-1", "page": 8}],
                "notices": [],
                "verify_passed": True,
                "retry_count": 0,
                "intent": "fact",
            }
        )
        self.error = error
        self.delay = delay
        self.stream_calls: list[dict[str, Any]] = []
        self.state_calls: list[dict[str, Any]] = []

    def stream(
        self,
        payload: dict[str, Any],
        config: dict[str, Any] | None = None,
        *,
        stream_mode: str | None = None,
    ):
        """按顺序产出节点 updates；可配置延迟模拟慢节点。"""
        self.stream_calls.append(
            {
                "payload": payload,
                "config": config,
                "stream_mode": stream_mode,
            }
        )
        if self.error is not None and not self.updates:
            raise self.error
        for item in self.updates:
            if self.delay > 0:
                time.sleep(self.delay)
            yield item
        if self.error is not None:
            raise self.error

    def get_state(
        self,
        config: dict[str, Any] | None = None,
    ) -> _FakeSnapshot:
        """返回最终状态快照。"""
        self.state_calls.append({"config": config})
        return _FakeSnapshot(self.final_state)


def _default_updates() -> list[dict[str, Any]]:
    """一组覆盖主要节点的标准 updates。"""
    return [
        {"prepare_turn": {"retry_count": 0}},
        {"router": {"intent": "fact"}},
        {
            "plan": {
                "plan": [
                    {
                        "step": "retrieve",
                        "tool": "search_disclosures",
                        "reason": "检索",
                    },
                    {
                        "step": "compose",
                        "tool": None,
                        "reason": "生成",
                    },
                ]
            }
        },
        {
            "parse_params": {
                "code": "600519",
                "codes": ["600519"],
                "time_scope": {
                    "mode": "explicit",
                    "years": [2024],
                    "periods": ["2024-12-31"],
                    "assumption": "",
                },
            }
        },
        {
            "retrieve": {
                "docs": [{"doc_id": "doc-1", "text": "公告原文"}],
                "citations": [{"doc_id": "doc-1", "page": 8}],
            }
        },
        {
            "act": {
                "tool_results": [
                    {"tool": "get_financials", "status": "ok"},
                    {"tool": "calc_metrics", "status": "error"},
                ]
            }
        },
        {"answer": {"answer": "完整答案内容 [1]"}},
        {
            "verify": {
                "verify_passed": True,
                "verify_errors": [],
                "retry_target": "",
            }
        },
    ]


def _make_client(
    graph: _FakeGraph,
    **settings_overrides: Any,
) -> tuple[TestClient, Any]:
    """用假图与自定义 Settings 创建 TestClient 与应用实例。"""
    values: dict[str, Any] = {
        "app_name": "ResearchLens-Test",
        "app_version": "0.1.0",
        "chat_timeout_seconds": 5.0,
        "chat_heartbeat_seconds": 1.0,
    }
    values.update(settings_overrides)
    values.setdefault(
        "app_db_path",
        os.path.join(tempfile.mkdtemp(prefix="rl-chat-"), "app_state.db"),
    )
    config = Settings(_env_file=None, **values)
    application = create_app(config, graph_factory=lambda: graph)
    client = TestClient(application)
    registered = client.post(
        "/auth/register",
        json={"username": "tester", "password": "secret1"},
    )
    assert registered.status_code in (201, 409)
    return client, application


def _parse_sse(text: str) -> list[dict[str, Any]]:
    """把 SSE 响应文本解析为事件字典列表（含 comment 心跳）。"""
    events: list[dict[str, Any]] = []
    normalized = text.replace("\r\n", "\n")
    for block in normalized.split("\n\n"):
        if not block.strip():
            continue
        if block.startswith(":"):
            events.append({"event": "comment", "data": block, "raw": block})
            continue
        event_name = "message"
        data_lines: list[str] = []
        for line in block.splitlines():
            if line.startswith("event:"):
                event_name = line.split(":", 1)[1].strip()
            elif line.startswith("data:"):
                data_lines.append(line.split(":", 1)[1].strip())
        raw_data = "\n".join(data_lines)
        parsed = json.loads(raw_data) if raw_data else None
        events.append({"event": event_name, "data": parsed})
    return events


# ---------------------------------------------------------------------------
# SSE 格式与摘要函数
# ---------------------------------------------------------------------------


def test_format_sse_event_encoding_and_validation():
    """事件文本为单行 data JSON（中文不转义），非法事件名/数据抛异常。"""
    text = format_sse_event(
        "progress",
        {
            "node": "router",
            "summary": {"intent": "fact", "中文": "值"},
        },
    )
    assert text.startswith("event: progress\ndata: ")
    assert text.endswith("\n\n")
    assert "中文" in text
    data_line = text.splitlines()[1][len("data: "):]
    assert "\n" not in data_line
    assert json.loads(data_line) == {
        "node": "router",
        "summary": {"intent": "fact", "中文": "值"},
    }

    with pytest.raises(ValueError):
        format_sse_event("", {})
    with pytest.raises(ValueError):
        format_sse_event("bad\nevent", {})
    with pytest.raises(TypeError):
        format_sse_event("progress", ["not", "mapping"])  # type: ignore[arg-type]


def test_generate_thread_id_format_and_uniqueness():
    """自动生成的 thread_id 以 chat- 开头且短时间不重复。"""
    ids = {generate_thread_id() for _ in range(20)}
    assert len(ids) == 20
    assert all(THREAD_ID_PATTERN.fullmatch(item) for item in ids)


def test_chat_request_validation():
    """ChatRequest 去除首尾空白，拒绝空白/超长问题与空 thread_id。"""
    request = ChatRequest(question="  贵州茅台 ROE  ", thread_id="  th-1  ")
    assert request.question == "贵州茅台 ROE"
    assert request.thread_id == "th-1"

    assert ChatRequest(question="问题").thread_id is None

    with pytest.raises(ValidationError):
        ChatRequest(question="")
    with pytest.raises(ValidationError):
        ChatRequest(question="   ")
    with pytest.raises(ValidationError):
        ChatRequest(question="问" * (chat_module.MAX_QUESTION_LENGTH + 1))
    with pytest.raises(ValidationError):
        ChatRequest(question="问题", thread_id="   ")
    with pytest.raises(ValidationError):
        ChatRequest(
            question="问题",
            thread_id="t" * (chat_module.MAX_THREAD_ID_LENGTH + 1),
        )


def test_summarize_node_update_returns_safe_summaries():
    """各节点摘要只包含安全字段，不含答案正文或公告原文。"""
    assert summarize_node_update("router", {"intent": "fact"}) == {
        "intent": "fact"
    }
    assert summarize_node_update("router", {"intent": 123}) == {}

    plan_summary = summarize_node_update(
        "plan",
        {
            "plan": [
                {"step": "retrieve", "tool": "search_disclosures"},
                {"step": "compose", "tool": None},
                {"step": "act", "tool": "get_financials"},
            ]
        },
    )
    assert plan_summary == {
        "tools": ["search_disclosures", "get_financials"]
    }

    parse_summary = summarize_node_update(
        "parse_params",
        {
            "code": "600519",
            "codes": ["600519"],
            "time_scope": {
                "mode": "explicit",
                "years": [2024],
                "periods": ["2024-12-31"],
                "assumption": "按 2024 年报口径",
                "ignored": "secret",
            },
        },
    )
    assert parse_summary == {
        "code": "600519",
        "codes": ["600519"],
        "time_scope": {
            "mode": "explicit",
            "years": [2024],
            "periods": ["2024-12-31"],
            "assumption": "按 2024 年报口径",
        },
    }

    assert summarize_node_update(
        "retrieve",
        {
            "docs": [{"text": "长公告原文"}],
            "citations": [{"doc_id": "d1", "page": 1}],
        },
    ) == {"docs_count": 1, "citations_count": 1}

    assert summarize_node_update(
        "act",
        {
            "tool_results": [
                {"tool": "get_financials", "status": "ok"},
                {"tool": "calc_metrics", "status": "error"},
            ]
        },
    ) == {
        "tool_results_count": 2,
        "tools": [
            {"name": "get_financials", "status": "ok"},
            {"name": "calc_metrics", "status": "error"},
        ],
    }

    answer_summary = summarize_node_update(
        "answer",
        {"answer": "很长的完整答案内容"},
    )
    assert answer_summary == {"answer_length": len("很长的完整答案内容")}
    assert "完整答案" not in json.dumps(answer_summary, ensure_ascii=False)

    assert summarize_node_update(
        "verify",
        {
            "verify_passed": False,
            "verify_errors": ["错误 1"],
            "retry_target": "act",
        },
    ) == {
        "verify_passed": False,
        "verify_errors_count": 1,
        "retry_target": "act",
    }
    assert summarize_node_update(
        "prepare_retry",
        {"retry_target": "act", "retry_count": 1},
    ) == {"retry_target": "act", "retry_count": 1}

    assert summarize_node_update("prepare_turn", {"answer": "x"}) == {}
    assert summarize_node_update("unknown_node", {"secret": "x"}) == {}
    assert summarize_node_update("router", None) == {}


def test_build_answer_payload_and_error_payload():
    """answer / error 事件数据按约定组装并截断过长错误信息。"""
    payload = build_answer_payload(
        {
            "answer": "答案",
            "citations": [{"doc_id": "d1", "page": 1}],
            "notices": ["提示 1", 2],
            "verify_passed": True,
            "retry_count": 1,
            "intent": "fact",
            "trace_id": "trace-1",
        },
        thread_id="th-1",
    )
    assert payload == {
        "answer": "答案",
        "citations": [{"doc_id": "d1", "page": 1}],
        "notices": ["提示 1", "2"],
        "verify_passed": True,
        "retry_count": 1,
        "intent": "fact",
        "thread_id": "th-1",
        "trace_id": "trace-1",
    }

    defaults = build_answer_payload({}, thread_id="th-2")
    assert defaults == {
        "answer": "",
        "citations": [],
        "notices": [],
        "verify_passed": False,
        "retry_count": 0,
        "intent": "",
        "thread_id": "th-2",
    }

    error_payload = build_error_payload("stream_error", error=RuntimeError("炸了"))
    assert error_payload == {
        "status": "error",
        "code": "stream_error",
        "message": "炸了",
    }
    long_payload = build_error_payload("timeout", message="超" * 800)
    assert len(long_payload["message"]) == chat_module.MAX_ERROR_MESSAGE_LENGTH
    assert long_payload["message"].endswith("...")


# ---------------------------------------------------------------------------
# 请求校验与路由
# ---------------------------------------------------------------------------


def test_chat_endpoint_rejects_invalid_payload_without_invoking_graph():
    """非法请求返回 422，且不会进入图执行。"""
    graph = _FakeGraph(updates=_default_updates())
    client, _ = _make_client(graph)

    assert client.post("/chat", json={}).status_code == 422
    assert client.post("/chat", json={"question": "   "}).status_code == 422
    assert (
        client.post(
            "/chat",
            json={"question": "问" * (chat_module.MAX_QUESTION_LENGTH + 1)},
        ).status_code
        == 422
    )
    assert (
        client.post(
            "/chat",
            json={"question": "合法问题", "thread_id": "  "},
        ).status_code
        == 422
    )
    assert graph.stream_calls == []


def test_chat_route_registered_in_openapi():
    """/chat 路由出现在 OpenAPI paths 中。"""
    client, application = _make_client(_FakeGraph(updates=[]))
    paths = application.openapi()["paths"]
    assert "/chat" in paths
    assert "post" in paths["/chat"]
    assert "/health" in paths


def test_chat_settings_validate_timeout_and_heartbeat():
    """chat_timeout_seconds / chat_heartbeat_seconds 必须大于 0。"""
    with pytest.raises(ValidationError):
        Settings(_env_file=None, chat_timeout_seconds=0)
    with pytest.raises(ValidationError):
        Settings(_env_file=None, chat_heartbeat_seconds=-1)


# ---------------------------------------------------------------------------
# SSE 成功链路
# ---------------------------------------------------------------------------


def test_chat_stream_success_events_and_headers():
    """成功请求输出 start → progress → answer → done，响应头符合 SSE 约定。"""
    graph = _FakeGraph(
        updates=_default_updates(),
        final_state={
            "answer": "完整答案内容 [1]",
            "citations": [{"doc_id": "doc-1", "page": 8}],
            "notices": ["检索结果有限"],
            "verify_passed": True,
            "retry_count": 0,
            "intent": "fact",
        },
    )
    client, _ = _make_client(graph)

    response = client.post("/chat", json={"question": "  贵州茅台 2024 年 ROE  "})

    assert response.status_code == 200
    content_type = response.headers["content-type"]
    assert content_type.startswith("text/event-stream")
    assert response.headers["cache-control"] == "no-cache"
    assert response.headers["x-accel-buffering"] == "no"
    assert response.headers["connection"] == "keep-alive"

    events = [
        event
        for event in _parse_sse(response.text)
        if event["event"] != "comment"
    ]
    event_names = [event["event"] for event in events]
    assert event_names[0] == "start"
    assert event_names[-2:] == ["answer", "done"]
    assert event_names.count("answer") == 1

    start_data = events[0]["data"]
    assert set(start_data) == {"thread_id"}
    assert THREAD_ID_PATTERN.fullmatch(start_data["thread_id"])

    progress_events = [
        event for event in events if event["event"] == "progress"
    ]
    assert [item["data"]["node"] for item in progress_events] == [
        "prepare_turn",
        "router",
        "plan",
        "parse_params",
        "retrieve",
        "act",
        "answer",
        "verify",
    ]
    progress_by_node = {
        item["data"]["node"]: item["data"]["summary"]
        for item in progress_events
    }
    assert progress_by_node["router"] == {"intent": "fact"}
    assert progress_by_node["plan"] == {
        "tools": ["search_disclosures"]
    }
    assert progress_by_node["retrieve"] == {
        "docs_count": 1,
        "citations_count": 1,
    }
    assert progress_by_node["act"]["tool_results_count"] == 2
    assert progress_by_node["answer"] == {
        "answer_length": len("完整答案内容 [1]")
    }
    assert progress_by_node["verify"] == {
        "verify_passed": True,
        "verify_errors_count": 0,
        "retry_target": "",
    }
    # progress 中不能出现答案正文或公告原文
    progress_text = json.dumps(progress_events, ensure_ascii=False)
    assert "完整答案内容" not in progress_text
    assert "公告原文" not in progress_text

    answer_data = events[-2]["data"]
    assert answer_data == {
        "answer": "完整答案内容 [1]",
        "citations": [{"doc_id": "doc-1", "page": 8}],
        "notices": ["检索结果有限"],
        "verify_passed": True,
        "retry_count": 0,
        "intent": "fact",
        "thread_id": start_data["thread_id"],
    }
    assert events[-1]["data"] == {
        "status": "ok",
        "thread_id": start_data["thread_id"],
    }

    # 图调用参数：问题已去空白、thread_id 与 stream_mode 正确
    assert len(graph.stream_calls) == 1
    call = graph.stream_calls[0]
    assert call["payload"] == {
        "question": "贵州茅台 2024 年 ROE",
        "long_term_memory": "",
        "memory_command_reply": "",
    }
    assert call["config"] == {
        "configurable": {"thread_id": start_data["thread_id"]}
    }
    assert call["stream_mode"] == "updates"
    assert len(graph.state_calls) == 1
    assert graph.state_calls[0]["config"] == call["config"]


def test_chat_stream_uses_explicit_thread_id():
    """请求显式传入 thread_id 时直接使用，不再自动生成。"""
    graph = _FakeGraph(updates=_default_updates())
    client, _ = _make_client(graph)

    response = client.post(
        "/chat",
        json={"question": "问题", "thread_id": "th-explicit"},
    )

    events = _parse_sse(response.text)
    start = next(item for item in events if item["event"] == "start")
    assert start["data"] == {"thread_id": "th-explicit"}
    assert graph.stream_calls[0]["config"] == {
        "configurable": {"thread_id": "th-explicit"}
    }


def test_chat_stream_retry_emits_progress_but_single_final_answer():
    """重试链路产生重复 progress，但 answer 事件只发一次且取最终状态。"""
    graph = _FakeGraph(
        updates=[
            {"router": {"intent": "fact"}},
            {"answer": {"answer": "第一版答案"}},
            {
                "verify": {
                    "verify_passed": False,
                    "verify_errors": ["数字不一致"],
                    "retry_target": "act",
                }
            },
            {"prepare_retry": {"retry_target": "act", "retry_count": 1}},
            {"act": {"tool_results": [{"tool": "get_financials", "status": "ok"}]}},
            {"answer": {"answer": "第一版答案"}},
            {
                "verify": {
                    "verify_passed": True,
                    "verify_errors": [],
                    "retry_target": "",
                }
            },
        ],
        final_state={
            "answer": "最终通过校验的答案",
            "citations": [],
            "notices": [],
            "verify_passed": True,
            "retry_count": 1,
            "intent": "fact",
        },
    )
    client, _ = _make_client(graph)

    response = client.post("/chat", json={"question": "触发重试"})

    events = [
        item for item in _parse_sse(response.text) if item["event"] != "comment"
    ]
    event_names = [item["event"] for item in events]
    assert event_names.count("answer") == 1
    assert event_names[-2:] == ["answer", "done"]

    progress = [
        item["data"] for item in events if item["event"] == "progress"
    ]
    progress_nodes = [item["node"] for item in progress]
    assert progress_nodes.count("verify") == 2
    assert progress_nodes.count("answer") == 2
    assert "prepare_retry" in progress_nodes

    verify_summaries = [
        item["summary"] for item in progress if item["node"] == "verify"
    ]
    assert verify_summaries[0]["verify_passed"] is False
    assert verify_summaries[1]["verify_passed"] is True

    answer_event = next(
        item for item in events if item["event"] == "answer"
    )
    assert answer_event["data"]["answer"] == "最终通过校验的答案"
    assert answer_event["data"]["verify_passed"] is True
    assert answer_event["data"]["retry_count"] == 1


# ---------------------------------------------------------------------------
# 异常、心跳、超时、断连
# ---------------------------------------------------------------------------


def test_chat_stream_error_event_on_graph_exception(caplog):
    """图执行异常时输出 error(stream_error)，不抛 500，也不发送 answer/done。"""
    graph = _FakeGraph(error=RuntimeError("图执行失败"))
    client, _ = _make_client(graph)

    with caplog.at_level("WARNING", logger=chat_module.__name__):
        response = client.post("/chat", json={"question": "异常问题"})

    assert response.status_code == 200
    events = [
        item for item in _parse_sse(response.text) if item["event"] != "comment"
    ]
    assert events[0]["event"] == "start"
    assert events[-1]["event"] == "error"
    assert events[-1]["data"] == {
        "status": "error",
        "code": "stream_error",
        "message": "图执行失败",
    }
    assert "answer" not in [item["event"] for item in events]
    assert "done" not in [item["event"] for item in events]
    assert "Chat 流式执行失败" in caplog.text


def test_chat_stream_emits_heartbeat_comments():
    """节点耗时超过心跳间隔时响应包含 `: keep-alive` 注释且不影响事件解析。"""
    graph = _FakeGraph(updates=_default_updates(), delay=0.03)
    client, _ = _make_client(
        graph,
        chat_heartbeat_seconds=0.005,
        chat_timeout_seconds=5.0,
    )

    response = client.post("/chat", json={"question": "心跳测试"})

    assert response.status_code == 200
    assert HEARTBEAT_COMMENT.strip() in response.text
    parsed = _parse_sse(response.text)
    comments = [item for item in parsed if item["event"] == "comment"]
    assert comments
    events = [item for item in parsed if item["event"] != "comment"]
    assert events[0]["event"] == "start"
    assert events[-1]["event"] == "done"
    assert any(item["event"] == "answer" for item in events)


def test_chat_stream_timeout_emits_error_and_returns_fast():
    """超过 chat_timeout_seconds 时输出 error(timeout) 并快速结束响应。"""
    graph = _FakeGraph(
        updates=[{"router": {"intent": "fact"}}],
        delay=0.3,
    )
    client, _ = _make_client(
        graph,
        chat_heartbeat_seconds=0.01,
        chat_timeout_seconds=0.05,
    )

    started = time.monotonic()
    response = client.post("/chat", json={"question": "超时问题"})
    elapsed = time.monotonic() - started

    assert elapsed < 2.0
    assert response.status_code == 200
    events = _parse_sse(response.text)
    event_names = [
        item["event"] for item in events if item["event"] != "comment"
    ]
    assert event_names[0] == "start"
    assert event_names[-1] == "error"
    assert "answer" not in event_names
    assert "done" not in event_names

    error_event = next(item for item in events if item["event"] == "error")
    assert error_event["data"]["status"] == "error"
    assert error_event["data"]["code"] == "timeout"
    assert "超时" in error_event["data"]["message"]


def test_stream_generator_stops_when_client_disconnects():
    """客户端断连后 SSE 生成器提前结束，不再继续消费图事件。"""
    graph = _FakeGraph(
        updates=_default_updates(),
        delay=0.05,
    )

    class DisconnectAfterStartRequest:
        def __init__(self) -> None:
            self.calls = 0

        async def is_disconnected(self) -> bool:
            self.calls += 1
            return self.calls >= 2

    request = DisconnectAfterStartRequest()

    async def consume() -> list[str]:
        chunks: list[str] = []
        async for chunk in chat_module._stream_chat_events(
            request=request,
            graph=graph,
            question="断连测试",
            thread_id="th-disconnect",
            timeout_seconds=5.0,
            heartbeat_seconds=1.0,
        ):
            chunks.append(chunk)
        return chunks

    chunks = asyncio.run(consume())

    assert request.calls == 2
    assert len(chunks) == 1
    assert "event: start" in chunks[0]
    assert "event: answer" not in "".join(chunks)
    # 图最多被启动一次；生成器在收到 start 后已停止继续等待其事件
    assert len(graph.stream_calls) <= 1


def test_stream_headers_constant_is_expected():
    """SSE 响应头常量与约定一致，供路由与测试共用。"""
    assert SSE_HEADERS == {
        "Cache-Control": "no-cache",
        "Connection": "keep-alive",
        "X-Accel-Buffering": "no",
    }


def test_chat_stream_works_with_real_graph_and_fake_nodes(monkeypatch):
    """真实 build_graph + LangGraph stream/updates 与 /chat 路由兼容。"""
    import app.agent.graph as graph_module
    from app.agent.graph import build_graph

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
                }
            ]
        },
    )
    monkeypatch.setattr(graph_module, "parse_params", lambda state: {})
    monkeypatch.setattr(
        graph_module,
        "retrieve_node",
        lambda state: {"docs": [], "citations": []},
    )
    monkeypatch.setattr(
        graph_module,
        "act_node",
        lambda state: {"tool_results": []},
    )
    monkeypatch.setattr(
        graph_module,
        "answer_node",
        lambda state: {"answer": "mock answer"},
    )

    config = Settings(
        _env_file=None,
        app_name="ResearchLens-Test",
        app_version="0.1.0",
        chat_timeout_seconds=5.0,
        chat_heartbeat_seconds=1.0,
        app_db_path=os.path.join(
            tempfile.mkdtemp(prefix="rl-chat-real-"),
            "app_state.db",
        ),
    )
    application = create_app(config, graph_factory=build_graph)
    client = TestClient(application)
    registered = client.post(
        "/auth/register",
        json={"username": "tester", "password": "secret1"},
    )
    assert registered.status_code == 201

    response = client.post("/chat", json={"question": "真实图流式测试"})

    assert response.status_code == 200
    events = [
        item for item in _parse_sse(response.text) if item["event"] != "comment"
    ]
    progress_nodes = [
        item["data"]["node"]
        for item in events
        if item["event"] == "progress"
    ]
    assert progress_nodes == [
        "prepare_turn",
        "router",
        "plan",
        "parse_params",
        "retrieve",
        "act",
        "answer",
        "verify",
    ]
    answer_event = next(
        item["data"] for item in events if item["event"] == "answer"
    )
    assert answer_event["answer"] == "mock answer"
    assert answer_event["verify_passed"] is True
    assert answer_event["retry_count"] == 0
    assert events[-1]["event"] == "done"


# ---------------------------------------------------------------------------
# 范围 / 合规固定回复（direct_reply）
# ---------------------------------------------------------------------------


def test_build_answer_payload_includes_direct_reply_only_when_true():
    """direct_reply 标记仅在状态为 True 时附加，普通回复保持原 payload。"""
    normal = build_answer_payload({}, thread_id="th-1")
    assert "direct_reply" not in normal

    direct = build_answer_payload(
        {
            "answer": "固定回复",
            "intent": "restricted",
            "direct_reply": True,
        },
        thread_id="th-2",
    )
    assert direct["direct_reply"] is True
    assert direct["intent"] == "restricted"
    assert direct["answer"] == "固定回复"


def test_chat_stream_direct_reply_events_and_payload():
    """范围/合规固定回复通过 SSE 返回：progress 含 direct_reply，answer 带标记。"""
    template = "抱歉，我不能提供买入/卖出建议、目标价或股价预测。"
    graph = _FakeGraph(
        updates=[
            {"prepare_turn": {}},
            {"router": {"intent": "restricted"}},
            {"direct_reply": {"answer": template}},
        ],
        final_state={
            "answer": template,
            "citations": [],
            "notices": [],
            "verify_passed": False,
            "retry_count": 0,
            "intent": "restricted",
            "direct_reply": True,
        },
    )
    client, _ = _make_client(graph)

    response = client.post("/chat", json={"question": "现在能买吗？"})

    assert response.status_code == 200
    events = [
        item
        for item in _parse_sse(response.text)
        if item["event"] != "comment"
    ]
    assert [item["event"] for item in events][0] == "start"
    assert [item["event"] for item in events][-2:] == ["answer", "done"]

    progress_nodes = [
        item["data"]["node"] for item in events if item["event"] == "progress"
    ]
    assert progress_nodes == ["prepare_turn", "router", "direct_reply"]

    answer_event = next(
        item for item in events if item["event"] == "answer"
    )
    assert answer_event["data"]["answer"] == template
    assert answer_event["data"]["intent"] == "restricted"
    assert answer_event["data"]["direct_reply"] is True
    assert answer_event["data"]["citations"] == []
    assert answer_event["data"]["notices"] == []
    assert answer_event["data"]["verify_passed"] is False


# ---------------------------------------------------------------------------
# 答案流式增量：reset / delta 事件
# ---------------------------------------------------------------------------

class _ScriptedStreamGraph(_FakeGraph):
    """按脚本在 graph.stream 迭代期间触发答案流事件的假图。

    每条脚本是 (action, value)：

    - ``reset``：调用当前答案流 ``reset()``；
    - ``delta``：调用当前答案流 ``emit(value)``；
    - ``yield``：产出节点 update chunk；
    - ``raise``：抛出异常（value 为异常对象）。
    """

    def __init__(self, script: list[tuple[str, Any]], **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.script = list(script)

    def stream(
        self,
        payload: dict[str, Any],
        config: dict[str, Any] | None = None,
        *,
        stream_mode: str | None = None,
    ):
        from app.agent.streaming import get_current_answer_stream

        self.stream_calls.append(
            {
                "payload": payload,
                "config": config,
                "stream_mode": stream_mode,
            }
        )
        answer_stream = get_current_answer_stream()
        assert answer_stream is not None

        def generator():
            for action, value in self.script:
                if action == "reset":
                    answer_stream.reset()
                elif action == "delta":
                    answer_stream.emit(value)
                elif action == "yield":
                    yield value
                elif action == "raise":
                    raise value

        return generator()


def _answer_stream_updates() -> list[dict[str, Any]]:
    """覆盖最小节点进度的 updates 列表。"""
    return [
        {"router": {"intent": "fact"}},
        {"answer": {"answer": "第一段第二段 [1]"}},
        {
            "verify": {
                "verify_passed": True,
                "verify_errors": [],
                "retry_target": "",
            }
        },
    ]


def test_chat_stream_emits_reset_and_delta_events():
    """流式响应包含 reset（scope=answer）与递增 seq 的 delta，answer 仍为权威结果。"""
    router_update, answer_update, verify_update = _answer_stream_updates()
    graph = _ScriptedStreamGraph(
        [
            ("yield", router_update),
            ("reset", None),
            ("delta", "第一段"),
            ("delta", "第二段"),
            ("yield", answer_update),
            ("yield", verify_update),
        ],
        final_state={
            "answer": "第一段第二段 [1]",
            "citations": [],
            "notices": [],
            "verify_passed": True,
            "retry_count": 0,
            "intent": "fact",
        },
    )
    client, _ = _make_client(graph)

    response = client.post("/chat", json={"question": "流式事件测试"})

    assert response.status_code == 200
    events = [
        item for item in _parse_sse(response.text) if item["event"] != "comment"
    ]
    names = [item["event"] for item in events]
    assert names[0] == "start"
    assert names[-2:] == ["answer", "done"]
    assert names.count("reset") == 1
    assert names.count("delta") == 2
    assert names.index("reset") < names.index("delta") < names.index("answer")

    reset_event = next(item for item in events if item["event"] == "reset")
    assert reset_event["data"] == {"scope": "answer"}
    delta_events = [item for item in events if item["event"] == "delta"]
    assert [item["data"] for item in delta_events] == [
        {"seq": 1, "text": "第一段"},
        {"seq": 2, "text": "第二段"},
    ]
    answer_event = next(item for item in events if item["event"] == "answer")
    assert answer_event["data"]["answer"] == "第一段第二段 [1]"
    assert answer_event["data"]["verify_passed"] is True


def test_chat_stream_verify_retry_resets_delta_sequence():
    """verify 重试时再次发送 reset，客户端应清空旧草稿且 delta seq 重新计数。"""
    router_update, answer_update, verify_update = _answer_stream_updates()
    graph = _ScriptedStreamGraph(
        [
            ("yield", router_update),
            ("reset", None),
            ("delta", "旧草稿"),
            ("yield", {"verify": {"verify_passed": False, "verify_errors": ["x"], "retry_target": "act"}}),
            ("yield", {"prepare_retry": {"retry_count": 1, "retry_target": "act"}}),
            ("reset", None),
            ("delta", "新草稿一"),
            ("delta", "新草稿二"),
            ("yield", answer_update),
            ("yield", verify_update),
        ],
        final_state={
            "answer": "新草稿一新草稿二 [1]",
            "citations": [],
            "notices": [],
            "verify_passed": True,
            "retry_count": 1,
            "intent": "fact",
        },
    )
    client, _ = _make_client(graph)

    response = client.post("/chat", json={"question": "重试流式测试"})

    assert response.status_code == 200
    events = [
        item for item in _parse_sse(response.text) if item["event"] != "comment"
    ]
    stream_events = [
        item for item in events if item["event"] in ("reset", "delta")
    ]
    assert [item["event"] for item in stream_events] == [
        "reset",
        "delta",
        "reset",
        "delta",
        "delta",
    ]
    assert [item["data"] for item in stream_events if item["event"] == "reset"] == [
        {"scope": "answer"},
        {"scope": "answer"},
    ]
    assert [item["data"] for item in stream_events if item["event"] == "delta"] == [
        {"seq": 1, "text": "旧草稿"},
        {"seq": 1, "text": "新草稿一"},
        {"seq": 2, "text": "新草稿二"},
    ]
    answer_event = next(item for item in events if item["event"] == "answer")
    assert answer_event["data"]["answer"] == "新草稿一新草稿二 [1]"
    assert answer_event["data"]["retry_count"] == 1
    assert answer_event["data"]["verify_passed"] is True
    assert events.count({"event": "answer", "data": answer_event["data"]}) == 1


def test_chat_stream_direct_reply_has_no_reset_or_delta_events():
    """范围/合规固定回复不经过 compose，不产生 reset / delta 事件。"""
    graph = _FakeGraph(
        updates=[{"router": {"intent": "chitchat"}}],
        final_state={
            "answer": "你好，我是 ResearchLens。",
            "citations": [],
            "notices": [],
            "verify_passed": False,
            "retry_count": 0,
            "intent": "chitchat",
            "direct_reply": True,
        },
    )
    client, _ = _make_client(graph)

    response = client.post("/chat", json={"question": "你好"})

    assert response.status_code == 200
    events = [
        item for item in _parse_sse(response.text) if item["event"] != "comment"
    ]
    assert not any(
        item["event"] in ("reset", "delta") for item in events
    )
    answer_event = next(item for item in events if item["event"] == "answer")
    assert answer_event["data"]["direct_reply"] is True


def test_chat_stream_real_graph_with_streaming_compose(monkeypatch):
    """真实 compose + 假 stream_llm：/chat 捕获正文增量并在最终 answer 拼装完整结构。"""
    import app.agent.graph as graph_module
    from app.agent.graph import build_graph
    from app.agent.nodes import compose as compose_module
    from app.llm import LLMResponse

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
                }
            ]
        },
    )
    monkeypatch.setattr(graph_module, "parse_params", lambda state: {})
    monkeypatch.setattr(
        graph_module,
        "retrieve_node",
        lambda state: {"docs": [], "citations": []},
    )
    monkeypatch.setattr(
        graph_module,
        "act_node",
        lambda state: {"tool_results": []},
    )
    monkeypatch.setattr(
        graph_module,
        "verify_node",
        lambda state: {
            "verify_passed": True,
            "verify_errors": [],
            "retry_target": "",
        },
    )
    prompts: list[str] = []

    def fake_stream_llm(prompt: str, *, on_delta=None) -> LLMResponse:
        prompts.append(prompt)
        assert callable(on_delta)
        on_delta("流式")
        on_delta("正文")
        return LLMResponse(
            content="流式正文",
            model="fake-stream-model",
            usage={"prompt_tokens": 5, "completion_tokens": 2, "total_tokens": 7},
            latency_ms=2.0,
        )

    monkeypatch.setattr(compose_module, "stream_llm", fake_stream_llm)
    config = Settings(
        _env_file=None,
        app_name="ResearchLens-Test",
        app_version="0.1.0",
        chat_timeout_seconds=5.0,
        chat_heartbeat_seconds=1.0,
        app_db_path=os.path.join(
            tempfile.mkdtemp(prefix="rl-chat-stream-compose-"),
            "app_state.db",
        ),
    )
    application = create_app(config, graph_factory=build_graph)
    client = TestClient(application)
    registered = client.post(
        "/auth/register",
        json={"username": "tester", "password": "secret1"},
    )
    assert registered.status_code == 201

    response = client.post("/chat", json={"question": "真实流式 compose 测试"})

    assert response.status_code == 200
    events = [
        item for item in _parse_sse(response.text) if item["event"] != "comment"
    ]
    deltas = [
        item["data"] for item in events if item["event"] == "delta"
    ]
    assert deltas == [
        {"seq": 1, "text": "流式"},
        {"seq": 2, "text": "正文"},
    ]
    assert len(prompts) == 1
    assert "真实流式 compose 测试" in prompts[0]
    answer_event = next(item for item in events if item["event"] == "answer")
    answer_text = answer_event["data"]["answer"]
    assert answer_text.startswith("流式正文")
    assert "免责声明：" in answer_text
    assert answer_event["data"]["verify_passed"] is True
    assert events[-1]["event"] == "done"


# ---------------------------------------------------------------------------
# 跨会话长期记忆接入
# ---------------------------------------------------------------------------

def _user_id_for(application: Any, username: str = "tester") -> str:
    """从应用状态库查询测试用户 ID。"""
    from app.storage.app_db import get_user_by_username

    user = get_user_by_username(
        application.state.settings.app_db_path,
        username,
    )
    assert user is not None
    return user["user_id"]


def test_chat_memory_command_executes_store_and_passes_reply(monkeypatch):
    """显式记忆指令在路由层执行，回复通过 memory_command_reply 送入图。"""
    graph = _FakeGraph(
        updates=[],
        final_state={
            "answer": "已记住偏好（输出格式）：回答先给结论，保持简洁。",
            "citations": [],
            "notices": [],
            "verify_passed": False,
            "retry_count": 0,
            "intent": "",
            "direct_reply": True,
        },
    )
    client, application = _make_client(graph)
    user_id = _user_id_for(application)

    response = client.post(
        "/chat",
        json={"question": "记住：回答先给结论，保持简洁"},
    )

    assert response.status_code == 200
    payload = graph.stream_calls[0]["payload"]
    assert payload["memory_command_reply"] == (
        "已记住偏好（输出格式）：回答先给结论，保持简洁。"
    )
    # 指令写入后本轮加载到的长期记忆已包含新偏好。
    assert "回答先给结论，保持简洁" in payload["long_term_memory"]
    records = application.state.memory_store.list_memories(
        user_id,
        kind="preference",
    )
    assert len(records) == 1
    assert records[0]["key"] == "output_format"
    assert records[0]["content"] == "回答先给结论，保持简洁"
    # 指令回复本身不写入历史分析记忆。
    assert application.state.memory_store.list_memories(
        user_id,
        kind="analysis",
    ) == []


def test_chat_loads_long_term_memory_and_saves_analysis(monkeypatch):
    """普通问答：payload 注入长期记忆上下文，成功回答后自动保存分析摘要。"""
    final_state = {
        "question": "中国神华 2025 年 ROE 是多少？",
        "code": "601088",
        "time_scope": {
            "mode": "explicit",
            "years": [2025],
            "periods": ["2025-12-31"],
            "assumption": "",
        },
        "answer": (
            "中国神华 2025 年 ROE 为 10.32%。\n\n"
            "**参考引用**\n[1] 中国神华《2025年年度报告》第 9 页（doc_id: doc-1）"
        ),
        "citations": [
            {
                "doc_id": "doc-1",
                "company_name": "中国神华",
                "report_year": 2025,
                "page": 9,
                "text": "公告原文",
            }
        ],
        "notices": [],
        "verify_passed": True,
        "retry_count": 0,
        "intent": "fact",
        "trace_id": "trace-memory-1",
    }
    graph = _FakeGraph(updates=_default_updates(), final_state=final_state)
    client, application = _make_client(graph)
    user_id = _user_id_for(application)
    store = application.state.memory_store
    store.upsert_preference(user_id, "output_format", "回答先给结论，保持简洁")
    store.save_analysis(
        user_id,
        code="600519",
        company_name="贵州茅台",
        period="2025-12-31",
        question="贵州茅台营业收入是多少？",
        conclusion="营业收入约 1,700 亿元。",
    )

    response = client.post(
        "/chat",
        json={"question": "中国神华 2025 年 ROE 是多少？"},
    )

    assert response.status_code == 200
    call = graph.stream_calls[0]
    memory_context = call["payload"]["long_term_memory"]
    assert "用户偏好：" in memory_context
    assert "输出格式：回答先给结论，保持简洁" in memory_context
    assert "历史分析摘要：" in memory_context
    assert "贵州茅台(600519) 2025-12-31" in memory_context
    assert call["payload"]["memory_command_reply"] == ""

    analysis_records = store.list_memories(user_id, kind="analysis")
    assert len(analysis_records) == 2
    saved = next(
        item
        for item in analysis_records
        if item["code"] == "601088"
    )
    assert saved["question"] == "中国神华 2025 年 ROE 是多少？"
    assert saved["company_name"] == "中国神华"
    assert saved["period"] == "2025-12-31"
    assert saved["content"] == "中国神华 2025 年 ROE 为 10.32%。"
    assert saved["trace_id"] == "trace-memory-1"
    assert saved["session_id"] == call["config"]["configurable"]["thread_id"]
    assert saved["citations"] == [
        {
            "doc_id": "doc-1",
            "company_name": "中国神华",
            "report_year": 2025,
            "page": 9,
        }
    ]


@pytest.mark.parametrize(
    "overrides",
    [
        {"verify_passed": False},
        {"direct_reply": True},
        {"answer": ""},
    ],
    ids=["verify-failed", "direct-reply", "empty-answer"],
)
def test_chat_does_not_save_analysis_for_ineligible_answers(
    monkeypatch,
    overrides,
):
    """未通过校验、固定回复或空答案不会写入历史分析记忆。"""
    final_state = {
        "question": "测试问题",
        "code": "601088",
        "answer": "示例结论。",
        "citations": [],
        "notices": [],
        "verify_passed": True,
        "retry_count": 0,
        "intent": "fact",
    }
    final_state.update(overrides)
    graph = _FakeGraph(updates=[], final_state=final_state)
    client, application = _make_client(graph)
    user_id = _user_id_for(application)

    response = client.post("/chat", json={"question": "测试问题"})

    assert response.status_code == 200
    assert application.state.memory_store.list_memories(user_id) == []


def test_chat_memory_disabled_does_not_load_save_or_execute():
    """关闭长期记忆时：不加载上下文、不执行指令、不保存分析摘要。"""
    final_state = {
        "question": "中国神华 2025 年 ROE 是多少？",
        "code": "601088",
        "answer": "ROE 为 10.32%。",
        "citations": [],
        "notices": [],
        "verify_passed": True,
        "retry_count": 0,
        "intent": "fact",
    }
    graph = _FakeGraph(updates=[], final_state=final_state)
    client, application = _make_client(graph, memory_enabled=False)
    user_id = _user_id_for(application)
    application.state.memory_store.upsert_preference(
        user_id,
        "output_format",
        "回答简洁",
    )

    response = client.post(
        "/chat",
        json={"question": "记住：关注 ROE 和毛利率"},
    )

    assert response.status_code == 200
    payload = graph.stream_calls[0]["payload"]
    assert payload["long_term_memory"] == ""
    assert payload["memory_command_reply"] == ""
    # 指令未执行；也没有自动保存分析摘要（verify 通过但入口未开启记忆存储）。
    records = application.state.memory_store.list_memories(user_id)
    assert [item["content"] for item in records] == ["回答简洁"]


def test_chat_memory_command_store_failure_returns_fallback_reply(monkeypatch):
    """记忆指令执行异常时返回固定失败回复并继续走图，不产生 500。"""

    def fail_execute(*args, **kwargs):
        raise RuntimeError("数据库锁定")

    monkeypatch.setattr(chat_module, "execute_memory_command", fail_execute)
    graph = _FakeGraph(updates=[])
    client, _ = _make_client(graph)

    response = client.post("/chat", json={"question": "记住：回答简洁"})

    assert response.status_code == 200
    payload = graph.stream_calls[0]["payload"]
    assert payload["memory_command_reply"] == "长期记忆操作失败，请稍后重试。"


def test_long_term_memory_helpers_are_best_effort(caplog):
    """长期记忆读取/保存失败只记 warning，不向外抛异常。"""
    class _BrokenStore:
        def list_memories(self, *args, **kwargs):
            raise RuntimeError("读取失败")

        def save_analysis(self, *args, **kwargs):
            raise RuntimeError("写入失败")

    with caplog.at_level("WARNING", logger="app.api.chat"):
        assert chat_module.load_long_term_memory_context(_BrokenStore(), "u1") == ""
        assert chat_module.save_analysis_memory_best_effort(
            _BrokenStore(),
            "u1",
            "chat-1",
            {
                "question": "问题",
                "code": "601088",
                "answer": "结论。",
                "verify_passed": True,
                "direct_reply": False,
            },
        ) is False

    assert chat_module.load_long_term_memory_context(None, "u1") == ""
    assert chat_module.load_long_term_memory_context(_BrokenStore(), None) == ""
    assert chat_module.save_analysis_memory_best_effort(None, "u1", "c", {}) is False
    messages = [record.message for record in caplog.records]
    assert any("读取长期记忆上下文失败" in message for message in messages)
    assert any("保存长期分析记忆失败" in message for message in messages)


def test_chat_memory_command_with_real_graph_returns_direct_reply(
    monkeypatch,
    tmp_path,
):
    """真实 build_graph：记忆指令只经过 prepare_turn → direct_reply 并写入会话历史。"""
    import app.agent.graph as graph_module
    from app.agent.graph import build_graph

    def fail(*args, **kwargs):
        raise AssertionError("记忆指令不应触达投研节点")

    for name in (
        "router",
        "plan_node",
        "parse_params",
        "retrieve_node",
        "act_node",
        "answer_node",
        "verify_node",
    ):
        monkeypatch.setattr(graph_module, name, fail)
    config = Settings(
        _env_file=None,
        app_name="ResearchLens-Test",
        app_version="0.1.0",
        chat_timeout_seconds=5.0,
        chat_heartbeat_seconds=1.0,
        app_db_path=os.path.join(str(tmp_path), "app_state.db"),
    )
    application = create_app(config, graph_factory=build_graph)
    client = TestClient(application)
    registered = client.post(
        "/auth/register",
        json={"username": "memoryuser", "password": "secret1"},
    )
    assert registered.status_code == 201

    response = client.post(
        "/chat",
        json={"question": "记住：回答先给结论，保持简洁"},
    )

    assert response.status_code == 200
    events = [
        item for item in _parse_sse(response.text) if item["event"] != "comment"
    ]
    progress_nodes = [
        item["data"]["node"]
        for item in events
        if item["event"] == "progress"
    ]
    assert progress_nodes == ["prepare_turn", "direct_reply"]
    answer_event = next(
        item["data"] for item in events if item["event"] == "answer"
    )
    assert answer_event["direct_reply"] is True
    assert answer_event["answer"] == "已记住偏好（输出格式）：回答先给结论，保持简洁。"
    assert answer_event["verify_passed"] is False

    user_id = _user_id_for(application, "memoryuser")
    records = application.state.memory_store.list_memories(
        user_id,
        kind="preference",
    )
    assert len(records) == 1
    assert records[0]["content"] == "回答先给结论，保持简洁"

    # 会话历史包含本轮用户问题与固定回复。
    sessions = client.get("/sessions").json()["sessions"]
    assert len(sessions) == 1
    detail = client.get(f"/sessions/{sessions[0]['session_id']}").json()
    contents = [item["content"] for item in detail["messages"]]
    assert "记住：回答先给结论，保持简洁" in contents
    assert "已记住偏好（输出格式）：回答先给结论，保持简洁。" in contents
