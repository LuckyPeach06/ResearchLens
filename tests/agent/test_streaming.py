"""答案流式增量上下文测试。

覆盖：

1. ``capture_answer_stream`` 设置与恢复当前上下文、支持嵌套；
2. ``AnswerStream.reset`` / ``emit`` 的事件分发、空文本忽略与参数校验；
3. 回调异常隔离（只记 warning，不抛出）；
4. 不同线程的答案流上下文互相隔离。
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import pytest

from app.agent.streaming import (
    STREAM_EVENT_DELTA,
    STREAM_EVENT_RESET,
    AnswerStream,
    AnswerStreamEvent,
    capture_answer_stream,
    get_current_answer_stream,
)


def test_capture_sets_and_restores_current_answer_stream():
    """进入上下文可获取 AnswerStream，退出后恢复为 None。"""
    events: list[AnswerStreamEvent] = []
    assert get_current_answer_stream() is None

    with capture_answer_stream(events.append) as stream:
        assert isinstance(stream, AnswerStream)
        assert get_current_answer_stream() is stream
        stream.reset()
        stream.emit("你好")
        stream.emit("")
        stream.emit(None)  # type: ignore[arg-type]
        stream.emit("世界")

    assert get_current_answer_stream() is None
    assert events == [
        AnswerStreamEvent(kind=STREAM_EVENT_RESET),
        AnswerStreamEvent(kind=STREAM_EVENT_DELTA, text="你好"),
        AnswerStreamEvent(kind=STREAM_EVENT_DELTA, text="世界"),
    ]


def test_capture_supports_nested_contexts_and_restores_outer():
    """嵌套捕获时内层事件走内层回调，退出后恢复外层上下文。"""
    outer_events: list[AnswerStreamEvent] = []
    inner_events: list[AnswerStreamEvent] = []

    with capture_answer_stream(outer_events.append) as outer:
        outer.emit("外层1")
        with capture_answer_stream(inner_events.append) as inner:
            inner.emit("内层")
            assert get_current_answer_stream() is inner
        assert get_current_answer_stream() is outer
        outer.emit("外层2")

    assert outer_events == [
        AnswerStreamEvent(kind=STREAM_EVENT_DELTA, text="外层1"),
        AnswerStreamEvent(kind=STREAM_EVENT_DELTA, text="外层2"),
    ]
    assert inner_events == [
        AnswerStreamEvent(kind=STREAM_EVENT_DELTA, text="内层"),
    ]
    assert get_current_answer_stream() is None


def test_capture_restores_context_when_exception_escapes():
    """上下文内抛异常时仍然恢复上一个上下文。"""
    with pytest.raises(RuntimeError, match="boom"):
        with capture_answer_stream(lambda event: None):
            assert get_current_answer_stream() is not None
            raise RuntimeError("boom")

    assert get_current_answer_stream() is None


def test_answer_stream_rejects_non_callable_callback():
    """on_event 必须是可调用对象。"""
    with pytest.raises(ValueError, match="on_event"):
        AnswerStream("not-callable")  # type: ignore[arg-type]


def test_answer_stream_callback_error_is_isolated(caplog):
    """回调抛异常时只记录 warning，不向 compose 抛出且不阻止后续事件。"""
    calls: list[str] = []

    def flaky(event: AnswerStreamEvent) -> None:
        calls.append(event.kind)
        if event.kind == STREAM_EVENT_RESET:
            raise RuntimeError("渲染失败")
        if event.text == "坏块":
            raise ValueError("回调失败")

    stream = AnswerStream(flaky)

    with caplog.at_level("WARNING", logger="app.agent.streaming"):
        stream.reset()
        stream.emit("坏块")
        stream.emit("好块")

    assert calls == ["reset", "delta", "delta"]
    warnings = [
        record.message
        for record in caplog.records
        if "答案流事件回调失败" in record.message
    ]
    assert len(warnings) == 2


def test_answer_stream_context_is_isolated_per_thread():
    """不同线程可各自捕获答案流，事件不会串到其他线程。"""
    results: dict[str, list[AnswerStreamEvent]] = {}

    def worker(name: str) -> None:
        captured: list[AnswerStreamEvent] = []
        with capture_answer_stream(captured.append):
            stream = get_current_answer_stream()
            assert stream is not None
            stream.reset()
            stream.emit(f"{name}-1")
            stream.emit(f"{name}-2")
        results[name] = captured

    with ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(worker, ["t1", "t2"]))

    for name in ("t1", "t2"):
        assert results[name] == [
            AnswerStreamEvent(kind=STREAM_EVENT_RESET),
            AnswerStreamEvent(kind=STREAM_EVENT_DELTA, text=f"{name}-1"),
            AnswerStreamEvent(kind=STREAM_EVENT_DELTA, text=f"{name}-2"),
        ]
    assert get_current_answer_stream() is None
