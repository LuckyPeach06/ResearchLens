"""多轮对话演示脚本测试。

全部使用假图（FakeGraph）离线测试，不访问真实 LLM、数据库或检索服务。
覆盖：

1. 命令行参数解析（默认值、自定义问题、互斥参数）；
2. 单轮输出格式、引用格式化与调试信息；
3. 剧本模式：同一 thread_id 连续调用、默认 3 轮、校验失败与异常退出码；
4. 交互模式：连续输入、空行跳过、/state、/new、/help、/exit、
   单轮异常后继续、EOF 退出。
"""

from __future__ import annotations

import json

import pytest

import scripts.demo.demo_chat as demo_chat
from scripts.demo.demo_chat import (
    DEFAULT_QUESTIONS,
    DEFAULT_THREAD_ID,
    format_citations,
    format_state_debug,
    format_turn_output,
    main,
    parse_args,
    run_interactive,
    run_questions,
)


def _state(
    question: str = "测试问题",
    *,
    answer: str | None = None,
    verify_passed: bool = True,
    verify_errors: list[str] | None = None,
    citations: list[dict] | None = None,
) -> dict:
    """构造一轮最小可展示状态，字段均带稳定默认值。"""
    if answer is None:
        answer = f"[答案] {question}"
    if citations is None:
        citations = [
            {
                "doc_id": "doc-1",
                "page": 42,
                "company_name": "中国神华",
                "report_year": 2025,
            }
        ]
    return {
        "question": question,
        "answer": answer,
        "intent": "fact",
        "verify_passed": verify_passed,
        "verify_errors": verify_errors or [],
        "retry_count": 0,
        "retry_target": "",
        "citations": citations,
        "docs": [{"doc_id": "doc-1", "page": 42, "text": "原文"}],
        "plan": [
            {"step": "retrieve", "tool": "search_disclosures", "reason": "检索"},
            {"step": "act", "tool": "get_financials", "reason": "财务"},
            {"step": "compose", "tool": None, "reason": "生成"},
        ],
        "tool_results": [
            {"tool": "get_financials", "status": "ok", "result": {}},
            {"tool": "calc_metrics", "status": "error", "result": None},
        ],
        "notices": ["检索结果有限"],
        "memory_summary": "",
        "messages": [object(), object()],
        "usage": {
            "prompt_tokens": 100,
            "completion_tokens": 20,
            "total_tokens": 120,
        },
    }


class FakeGraph:
    """模拟 LangGraph 编译后的图：记录调用并按问题返回状态或抛错。"""

    def __init__(
        self,
        *,
        responses: list[dict] | None = None,
        error_on: set[str] | None = None,
    ) -> None:
        self.calls: list[tuple[dict, dict]] = []
        self._responses = list(responses) if responses is not None else None
        self._error_on = set(error_on or ())

    def invoke(self, payload: dict, config: dict | None = None) -> dict:
        self.calls.append((payload, config or {}))
        question = payload.get("question", "")
        if question in self._error_on:
            raise RuntimeError(f"模拟失败：{question}")
        if self._responses is not None:
            if not self._responses:
                raise AssertionError("FakeGraph 预置响应已用完")
            return self._responses.pop(0)
        return _state(question)


def _input_from(items: list[str]):
    """构造按列表顺序返回文本的 input_fn，列表耗尽后抛 EOFError。"""
    iterator = iter(items)

    def fake_input(prompt: str) -> str:
        try:
            return next(iterator)
        except StopIteration as exc:
            raise EOFError from exc

    return fake_input


# ---------------------------------------------------------------------------
# 参数解析
# ---------------------------------------------------------------------------

def test_parse_args_defaults():
    """无参数时：默认 thread_id、非交互、无自定义问题、非 verbose。"""
    args = parse_args([])

    assert args.thread_id == DEFAULT_THREAD_ID
    assert args.interactive is False
    assert args.question is None
    assert args.verbose is False


def test_parse_args_custom_questions_and_thread():
    """--question 可重复并按顺序收集，--thread-id 与 --verbose 生效。"""
    args = parse_args(
        [
            "--question",
            "问题一",
            "--question",
            "问题二",
            "--thread-id",
            "custom-thread",
            "--verbose",
        ]
    )

    assert args.question == ["问题一", "问题二"]
    assert args.thread_id == "custom-thread"
    assert args.verbose is True
    assert args.interactive is False


def test_parse_args_rejects_interactive_with_question():
    """交互模式与自定义问题互斥，同时传入时 argparse 以退出码 2 结束。"""
    with pytest.raises(SystemExit) as exc_info:
        parse_args(["--interactive", "--question", "问题"])

    assert exc_info.value.code == 2


# ---------------------------------------------------------------------------
# 输出格式化
# ---------------------------------------------------------------------------

def test_format_citations_renders_full_and_placeholder_metadata():
    """引用按列表编号输出，缺失字段使用占位文案。"""
    citations = [
        {
            "doc_id": "doc-1",
            "page": 42,
            "company_name": "中国神华",
            "report_year": 2025,
        },
        {"doc_id": None, "page": None, "company_name": "", "report_year": None},
    ]

    assert format_citations(citations) == (
        "[1] 中国神华《2025年年度报告》第 42 页（doc_id: doc-1）\n"
        "[2] 公司《年度报告》第 未知 页（doc_id: 未知）"
    )
    assert format_citations([]) == "（无）"
    assert format_citations(None) == "（无）"
    assert format_citations("bad") == "（无）"  # type: ignore[arg-type]


def test_format_turn_output_without_verbose():
    """默认输出包含轮次、问题、状态行、回答与引用，不含调试信息。"""
    state = _state("中国神华 ROE 多少？", answer="ROE 为 20% [1]。")

    output = format_turn_output(
        2,
        "中国神华 ROE 多少？",
        state,
        elapsed_ms=1500.0,
    )

    assert "第 2 轮" in output
    assert "用户：中国神华 ROE 多少？" in output
    assert (
        "意图：fact | 校验：通过 | 重试：0 | 引用：1 条 | 耗时：1.50s"
        in output
    )
    assert "---------- 回答 ----------\nROE 为 20% [1]。" in output
    assert (
        "---------- 引用 ----------\n"
        "[1] 中国神华《2025年年度报告》第 42 页（doc_id: doc-1）"
        in output
    )
    assert "调试信息" not in output


def test_format_turn_output_handles_missing_fields_and_failed_verify():
    """缺失回答/引用和校验失败时使用占位与“未通过”状态，不抛异常。"""
    output = format_turn_output(
        1,
        "问题",
        {"verify_passed": False, "verify_errors": ["引用越界"]},
    )

    assert "校验：未通过" in output
    assert "引用：0 条" in output
    assert "（无答案）" in output
    assert "（无）" in output
    assert "耗时" not in output


def test_format_state_debug_includes_all_diagnostics():
    """调试信息包含意图、计划工具、片段/工具统计、提示、摘要、消息与 usage。"""
    state = _state(question="问题")
    state["verify_errors"] = []
    state["memory_summary"] = "用户关注 ROE"
    state["notices"] = ["提示一", "提示二"]

    debug = format_state_debug(state)

    assert "意图：fact" in debug
    assert "计划工具：search_disclosures, get_financials" in debug
    assert "检索片段：1 条" in debug
    assert "工具调用：2 条（ok=1, error=1）" in debug
    assert "校验错误：无" in debug
    assert "提示：提示一；提示二" in debug
    assert "历史摘要：用户关注 ROE" in debug
    assert "消息数：2" in debug
    expected_usage = json.dumps(state["usage"], ensure_ascii=False, sort_keys=True)
    assert f"Usage：{expected_usage}" in debug


def test_format_state_debug_handles_empty_state():
    """空状态输出占位文案，不抛异常。"""
    debug = format_state_debug({})

    assert "意图：未知" in debug
    assert "计划工具：无" in debug
    assert "检索片段：0 条" in debug
    assert "工具调用：无" in debug
    assert "校验错误：无" in debug
    assert "提示：无" in debug
    assert "历史摘要：无" in debug
    assert "消息数：0" in debug
    assert "Usage：无" in debug


# ---------------------------------------------------------------------------
# 剧本模式
# ---------------------------------------------------------------------------

def test_run_questions_uses_same_thread_and_prints_each_turn():
    """多轮问题共用同一 thread_id，每轮仅传 question，输出按顺序收集。"""
    graph = FakeGraph()
    outputs: list[str] = []

    results = run_questions(
        graph,
        ["第一问", "第二问"],
        "thread-1",
        printer=outputs.append,
    )

    assert len(results) == 2
    assert len(outputs) == 2
    assert "第 1 轮" in outputs[0]
    assert "第一问" in outputs[0]
    assert "第 2 轮" in outputs[1]
    assert "第二问" in outputs[1]

    assert [payload for payload, _ in graph.calls] == [
        {"question": "第一问"},
        {"question": "第二问"},
    ]
    assert [config for _, config in graph.calls] == [
        {"configurable": {"thread_id": "thread-1"}},
        {"configurable": {"thread_id": "thread-1"}},
    ]


def test_main_runs_default_three_turn_scenario(monkeypatch, capsys):
    """默认无参数时执行内置 3 轮剧本，全部校验通过返回 0。"""
    graph = FakeGraph()
    build_kwargs: dict = {}

    def fake_build_graph(**kwargs):
        build_kwargs.update(kwargs)
        return graph

    monkeypatch.setattr(demo_chat, "build_graph", fake_build_graph)

    exit_code = main([])

    captured = capsys.readouterr()
    assert exit_code == 0
    assert build_kwargs == {"trace_enabled": True}
    assert [payload["question"] for payload, _ in graph.calls] == list(
        DEFAULT_QUESTIONS
    )
    assert all(
        config == {"configurable": {"thread_id": DEFAULT_THREAD_ID}}
        for _, config in graph.calls
    )
    for index in range(1, 4):
        assert f"第 {index} 轮" in captured.out
    assert "共完成 3 轮，校验通过 3/3" in captured.out


def test_main_runs_custom_questions_with_thread_and_verbose(monkeypatch, capsys):
    """自定义 --question 按顺序执行，--thread-id 与 --verbose 生效。"""
    graph = FakeGraph()
    monkeypatch.setattr(demo_chat, "build_graph", lambda **kwargs: graph)

    exit_code = main(
        [
            "--question",
            "自定义一",
            "--question",
            "自定义二",
            "--thread-id",
            "custom",
            "--verbose",
        ]
    )

    captured = capsys.readouterr()
    assert exit_code == 0
    assert [payload["question"] for payload, _ in graph.calls] == [
        "自定义一",
        "自定义二",
    ]
    assert all(
        config == {"configurable": {"thread_id": "custom"}}
        for _, config in graph.calls
    )
    assert "调试信息" in captured.out
    assert "历史摘要：" in captured.out
    assert "共完成 2 轮，校验通过 2/2" in captured.out


def test_main_returns_1_when_any_turn_fails_verification(monkeypatch, capsys):
    """存在最终校验未通过的轮次时返回 1，并打印失败轮次与原因。"""
    failed_state = _state(
        "第二问",
        verify_passed=False,
        verify_errors=["引用编号 [9] 超出范围"],
    )
    graph = FakeGraph(
        responses=[
            _state("第一问"),
            failed_state,
            _state("第三问"),
        ]
    )
    monkeypatch.setattr(demo_chat, "build_graph", lambda **kwargs: graph)

    exit_code = main([])

    captured = capsys.readouterr()
    assert exit_code == 1
    assert "共完成 3 轮，校验通过 2/3" in captured.out
    assert "第 2 轮校验未通过：引用编号 [9] 超出范围" in captured.out


def test_main_returns_1_when_graph_raises(monkeypatch, capsys):
    """图执行异常时打印友好错误到 stderr 并返回 1。"""
    graph = FakeGraph(error_on={"失败问题"})
    monkeypatch.setattr(demo_chat, "build_graph", lambda **kwargs: graph)

    exit_code = main(["--question", "失败问题"])

    captured = capsys.readouterr()
    assert exit_code == 1
    assert "运行失败：RuntimeError: 模拟失败：失败问题" in captured.err


def test_main_interactive_delegates_to_run_interactive(monkeypatch):
    """--interactive 调用 run_interactive，并透传 thread_id 与 verbose。"""
    graph = FakeGraph()
    monkeypatch.setattr(demo_chat, "build_graph", lambda **kwargs: graph)
    captured: dict[str, object] = {}

    def fake_run_interactive(graph_arg, **kwargs):
        captured["graph"] = graph_arg
        captured.update(kwargs)
        return 0

    monkeypatch.setattr(demo_chat, "run_interactive", fake_run_interactive)

    exit_code = main(["--interactive", "--thread-id", "t-1", "--verbose"])

    assert exit_code == 0
    assert captured == {
        "graph": graph,
        "thread_id": "t-1",
        "verbose": True,
    }


# ---------------------------------------------------------------------------
# 交互模式
# ---------------------------------------------------------------------------

def test_run_interactive_commands_and_new_session():
    """支持空行跳过、/state、/new 切换会话、/help 与 /exit。"""
    graph = FakeGraph()
    outputs: list[str] = []

    exit_code = run_interactive(
        graph,
        thread_id="interactive-demo",
        input_fn=_input_from(
            [
                "问题一",
                "",
                "/state",
                "/new",
                "/help",
                "问题二",
                "/exit",
            ]
        ),
        printer=outputs.append,
    )

    assert exit_code == 0
    assert [payload["question"] for payload, _ in graph.calls] == [
        "问题一",
        "问题二",
    ]
    assert [config for _, config in graph.calls] == [
        {"configurable": {"thread_id": "interactive-demo"}},
        {"configurable": {"thread_id": "interactive-demo-1"}},
    ]

    output_text = "\n".join(outputs)
    assert "当前会话：interactive-demo" in output_text
    assert "已开启新会话：interactive-demo-1" in output_text
    assert "可用命令：" in output_text
    assert "调试信息" in output_text
    assert output_text.count("第 1 轮") == 2
    assert "已退出" in output_text


def test_run_interactive_state_before_any_question():
    """/state 在没有对话记录时输出明确提示。"""
    outputs: list[str] = []

    exit_code = run_interactive(
        FakeGraph(),
        input_fn=_input_from(["/state", "/quit"]),
        printer=outputs.append,
    )

    assert exit_code == 0
    assert "当前会话还没有对话记录。" in "\n".join(outputs)


def test_run_interactive_continues_after_turn_error():
    """单轮异常打印错误后继续等待下一轮输入。"""
    graph = FakeGraph(error_on={"坏问题"})
    outputs: list[str] = []

    exit_code = run_interactive(
        graph,
        thread_id="err-demo",
        input_fn=_input_from(["坏问题", "好问题", "/exit"]),
        printer=outputs.append,
    )

    assert exit_code == 0
    assert [payload["question"] for payload, _ in graph.calls] == [
        "坏问题",
        "好问题",
    ]
    output_text = "\n".join(outputs)
    assert "本轮处理失败：RuntimeError: 模拟失败：坏问题" in output_text
    assert "第 1 轮" in output_text
    assert "好问题" in output_text


def test_run_interactive_exits_gracefully_on_eof():
    """输入流结束（EOF）时优雅退出并返回 0。"""
    outputs: list[str] = []

    exit_code = run_interactive(
        FakeGraph(),
        input_fn=_input_from([]),
        printer=outputs.append,
    )

    assert exit_code == 0
    assert "已退出" in outputs[-1]
