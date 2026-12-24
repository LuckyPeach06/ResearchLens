"""会话内记忆与混合上下文压缩测试。

全部为离线纯逻辑测试，不访问真实 LLM：

1. token 启发式估算与确定性截断；
2. 历史消息提取与记忆上下文格式化（含硬预算截断）；
3. 预算内不调用摘要器；超预算保留最近轮、旧消息交给摘要器滚动合并；
4. 摘要器异常/空结果退回确定性兜底、摘要与输入预算截断；
5. 摘要 Prompt 渲染与默认摘要函数的行为。
"""

from __future__ import annotations

from dataclasses import FrozenInstanceError

import pytest
from langchain_core.messages import AIMessage, HumanMessage

import app.agent.memory as memory_module
from app.agent.memory import (
    MESSAGE_OVERHEAD_TOKENS,
    TRUNCATION_MARKER,
    MemoryCompressionResult,
    compress_history,
    estimate_messages_tokens,
    estimate_tokens,
    format_memory_context,
    previous_turn_messages,
    summarize_messages_with_llm,
    truncate_text,
)
from app.llm import LLMResponse


def _response(content: str) -> LLMResponse:
    """构造测试用 LLMResponse。"""
    return LLMResponse(
        content=content,
        model="fake-model",
        usage={},
        latency_ms=1.0,
    )


def _turn(index: int) -> list:
    """构造一轮简短的中文问答消息。"""
    return [
        HumanMessage(content=f"第{index}轮问题"),
        AIMessage(content=f"第{index}轮回答"),
    ]


# ---------------------------------------------------------------------------
# token 估算
# ---------------------------------------------------------------------------

def test_estimate_tokens_handles_empty_and_non_string():
    """空值和非法输入按 0 处理，不抛异常。"""
    assert estimate_tokens("") == 0
    assert estimate_tokens(None) == 0  # type: ignore[arg-type]
    assert estimate_tokens(123) == 0  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("a", 1),
        ("abcd", 1),
        ("abcde", 2),
        ("你好", 2),
        ("ROE 大于 10%", 4),
        ("你好abcd", 3),
    ],
)
def test_estimate_tokens_mixed_text(text, expected):
    """非 ASCII 每字 1 token，ASCII 每 4 字符 1 token 向上取整。"""
    assert estimate_tokens(text) == expected


def test_estimate_messages_tokens_adds_message_overhead():
    """每条消息包含固定角色开销，None 消息不计入。"""
    messages = [
        HumanMessage(content="你好"),
        AIMessage(content="abcd"),
        None,
    ]

    assert estimate_messages_tokens(messages) == (
        MESSAGE_OVERHEAD_TOKENS + 2 + MESSAGE_OVERHEAD_TOKENS + 1
    )
    assert estimate_messages_tokens([]) == 0
    assert estimate_messages_tokens(None) == 0


# ---------------------------------------------------------------------------
# 确定性截断
# ---------------------------------------------------------------------------

def test_truncate_text_returns_small_text_unchanged():
    """预算内的文本原样返回；非法输入和零预算返回空字符串。"""
    assert truncate_text("短文本", 10) == "短文本"
    assert truncate_text("", 10) == ""
    assert truncate_text(None, 10) == ""  # type: ignore[arg-type]
    assert truncate_text("短文本", 0) == ""
    assert truncate_text("短文本", -1) == ""


def test_truncate_text_adds_marker_when_budget_allows():
    """预算足够容纳标记时追加截断标记，且结果不超过预算。"""
    text = "中" * 20

    result = truncate_text(text, 10)

    assert result.endswith(TRUNCATION_MARKER)
    assert estimate_tokens(result) <= 10
    assert result.startswith("中" * 4)


def test_truncate_text_without_room_for_marker_keeps_prefix_only():
    """预算连截断标记都放不下时只保留可容纳的前缀。"""
    text = "中" * 20

    result = truncate_text(text, 5)

    assert TRUNCATION_MARKER not in result
    assert result == "中" * 5
    assert estimate_tokens(result) <= 5


@pytest.mark.parametrize("max_tokens", list(range(0, 21)))
def test_truncate_text_never_exceeds_budget(max_tokens):
    """各种预算下结果估算 token 始终不超过上限。"""
    text = "中国神华 2025 年营业收入 100 亿元，同比变化 abcdefg 12.3%。"

    result = truncate_text(text, max_tokens)

    assert estimate_tokens(result) <= max_tokens


# ---------------------------------------------------------------------------
# 当前轮历史提取与上下文格式化
# ---------------------------------------------------------------------------

def test_previous_turn_messages_excludes_current_question():
    """返回最后一条 HumanMessage 之前的全部历史消息。"""
    history = [HumanMessage(content="第一轮"), AIMessage(content="回答一")]
    current = HumanMessage(content="当前问题")

    assert previous_turn_messages([*history, current]) == history


def test_previous_turn_messages_excludes_retry_draft_ai_message():
    """重试时当前问题之后的草稿 AI 消息也不进入历史。"""
    history = [HumanMessage(content="第一轮"), AIMessage(content="回答一")]
    messages = [
        *history,
        HumanMessage(content="当前问题"),
        AIMessage(content="上一份草稿"),
    ]

    assert previous_turn_messages(messages) == history


def test_previous_turn_messages_returns_empty_without_human():
    """没有 HumanMessage 时返回空列表，避免把未知消息当作历史。"""
    assert previous_turn_messages([AIMessage(content="孤立回答")]) == []
    assert previous_turn_messages([]) == []
    assert previous_turn_messages(None) == []


def test_format_memory_context_empty_returns_none_marker():
    """摘要与消息都为空时返回固定占位文本；零预算返回空字符串。"""
    assert format_memory_context("", []) == "无"
    assert format_memory_context(None, None) == "无"
    assert format_memory_context("摘要", [], max_tokens=0) == ""


def test_format_memory_context_formats_summary_and_recent_messages():
    """按“历史摘要在前、最近对话在后”格式化，角色标签正确。"""
    messages = [
        HumanMessage(content="中国神华营收多少？"),
        AIMessage(content="营业收入 100 亿元。"),
    ]

    context = format_memory_context("用户关注 ROE 与现金流。", messages)

    assert context == (
        "历史摘要：\n用户关注 ROE 与现金流。\n\n"
        "最近对话：\n"
        "用户：中国神华营收多少？\n"
        "助手：营业收入 100 亿元。"
    )


def test_format_memory_context_omits_empty_sections():
    """只有摘要或只有消息时只输出对应段落。"""
    summary_only = format_memory_context("摘要", [])
    messages_only = format_memory_context(
        "",
        [HumanMessage(content="问题")],
    )

    assert summary_only == "历史摘要：\n摘要"
    assert "最近对话" not in summary_only
    assert messages_only == "最近对话：\n用户：问题"
    assert "历史摘要" not in messages_only


def test_format_memory_context_truncates_to_hard_budget():
    """最终记忆上下文严格截断到 max_tokens。"""
    messages = [HumanMessage(content="问" * 100), AIMessage(content="答" * 100)]

    context = format_memory_context("摘" * 100, messages, max_tokens=30)

    assert estimate_tokens(context) <= 30
    assert context.endswith(TRUNCATION_MARKER)


# ---------------------------------------------------------------------------
# compress_history：预算内与正常压缩
# ---------------------------------------------------------------------------

def test_compress_history_within_budget_never_calls_summarizer():
    """预算内不压缩、不调用摘要器，原摘要和消息保持不变。"""
    messages = [*_turn(1), *_turn(2)]

    def fail_summarizer(existing: str, text: str) -> str:
        raise AssertionError("预算内不应调用摘要器")

    result = compress_history(
        messages,
        summary="已有摘要",
        max_tokens=1000,
        summarizer=fail_summarizer,
    )

    assert result.compressed is False
    assert result.fallback_used is False
    assert result.summary == "已有摘要"
    assert result.recent_messages == messages
    assert result.removed_messages == []
    assert result.summarized_message_count == 0


def test_compress_history_over_budget_keeps_recent_turn_and_summarizes_older():
    """超预算时保留最近轮原文，更早消息交给摘要器合并。"""
    messages = [*_turn(1), *_turn(2), *_turn(3)]
    captured: list[tuple[str, str]] = []

    def fake_summarizer(existing: str, text: str) -> str:
        captured.append((existing, text))
        return "前两轮滚动摘要"

    result = compress_history(
        messages,
        summary="",
        max_tokens=40,
        max_summary_tokens=30,
        recent_turns=2,
        summarizer=fake_summarizer,
    )

    assert result.compressed is True
    assert result.fallback_used is False
    assert result.summary == "前两轮滚动摘要"
    assert result.recent_messages == _turn(3)
    assert result.removed_messages == [*_turn(1), *_turn(2)]
    assert result.summarized_message_count == 4

    assert len(captured) == 1
    existing, text = captured[0]
    assert existing == ""
    assert "第1轮问题" in text
    assert "第2轮回答" in text
    assert "第3轮问题" not in text


def test_compress_history_respects_recent_turn_limit():
    """即使 token 预算足够，保留原文的轮数也不超过 recent_turns。"""
    messages = [*_turn(1), *_turn(2), *_turn(3), *_turn(4)]
    calls: list[tuple[str, str]] = []

    def fake_summarizer(existing: str, text: str) -> str:
        calls.append((existing, text))
        return "摘要"

    result = compress_history(
        messages,
        max_tokens=30,
        max_summary_tokens=5,
        recent_turns=1,
        summarizer=fake_summarizer,
    )

    assert result.compressed is True
    assert result.recent_messages == _turn(4)
    assert result.removed_messages == [
        *_turn(1),
        *_turn(2),
        *_turn(3),
    ]
    assert result.summarized_message_count == 6
    assert len(calls) == 1


def test_compress_history_rolls_existing_summary_into_input():
    """已有摘要作为摘要器输入的一部分参与滚动合并。"""
    messages = [*_turn(1), *_turn(2)]
    captured: list[tuple[str, str]] = []

    def fake_summarizer(existing: str, text: str) -> str:
        captured.append((existing, text))
        return "合并后的摘要"

    result = compress_history(
        messages,
        summary="用户偏好：只看年报口径",
        max_tokens=30,
        max_summary_tokens=15,
        recent_turns=1,
        summarizer=fake_summarizer,
    )

    assert result.summary == "合并后的摘要"
    assert len(captured) == 1
    assert "用户偏好：只看年报口径" in captured[0][0]
    assert "第1轮问题" in captured[0][1]


def test_compress_history_truncates_summary_to_budget():
    """摘要器返回过长摘要时按 max_summary_tokens 确定性截断。"""
    messages = [*_turn(1), *_turn(2)]

    result = compress_history(
        messages,
        max_tokens=30,
        max_summary_tokens=10,
        recent_turns=1,
        summarizer=lambda existing, text: "摘" * 100,
    )

    assert estimate_tokens(result.summary) <= 10
    assert result.summary.endswith(TRUNCATION_MARKER)
    assert result.fallback_used is False


def test_compress_history_bounds_summarizer_input_budget():
    """传给摘要器的已有摘要 + 新增对话文本不超过 max_input_tokens。"""
    messages = [
        HumanMessage(content="旧" * 200),
        AIMessage(content="答" * 200),
        *_turn(2),
    ]
    captured: list[tuple[str, str]] = []

    def fake_summarizer(existing: str, text: str) -> str:
        captured.append((existing, text))
        return "摘要"

    result = compress_history(
        messages,
        summary="原摘要",
        max_tokens=40,
        max_summary_tokens=10,
        recent_turns=1,
        max_input_tokens=20,
        summarizer=fake_summarizer,
    )

    assert result.compressed is True
    existing, text = captured[0]
    assert estimate_tokens(existing) + estimate_tokens(text) <= 20
    assert estimate_tokens(text) > 0


def test_compress_history_no_removed_messages_truncates_summary_only():
    """没有可压缩旧消息时只截断原摘要，不调用摘要器。"""
    messages = [HumanMessage(content="短问题")]

    def fail_summarizer(existing: str, text: str) -> str:
        raise AssertionError("没有旧消息时不应调用摘要器")

    result = compress_history(
        messages,
        summary="摘" * 50,
        max_tokens=20,
        max_summary_tokens=10,
        recent_turns=2,
        summarizer=fail_summarizer,
    )

    assert result.compressed is True
    assert result.fallback_used is False
    assert result.recent_messages == messages
    assert result.removed_messages == []
    assert result.summarized_message_count == 0
    assert estimate_tokens(result.summary) <= 10


# ---------------------------------------------------------------------------
# compress_history：兜底与参数校验
# ---------------------------------------------------------------------------

def test_compress_history_falls_back_when_summarizer_raises():
    """摘要器异常时退回确定性截断兜底，不向调用方抛错。"""
    messages = [*_turn(1), *_turn(2)]

    def broken_summarizer(existing: str, text: str) -> str:
        raise RuntimeError("LLM 调用失败")

    result = compress_history(
        messages,
        summary="已有摘要",
        max_tokens=30,
        max_summary_tokens=20,
        recent_turns=1,
        summarizer=broken_summarizer,
    )

    assert result.compressed is True
    assert result.fallback_used is True
    assert result.recent_messages == _turn(2)
    assert result.removed_messages == _turn(1)
    assert "已有摘要" in result.summary
    assert "第1轮问题" in result.summary
    assert estimate_tokens(result.summary) <= 20


@pytest.mark.parametrize("bad_result", ["", "   ", None, 123, []])
def test_compress_history_falls_back_on_invalid_summary_result(bad_result):
    """摘要器返回空、空白或非字符串时同样走确定性兜底。"""
    messages = [*_turn(1), *_turn(2)]

    result = compress_history(
        messages,
        max_tokens=30,
        max_summary_tokens=20,
        recent_turns=1,
        summarizer=lambda existing, text: bad_result,
    )

    assert result.compressed is True
    assert result.fallback_used is True
    assert "第1轮问题" in result.summary
    assert estimate_tokens(result.summary) <= 20


@pytest.mark.parametrize(
    "kwargs",
    [
        {"max_tokens": -1},
        {"max_summary_tokens": -1},
        {"recent_turns": -1},
        {"max_input_tokens": 0},
        {"max_input_tokens": -5},
    ],
)
def test_compress_history_rejects_invalid_budgets(kwargs):
    """非法预算参数抛 ValueError。"""
    with pytest.raises(ValueError):
        compress_history([], **kwargs)


def test_compress_history_does_not_mutate_input_messages():
    """压缩只重排消息引用，不修改原消息内容和列表。"""
    messages = [*_turn(1), *_turn(2)]
    original_contents = [message.content for message in messages]

    result = compress_history(
        messages,
        max_tokens=30,
        max_summary_tokens=20,
        recent_turns=1,
        summarizer=lambda existing, text: "摘要",
    )

    assert [message.content for message in messages] == original_contents
    assert result.recent_messages[0] is messages[2]
    assert result.removed_messages[0] is messages[0]


def test_memory_compression_result_is_immutable():
    """压缩结果对象字段不可修改。"""
    result = MemoryCompressionResult(
        summary="摘要",
        recent_messages=[],
        removed_messages=[],
        compressed=False,
        fallback_used=False,
        summarized_message_count=0,
    )

    with pytest.raises(FrozenInstanceError):
        result.summary = "新摘要"  # type: ignore[misc]


# ---------------------------------------------------------------------------
# 摘要调用封装
# ---------------------------------------------------------------------------

def test_summarize_messages_with_llm_renders_prompt_and_strips(monkeypatch):
    """摘要函数通过 memory_summary 模板渲染 Prompt 并去除首尾空白。"""
    prompts: list[str] = []

    def fake_invoke_llm(prompt: str) -> LLMResponse:
        prompts.append(prompt)
        return _response("  合并后的摘要  ")

    monkeypatch.setattr(memory_module, "invoke_llm", fake_invoke_llm)

    result = summarize_messages_with_llm("已有摘要", "用户：第一轮问题")

    assert result == "合并后的摘要"
    assert len(prompts) == 1
    assert "已有摘要" in prompts[0]
    assert "用户：第一轮问题" in prompts[0]
    assert "合并摘要：" in prompts[0]


def test_summarize_messages_with_llm_uses_placeholder_for_empty_inputs(monkeypatch):
    """已有摘要或新增对话为空时模板变量传入“无”。"""
    prompts: list[str] = []

    monkeypatch.setattr(
        memory_module,
        "invoke_llm",
        lambda prompt: prompts.append(prompt) or _response("摘要"),
    )

    assert summarize_messages_with_llm("", "") == "摘要"
    assert "已有摘要：\n无" in prompts[0]
    assert "新增历史对话：\n无" in prompts[0]


def test_compress_history_uses_default_llm_summarizer(monkeypatch):
    """未注入 summarizer 时默认使用 summarize_messages_with_llm。"""
    captured: list[tuple[str, str]] = []

    def fake_default(existing: str, text: str) -> str:
        captured.append((existing, text))
        return "默认 LLM 摘要"

    monkeypatch.setattr(
        memory_module,
        "summarize_messages_with_llm",
        fake_default,
    )

    result = compress_history(
        [*_turn(1), *_turn(2)],
        max_tokens=30,
        max_summary_tokens=20,
        recent_turns=1,
    )

    assert result.summary == "默认 LLM 摘要"
    assert len(captured) == 1
