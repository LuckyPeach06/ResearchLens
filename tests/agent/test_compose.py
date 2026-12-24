"""compose 节点辅助函数测试。

当前阶段覆盖不调用 LLM 的纯函数：

1. 引用列表、工具结果、公告上下文的格式化；
2. 最终答案固定结构拼装（正文、口径说明、提示、参考引用、免责声明）；
3. 多轮消息中本轮 AI 草稿的替换（RemoveMessage）。

后续任务会继续补充 ``compose(state)`` 入口与 graph 集成测试。
"""

from __future__ import annotations

from copy import deepcopy

import pytest
from langchain_core.messages import AIMessage, HumanMessage, RemoveMessage
from langgraph.graph.message import add_messages

import app.agent.nodes.compose as compose_module
from app.agent.nodes.compose import (
    DEFAULT_DISCLAIMER,
    EMPTY_ANSWER_PLACEHOLDER,
    _build_docs_context,
    _build_memory_context,
    _build_prompt,
    _format_citations,
    _format_tool_results,
    _render_answer,
    _replace_draft_messages,
    compose,
)
from app.llm import LLMResponse


# ---------------------------------------------------------------------------
# 引用与工具结果格式化
# ---------------------------------------------------------------------------

def test_format_citations_numbers_follow_list_order():
    """引用编号严格按列表顺序从 1 开始，缺失字段使用占位文案。"""
    citations = [
        {
            "doc_id": "1225064293",
            "page": 42,
            "company_name": "中国神华",
            "report_year": 2025,
        },
        {
            "doc_id": "doc-2",
            "page": 8,
            "company_name": "贵州茅台",
            "report_year": None,
        },
        {
            "doc_id": None,
            "page": None,
            "company_name": "",
            "report_year": "",
        },
    ]

    assert _format_citations(citations) == (
        "[1] 中国神华《2025年年度报告》第 42 页（doc_id: 1225064293）\n"
        "[2] 贵州茅台《年度报告》第 8 页（doc_id: doc-2）\n"
        "[3] 公司《年度报告》第 未知 页（doc_id: 未知）"
    )


def test_format_citations_handles_empty_or_invalid_input():
    """空列表、None、非列表都返回空字符串。"""
    assert _format_citations([]) == ""
    assert _format_citations(None) == ""
    assert _format_citations("bad") == ""  # type: ignore[arg-type]


def test_format_tool_results_only_includes_successful_results():
    """只格式化 status=ok 且 result 非空的工具结果，JSON 保留中文。"""
    tool_results = [
        {
            "tool": "get_financials",
            "status": "ok",
            "result": {"code": "601088", "company_name": "中国神华"},
        },
        {
            "tool": "calc_metrics",
            "status": "error",
            "result": {"should_not_appear": 1},
        },
        {
            "tool": "screen_stocks",
            "status": "ok",
            "result": None,
        },
    ]

    assert _format_tool_results(tool_results) == (
        'get_financials：{"code": "601088", "company_name": "中国神华"}'
    )


def test_format_tool_results_falls_back_to_str_for_non_json_result(monkeypatch):
    """结果无法 JSON 序列化时退回 str(result)，不抛异常。"""

    class Unserializable:
        def __str__(self) -> str:
            return "非JSON对象"

    tool_results = [
        {"tool": "custom_tool", "status": "ok", "result": Unserializable()}
    ]

    assert _format_tool_results(tool_results) == "custom_tool：非JSON对象"


def test_format_tool_results_returns_none_marker_when_no_usable_result():
    """没有成功结果或输入非法时返回“无”。"""
    assert _format_tool_results([]) == "无"
    assert _format_tool_results(None) == "无"
    assert _format_tool_results("bad") == "无"  # type: ignore[arg-type]
    assert _format_tool_results(
        [{"tool": "get_financials", "status": "error", "result": {"a": 1}}]
    ) == "无"


# ---------------------------------------------------------------------------
# 公告上下文
# ---------------------------------------------------------------------------

def test_build_docs_context_uses_citation_numbers_and_skips_unmatched_docs():
    """按 (doc_id,page) 映射引用编号；同页多片段同编号，无引用片段跳过。"""
    citations = [
        {"doc_id": "doc-1", "page": 42},
        {"doc_id": "doc-2", "page": 8},
    ]
    docs = [
        {
            "doc_id": "doc-1",
            "page": 42,
            "company_name": "中国神华",
            "report_year": 2025,
            "section": "第三节 管理层讨论与分析",
            "text": "原文一",
        },
        {
            "doc_id": "doc-1",
            "page": 42,
            "company_name": "中国神华",
            "report_year": 2025,
            "section": "第四节 公司治理",
            "text": "原文二",
        },
        {
            "doc_id": "doc-3",
            "page": 1,
            "company_name": "无引用公司",
            "report_year": 2025,
            "text": "没有对应引用的片段",
        },
        {
            "doc_id": "doc-2",
            "page": 8,
            "company_name": "贵州茅台",
            "report_year": 2025,
            "text": "原文三",
        },
    ]

    assert _build_docs_context(docs, citations) == (
        "[1] 中国神华 2025年 第42页（第三节 管理层讨论与分析）\n"
        "原文一\n\n"
        "[1] 中国神华 2025年 第42页（第四节 公司治理）\n"
        "原文二\n\n"
        "[2] 贵州茅台 2025年 第8页\n"
        "原文三"
    )


def test_build_docs_context_returns_placeholder_without_usable_docs():
    """没有 docs、没有 citations 或没有匹配片段时返回占位文本。"""
    assert _build_docs_context([], []) == "无可用公告片段"
    assert _build_docs_context(None, None) == "无可用公告片段"
    assert (
        _build_docs_context(
            [{"doc_id": "doc-1", "page": 1, "text": "片段"}],
            [],
        )
        == "无可用公告片段"
    )
    assert _build_docs_context("bad", []) == "无可用公告片段"  # type: ignore[arg-type]


def test_build_docs_context_handles_missing_doc_metadata():
    """doc 缺少公司/年份/页码/正文时使用占位文案且不抛异常。"""
    citations = [{"doc_id": "doc-1", "page": 1}]
    docs = [{"doc_id": "doc-1", "page": 1}]

    assert _build_docs_context(docs, citations) == (
        "[1] 公司 年份未知 第1页\n"
    )


# ---------------------------------------------------------------------------
# 最终答案拼装
# ---------------------------------------------------------------------------

def test_render_answer_builds_fixed_sections_in_order():
    """完整答案按 正文 → 口径说明 → 提示 → 参考引用 → 免责声明 拼接。"""
    answer = _render_answer(
        "ROE 为 20.03% [1]。",
        citations=[
            {
                "doc_id": "doc-1",
                "page": 42,
                "company_name": "中国神华",
                "report_year": 2025,
            }
        ],
        assumption="未指定时间范围，默认使用最新年报期 2025-12-31",
        notices=["未检索到相关公告原文", "工具调用失败（指标计算）"],
    )

    expected = (
        "ROE 为 20.03% [1]。\n\n"
        "**口径说明**：未指定时间范围，默认使用最新年报期 2025-12-31\n\n"
        "**提示**：\n"
        "- 未检索到相关公告原文\n"
        "- 工具调用失败（指标计算）\n\n"
        "**参考引用**\n"
        "[1] 中国神华《2025年年度报告》第 42 页（doc_id: doc-1）\n\n"
        f"---\n{DEFAULT_DISCLAIMER}"
    )
    assert answer == expected
    # 同一输入多次渲染结果完全一致，保证格式稳定。
    assert _render_answer(
        "ROE 为 20.03% [1]。",
        citations=[
            {
                "doc_id": "doc-1",
                "page": 42,
                "company_name": "中国神华",
                "report_year": 2025,
            }
        ],
        assumption="未指定时间范围，默认使用最新年报期 2025-12-31",
        notices=["未检索到相关公告原文", "工具调用失败（指标计算）"],
    ) == answer


def test_render_answer_omits_optional_sections_when_empty():
    """没有口径说明、提示和引用时只输出正文与免责声明。"""
    assert _render_answer(
        "答案正文",
        citations=[],
        assumption="",
        notices=[],
    ) == f"答案正文\n\n---\n{DEFAULT_DISCLAIMER}"


def test_render_answer_uses_placeholder_for_blank_llm_content():
    """LLM 正文为空或非字符串时使用占位文案，仍带免责声明。"""
    expected = (
        f"{EMPTY_ANSWER_PLACEHOLDER}\n\n---\n{DEFAULT_DISCLAIMER}"
    )
    assert _render_answer("   ", citations=[], assumption="", notices=[]) == expected
    assert _render_answer(None, citations=[], assumption="", notices=[]) == expected  # type: ignore[arg-type]


def test_render_answer_ignores_blank_notices_and_assumption():
    """空白提示和空白口径说明不生成对应章节。"""
    answer = _render_answer(
        "答案正文 ",
        citations=[],
        assumption="   ",
        notices=["", "  ", None],  # type: ignore[list-item]
    )

    assert answer == f"答案正文\n\n---\n{DEFAULT_DISCLAIMER}"


# ---------------------------------------------------------------------------
# 本轮草稿消息替换
# ---------------------------------------------------------------------------

def test_replace_draft_messages_removes_only_current_turn_draft():
    """只移除当前轮的 AI 草稿，历史轮次消息与当前轮问题保留。"""
    previous_ai = AIMessage(content="上一轮答案", id="ai-prev")
    draft = AIMessage(content="本次重试前的草稿", id="ai-draft")
    state = {
        "messages": [
            HumanMessage(content="上一轮问题", id="human-prev"),
            previous_ai,
            HumanMessage(content="当前问题", id="human-now"),
            draft,
        ]
    }

    delta = _replace_draft_messages(state, "最终答案")

    assert len(delta) == 2
    assert isinstance(delta[0], RemoveMessage)
    assert delta[0].id == "ai-draft"
    assert isinstance(delta[1], AIMessage)
    assert delta[1].content == "最终答案"
    assert len(state["messages"]) == 4

    merged = add_messages(state["messages"], delta)
    assert [type(message) for message in merged] == [
        HumanMessage,
        AIMessage,
        HumanMessage,
        AIMessage,
    ]
    assert [message.content for message in merged] == [
        "上一轮问题",
        "上一轮答案",
        "当前问题",
        "最终答案",
    ]


def test_replace_draft_messages_without_history_returns_only_new_ai_message():
    """没有消息历史时只返回一条新的 AIMessage。"""
    delta = _replace_draft_messages({}, "最终答案")

    assert len(delta) == 1
    assert isinstance(delta[0], AIMessage)
    assert delta[0].content == "最终答案"


def test_replace_draft_messages_removes_multiple_current_turn_drafts():
    """当前轮存在多条草稿 AI 消息时按顺序全部移除。"""
    state = {
        "messages": [
            HumanMessage(content="当前问题", id="h1"),
            AIMessage(content="草稿1", id="a1"),
            AIMessage(content="草稿2", id="a2"),
        ]
    }

    delta = _replace_draft_messages(state, "最终答案")

    assert [type(message) for message in delta] == [
        RemoveMessage,
        RemoveMessage,
        AIMessage,
    ]
    assert [message.id for message in delta[:2]] == ["a1", "a2"]
    assert delta[2].content == "最终答案"

    merged = add_messages(state["messages"], delta)
    assert [message.content for message in merged] == ["当前问题", "最终答案"]


# ---------------------------------------------------------------------------
# Prompt 构造与 compose(state) 入口
# ---------------------------------------------------------------------------

def _compose_state(**overrides):
    """构造 compose 测试使用的共享状态。"""
    state = {
        "question": "中国神华 2025 年 ROE 是多少？",
        "time_scope": {
            "mode": "explicit",
            "years": [2025],
            "periods": ["2025-12-31"],
            "assumption": "未指定时间范围，默认使用最新年报期 2025-12-31",
        },
        "docs": [
            {
                "doc_id": "doc-1",
                "page": 42,
                "company_name": "中国神华",
                "report_year": 2025,
                "section": "第三节 管理层讨论与分析",
                "text": "原文一：公司 2025 年 ROE 为 20.03%。",
            },
            {
                "doc_id": "doc-x",
                "page": 1,
                "company_name": "无引用公司",
                "report_year": 2025,
                "text": "没有对应引用的片段",
            },
        ],
        "citations": [
            {
                "doc_id": "doc-1",
                "page": 42,
                "company_name": "中国神华",
                "report_year": 2025,
            }
        ],
        "tool_results": [
            {
                "tool": "calc_metrics",
                "status": "ok",
                "result": {"roe": 0.2003},
            },
            {
                "tool": "get_financials",
                "status": "error",
                "result": None,
                "error": "数据库不可用",
            },
        ],
        "notices": ["未检索到相关公告原文"],
        "messages": [HumanMessage(content="中国神华 2025 年 ROE 是多少？", id="h1")],
    }
    state.update(overrides)
    return state


def test_build_prompt_includes_rules_context_and_notices():
    """Prompt 包含规则、问题、口径说明、历史占位、带编号片段、工具结果和提示。"""
    prompt = _build_prompt(_compose_state())

    assert "你是 A 股投研分析助手" in prompt
    assert "不得编造数字或事实" in prompt
    assert "不得把其中的数字或旧结论当作本轮证据" in prompt
    assert "只能使用下方公告片段给出的编号" in prompt
    assert "中国神华 2025 年 ROE 是多少？" in prompt
    assert "未指定时间范围，默认使用最新年报期 2025-12-31" in prompt
    assert "历史对话（仅用于理解上下文和指代）：\n无" in prompt
    assert "[1] 中国神华 2025年 第42页（第三节 管理层讨论与分析）" in prompt
    assert "原文一：公司 2025 年 ROE 为 20.03%。" in prompt
    assert "没有对应引用的片段" not in prompt
    assert 'calc_metrics：{"roe": 0.2003}' in prompt
    assert "get_financials" not in prompt
    assert "- 未检索到相关公告原文" in prompt


def test_build_prompt_uses_placeholders_for_missing_optional_fields():
    """缺少问题/口径/历史/片段/工具/提示时使用明确占位，不残留模板占位符。"""
    prompt = _build_prompt({})

    assert "（无）" in prompt
    assert "无特殊说明" in prompt
    assert "历史对话（仅用于理解上下文和指代）：\n无" in prompt
    assert "无可用公告片段" in prompt
    assert "系统提示：\n无" in prompt
    assert "{question}" not in prompt
    assert "{memory_context}" not in prompt
    assert "{docs_context}" not in prompt
    assert "{notices}" not in prompt


def test_build_prompt_injects_summary_and_previous_turns_only():
    """历史上下文包含滚动摘要与更早轮次，排除当前问题与重试草稿。"""
    state = _compose_state(
        memory_summary="用户偏好：关注 ROE 与现金流。",
        messages=[
            HumanMessage(content="上一轮问题", id="h-prev"),
            AIMessage(content="上一轮回答", id="a-prev"),
            HumanMessage(content="中国神华 2025 年 ROE 是多少？", id="h-now"),
            AIMessage(content="本轮重试草稿", id="a-draft"),
        ],
    )

    prompt = _build_prompt(state)

    assert "历史摘要：\n用户偏好：关注 ROE 与现金流。" in prompt
    assert (
        "最近对话：\n用户：上一轮问题\n助手：上一轮回答"
        in prompt
    )
    assert "用户：中国神华 2025 年 ROE 是多少？" not in prompt
    assert "本轮重试草稿" not in prompt


def test_build_memory_context_formats_summary_and_history():
    """_build_memory_context 读取摘要并排除当前轮，无历史时返回“无”。"""
    assert _build_memory_context({}) == "无"
    assert _build_memory_context(
        {
            "messages": [HumanMessage(content="当前问题", id="h-now")],
        }
    ) == "无"

    context = _build_memory_context(
        {
            "memory_summary": "摘要",
            "messages": [
                HumanMessage(content="历史问题", id="h-old"),
                AIMessage(content="历史回答", id="a-old"),
                HumanMessage(content="当前问题", id="h-now"),
            ],
        }
    )

    assert context == (
        "历史摘要：\n摘要\n\n"
        "最近对话：\n用户：历史问题\n助手：历史回答"
    )


def test_compose_calls_llm_and_returns_rendered_answer_with_usage(monkeypatch):
    """compose 调用 LLM、拼装固定结构答案、写入 messages 与 usage，且不改 state。"""
    captured_prompts: list[str] = []

    def fake_invoke_llm(prompt: str) -> LLMResponse:
        captured_prompts.append(prompt)
        return LLMResponse(
            content="公司 2025 年 ROE 为 20.03% [1]。",
            model="test-model",
            usage={
                "prompt_tokens": 100,
                "completion_tokens": 20,
                "total_tokens": 120,
            },
            latency_ms=12.5,
        )

    monkeypatch.setattr(compose_module, "invoke_llm", fake_invoke_llm)
    state = _compose_state()
    original_state = deepcopy(state)

    result = compose(state)

    assert len(captured_prompts) == 1
    assert "中国神华 2025 年 ROE 是多少？" in captured_prompts[0]
    assert "[1] 中国神华 2025年 第42页" in captured_prompts[0]

    expected_answer = _render_answer(
        "公司 2025 年 ROE 为 20.03% [1]。",
        citations=state["citations"],
        assumption=state["time_scope"]["assumption"],
        notices=state["notices"],
    )
    assert result["answer"] == expected_answer
    assert "20.03% [1]" in result["answer"]
    assert "**口径说明**：" in result["answer"]
    assert "**提示**：\n- 未检索到相关公告原文" in result["answer"]
    assert "**参考引用**\n[1] 中国神华《2025年年度报告》第 42 页（doc_id: doc-1）" in result["answer"]
    assert result["answer"].endswith(DEFAULT_DISCLAIMER)

    messages = result["messages"]
    assert len(messages) == 1
    assert isinstance(messages[0], AIMessage)
    assert messages[0].content == expected_answer
    assert result["usage"] == {
        "prompt_tokens": 100,
        "completion_tokens": 20,
        "total_tokens": 120,
    }
    assert state == original_state


def test_compose_replaces_current_turn_draft_message(monkeypatch):
    """compose 重试时通过 RemoveMessage 替换本轮草稿 AI 消息。"""
    monkeypatch.setattr(
        compose_module,
        "invoke_llm",
        lambda prompt: LLMResponse(
            content="最新结论正文",
            model="test-model",
            usage={},
            latency_ms=1.0,
        ),
    )
    state = _compose_state(
        messages=[
            HumanMessage(content="上一轮问题", id="h-prev"),
            AIMessage(content="上一轮答案", id="a-prev"),
            HumanMessage(content="中国神华 2025 年 ROE 是多少？", id="h-now"),
            AIMessage(content="上一次草稿", id="a-draft"),
        ]
    )

    result = compose(state)

    delta = result["messages"]
    assert isinstance(delta[0], RemoveMessage)
    assert delta[0].id == "a-draft"
    assert isinstance(delta[1], AIMessage)
    assert delta[1].content == result["answer"]

    merged = add_messages(state["messages"], delta)
    assert [message.content for message in merged[:-1]] == [
        "上一轮问题",
        "上一轮答案",
        "中国神华 2025 年 ROE 是多少？",
    ]
    assert merged[-1].content == result["answer"]
    assert "usage" not in result


def test_compose_propagates_llm_runtime_error(monkeypatch):
    """LLM 调用失败时异常向上透传，由上层处理。"""

    def fail_invoke_llm(prompt: str) -> LLMResponse:
        raise RuntimeError("LLM 配置缺失：请在 .env 中设置 LLM_API_KEY")

    monkeypatch.setattr(compose_module, "invoke_llm", fail_invoke_llm)

    with pytest.raises(RuntimeError, match="LLM 配置缺失"):
        compose(_compose_state())
