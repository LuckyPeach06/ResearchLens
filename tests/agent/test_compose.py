"""compose 节点辅助函数测试。

当前阶段覆盖不调用 LLM 的纯函数：

1. 引用列表、工具结果、公告上下文的格式化；
2. 最终答案固定结构拼装（正文、口径说明、提示、参考引用、免责声明）；
3. 多轮消息中本轮 AI 草稿的替换（RemoveMessage）。

后续任务会继续补充 ``compose(state)`` 入口与 graph 集成测试。
"""

from __future__ import annotations

from copy import deepcopy
import json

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
    assert (
        "长期记忆（仅用于用户偏好与历史分析上下文，禁止作为本轮数字、事实或引用证据）：\n无"
    ) in prompt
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
    assert (
        "长期记忆（仅用于用户偏好与历史分析上下文，禁止作为本轮数字、事实或引用证据）：\n无"
    ) in prompt
    assert "无可用公告片段" in prompt
    assert "系统提示：\n无" in prompt
    assert "{question}" not in prompt
    assert "{memory_context}" not in prompt
    assert "{long_term_memory}" not in prompt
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


# ---------------------------------------------------------------------------
# 回测与因子工具结果摘要
# ---------------------------------------------------------------------------

def _backtest_tool_result() -> dict:
    """构造包含逐日曲线与多次调仓的完整回测结果示例。"""
    base_selected = [
        {
            "code": "600519",
            "company_name": "贵州茅台",
            "factor_value": 0.2,
            "weight": 0.5,
        },
        {
            "code": "000858",
            "company_name": "五粮液",
            "factor_value": 0.18,
            "weight": 0.5,
        },
    ]
    return {
        "factor": "momentum",
        "top_n": 3,
        "rebalance_frequency": "monthly",
        "transaction_cost": 0.001,
        "report_lag_days": 90,
        "risk_free_rate": 0.0,
        "start_date": "2023-01-03",
        "end_date": "2026-12-11",
        "initial_nav": 1.0,
        "final_nav": 1.253,
        "codes": ["000858", "600519"],
        "nav_curve": [
            {"date": "2023-01-03", "nav": 1.0, "daily_return": 0.0},
            {"date": "2023-01-04", "nav": 1.001, "daily_return": 0.001},
        ],
        "rebalances": [
            {
                "date": "2023-05-04",
                "selected": [
                    {
                        "code": "601088",
                        "company_name": "中国神华",
                        "factor_value": 0.12,
                        "weight": 1.0,
                    }
                ],
                "turnover": 1.0,
                "cost": 0.001,
                "nav": 0.999,
            },
            {
                "date": "2023-06-01",
                "selected": base_selected,
                "turnover": 1.0,
                "cost": 0.001,
                "nav": 1.05,
            },
        ],
        "warnings": ["2023-01-03 无有效 momentum 因子候选，当期空仓"],
        "metrics": {
            "trading_days": 955,
            "total_return": 0.253,
            "annualized_return": 0.0613,
            "annualized_volatility": 0.254,
            "max_drawdown": 0.2757,
            "sharpe_ratio": 0.3596,
        },
        "benchmark": {
            "index_code": "000300",
            "index_name": "沪深300",
            "initial_nav": 1.0,
            "final_nav": 1.0262,
            "nav_curve": [
                {"date": "2023-01-03", "nav": 1.0, "daily_return": 0.0}
            ],
            "metrics": {
                "trading_days": 955,
                "total_return": 0.0262,
                "annualized_return": 0.0068,
                "annualized_volatility": 0.1742,
                "max_drawdown": 0.248,
                "sharpe_ratio": 0.126,
            },
        },
        "excess_return": 0.2268,
    }


def test_format_tool_results_summarizes_backtest_result():
    """回测结果只输出摘要：保留指标/基准/最近调仓，剔除完整曲线与明细。"""
    formatted = _format_tool_results(
        [
            {
                "tool": "run_factor_backtest",
                "status": "ok",
                "result": _backtest_tool_result(),
            }
        ]
    )

    prefix = "run_factor_backtest："
    assert formatted.startswith(prefix)
    payload = json.loads(formatted[len(prefix):])
    assert "nav_curve" not in payload
    assert "rebalances" not in payload
    assert payload["metrics"]["total_return"] == pytest.approx(0.253)
    assert payload["benchmark"]["metrics"]["total_return"] == pytest.approx(
        0.0262
    )
    assert "nav_curve" not in payload["benchmark"]
    assert payload["excess_return"] == pytest.approx(0.2268)
    assert payload["rebalance_count"] == 2
    assert payload["latest_rebalance"]["date"] == "2023-06-01"
    assert payload["latest_rebalance"]["selected"] == [
        {"code": "600519", "company_name": "贵州茅台", "weight": 0.5},
        {"code": "000858", "company_name": "五粮液", "weight": 0.5},
    ]
    assert payload["warnings"]
    assert "2023-05-04" not in formatted
    assert "2023-06-01" in formatted


def test_format_tool_results_summarizes_factor_results_without_inputs():
    """因子结果摘要保留数值/公式/原因，去掉 inputs 深层明细。"""
    factor_entry = {
        "value": 0.12,
        "formula": "latest_close / base_close - 1",
        "inputs": {"latest_close": {"value": 120.0, "source": "price_daily.close"}},
        "reason": "",
    }
    single = _format_tool_results(
        [
            {
                "tool": "calc_factors",
                "status": "ok",
                "result": {
                    "code": "600519",
                    "company_name": "贵州茅台",
                    "as_of": "2025-12-31",
                    "trade_date": "2025-12-31",
                    "report_period": "2025-09-30",
                    "report_lag_days": 0,
                    "factors": {"momentum": factor_entry},
                },
            }
        ]
    )
    single_payload = json.loads(single.split("：", 1)[1])
    assert single_payload["code"] == "600519"
    assert single_payload["factors"]["momentum"] == {
        "value": 0.12,
        "formula": "latest_close / base_close - 1",
        "reason": "",
    }
    assert "inputs" not in single

    panel = _format_tool_results(
        [
            {
                "tool": "calc_factor_panel",
                "status": "ok",
                "result": {
                    "as_of": "2025-12-31",
                    "trade_date": "2025-12-31",
                    "factors": ["momentum"],
                    "report_lag_days": 0,
                    "items": [
                        {
                            "code": "600519",
                            "company_name": "贵州茅台",
                            "as_of": "2025-12-31",
                            "factors": {"momentum": factor_entry},
                        }
                    ],
                },
            }
        ]
    )
    panel_payload = json.loads(panel.split("：", 1)[1])
    assert panel_payload["items"][0]["code"] == "600519"
    assert panel_payload["items"][0]["factors"]["momentum"]["value"] == 0.12
    assert "inputs" not in panel


def test_build_prompt_uses_backtest_summary_not_full_curve():
    """compose Prompt 中的回测结果是摘要，不包含逐日 nav_curve。"""
    state = _compose_state(
        tool_results=[
            {
                "tool": "run_factor_backtest",
                "status": "ok",
                "result": _backtest_tool_result(),
            }
        ],
        docs=[],
        citations=[],
    )

    prompt = _build_prompt(state)

    assert '"rebalance_count": 2' in prompt
    assert '"latest_rebalance"' in prompt
    assert '"metrics"' in prompt
    assert '"excess_return": 0.2268' in prompt
    assert '"nav_curve"' not in prompt


# ---------------------------------------------------------------------------
# 流式答案接入
# ---------------------------------------------------------------------------

def test_compose_with_answer_stream_uses_stream_llm_and_emits_deltas(
    monkeypatch,
):
    """存在答案流上下文时：先 reset，再走 stream_llm 逐块推送，最终答案不变。"""
    from app.agent.streaming import (
        AnswerStreamEvent,
        capture_answer_stream,
        get_current_answer_stream,
    )

    events: list[AnswerStreamEvent] = []
    stream_calls: list[dict] = []

    def fake_stream_llm(prompt: str, *, on_delta=None) -> LLMResponse:
        stream_calls.append({"prompt": prompt, "on_delta": on_delta})
        assert callable(on_delta)
        on_delta("第一段正文")
        on_delta("")
        on_delta("第二段正文")
        return LLMResponse(
            content="第一段正文第二段正文",
            model="stream-model",
            usage={
                "prompt_tokens": 30,
                "completion_tokens": 10,
                "total_tokens": 40,
            },
            latency_ms=5.5,
        )

    def fail_invoke_llm(prompt: str) -> LLMResponse:
        raise AssertionError("流式上下文不应调用 invoke_llm")

    monkeypatch.setattr(compose_module, "stream_llm", fake_stream_llm)
    monkeypatch.setattr(compose_module, "invoke_llm", fail_invoke_llm)
    state = _compose_state()
    original_state = deepcopy(state)

    with capture_answer_stream(events.append):
        result = compose(state)

    assert get_current_answer_stream() is None
    assert events == [
        AnswerStreamEvent(kind="reset"),
        AnswerStreamEvent(kind="delta", text="第一段正文"),
        AnswerStreamEvent(kind="delta", text="第二段正文"),
    ]
    assert len(stream_calls) == 1
    assert "中国神华 2025 年 ROE 是多少？" in stream_calls[0]["prompt"]

    expected_answer = _render_answer(
        "第一段正文第二段正文",
        citations=state["citations"],
        assumption=state["time_scope"]["assumption"],
        notices=state["notices"],
    )
    assert result["answer"] == expected_answer
    assert result["answer"].endswith(DEFAULT_DISCLAIMER)
    assert "**参考引用**" in result["answer"]
    assert result["usage"] == {
        "prompt_tokens": 30,
        "completion_tokens": 10,
        "total_tokens": 40,
    }
    assert len(result["messages"]) == 1
    assert isinstance(result["messages"][0], AIMessage)
    assert result["messages"][0].content == expected_answer
    assert state == original_state


def test_compose_without_answer_stream_keeps_invoke_llm(monkeypatch):
    """没有流式上下文时仍走 invoke_llm，不调用 stream_llm。"""
    def fake_invoke_llm(prompt: str) -> LLMResponse:
        return LLMResponse(
            content="非流式正文",
            model="test-model",
            usage={},
            latency_ms=1.0,
        )

    def fail_stream_llm(prompt: str, *, on_delta=None) -> LLMResponse:
        raise AssertionError("非流式上下文不应调用 stream_llm")

    monkeypatch.setattr(compose_module, "invoke_llm", fake_invoke_llm)
    monkeypatch.setattr(compose_module, "stream_llm", fail_stream_llm)

    result = compose(_compose_state())

    assert "非流式正文" in result["answer"]
    assert result["answer"].endswith(DEFAULT_DISCLAIMER)


def test_compose_retry_emits_reset_before_each_streaming_attempt(monkeypatch):
    """模拟 verify 重试：连续两次 compose 各发一次 reset，旧草稿被重置。"""
    from app.agent.streaming import (
        AnswerStreamEvent,
        capture_answer_stream,
    )

    answers = iter(["旧草稿正文", "最终正文"])
    events: list[AnswerStreamEvent] = []

    def fake_stream_llm(prompt: str, *, on_delta=None) -> LLMResponse:
        content = next(answers)
        on_delta(content)
        return LLMResponse(
            content=content,
            model="stream-model",
            usage={},
            latency_ms=1.0,
        )

    monkeypatch.setattr(compose_module, "stream_llm", fake_stream_llm)

    with capture_answer_stream(events.append):
        first = compose(_compose_state())
        second = compose(_compose_state())

    assert events == [
        AnswerStreamEvent(kind="reset"),
        AnswerStreamEvent(kind="delta", text="旧草稿正文"),
        AnswerStreamEvent(kind="reset"),
        AnswerStreamEvent(kind="delta", text="最终正文"),
    ]
    assert "旧草稿正文" in first["answer"]
    assert "最终正文" in second["answer"]
    assert "旧草稿正文" not in second["answer"]


def test_compose_stream_llm_error_propagates_and_does_not_write_answer(
    monkeypatch,
):
    """stream_llm 抛异常时 compose 原样抛出，且不会写出脏 answer。"""
    from app.agent.streaming import capture_answer_stream

    def fail_stream_llm(prompt: str, *, on_delta=None) -> LLMResponse:
        raise RuntimeError("LLM 流式调用失败（model=test）：TimeoutError")

    monkeypatch.setattr(compose_module, "stream_llm", fail_stream_llm)

    with capture_answer_stream(lambda event: None):
        with pytest.raises(RuntimeError, match="LLM 流式调用失败"):
            compose(_compose_state())


def test_build_prompt_injects_long_term_memory_as_context_only():
    """长期记忆文本进入 Prompt 的专属变量区域，不改变最终答案结构。"""
    state = _compose_state(
        long_term_memory=(
            "用户偏好：\n- 输出格式：回答先给结论，保持简洁\n\n"
            "历史分析摘要：\n- 中国神华(601088) 2025-12-31：结论：历史 ROE 为 9.99%。"
        )
    )

    prompt = _build_prompt(state)

    assert "长期记忆（仅用于用户偏好与历史分析上下文，禁止作为本轮数字、事实或引用证据）：" in prompt
    assert "输出格式：回答先给结论，保持简洁" in prompt
    assert "历史 ROE 为 9.99%" in prompt
    # 本轮证据区域仍只来自本轮 docs / tool_results，历史记忆不会混入。
    assert "[1] 中国神华 2025年 第42页" in prompt
    assert "长期记忆" in prompt and "不得把长期记忆中的旧数字" in prompt


def test_format_tool_results_passes_through_series_result():
    """calc_metrics_series 结果完整透传给 Prompt，不裁剪 points 或摘要字段。"""
    series_result = {
        "code": "601088",
        "company_name": "中国神华",
        "periods": ["2020-12-31", "2021-12-31", "2022-12-31"],
        "status": "partial",
        "metrics": {
            "roe": {
                "formula": "net_profit / equity",
                "unit": "ratio",
                "status": "partial",
                "points": [
                    {"period": "2020-12-31", "value": 0.1, "status": "ok", "reason": None},
                    {"period": "2021-12-31", "value": 0.12, "status": "ok", "reason": None},
                    {"period": "2022-12-31", "value": None, "status": "missing", "reason": "缺失"},
                ],
                "start": {"period": "2020-12-31", "value": 0.1},
                "end": {"period": "2021-12-31", "value": 0.12},
                "change": 0.02,
                "direction": "up",
                "avg": 0.11,
                "high": {"period": "2021-12-31", "value": 0.12},
                "low": {"period": "2020-12-31", "value": 0.1},
                "CAGR": 0.2,
                "CAGR_reason": None,
                "missing_periods": ["2022-12-31"],
                "issues": ["以下报告期指标缺失或不可计算：2022-12-31"],
            }
        },
    }
    formatted = _format_tool_results(
        [{"tool": "calc_metrics_series", "status": "ok", "result": series_result}]
    )

    prefix = "calc_metrics_series："
    assert formatted.startswith(prefix)
    assert json.loads(formatted[len(prefix):]) == series_result

    prompt = _build_prompt(
        _compose_state(
            tool_results=[
                {
                    "tool": "calc_metrics_series",
                    "status": "ok",
                    "result": series_result,
                }
            ]
        )
    )
    assert "工具结果为 calc_metrics_series 时" in prompt
    assert '"CAGR": 0.2' in prompt
    assert "2022-12-31" in prompt
