"""ResearchState 状态契约测试。

使用最小 LangGraph 图验证：

1. 节点可以读取初始 ``question`` 并写入其他状态字段；
2. ``messages`` 通过 ``add_messages`` 累积而不是覆盖；
3. ``docs / tool_results / citations / notices`` 通过 ``append_list`` 跨节点累积；
4. ``usage`` 通过 ``merge_usage`` 对数值统计项求和；
5. 只传 ``question`` 即可启动图（``total=False`` 的可选字段语义）。
"""

from __future__ import annotations

from typing import Any

from langchain_core.messages import AIMessage, HumanMessage
from langgraph.graph import END, START, StateGraph

from app.agent.state import (
    PlanStep,
    ResearchState,
    TimeScope,
    ToolResult,
    append_list,
    merge_usage,
)


REQUIRED_STATE_FIELDS = {
    "messages",
    "question",
    "plan",
    "docs",
    "tool_results",
    "citations",
    "notices",
    "answer",
}


def test_research_state_declares_required_fields():
    """ResearchState 和预留类型字段定义完整。"""
    assert REQUIRED_STATE_FIELDS <= set(ResearchState.__annotations__)
    assert {
        "intent",
        "code",
        "codes",
        "time_scope",
        "query_rewrite",
        "long_term_memory",
        "memory_command_reply",
        "trace_id",
        "usage",
        "retry_count",
        "verify_passed",
        "verify_errors",
        "retry_target",
    } <= set(ResearchState.__annotations__)
    assert set(PlanStep.__annotations__) == {
        "step",
        "tool",
        "reason",
        "args",
    }
    assert "args" in PlanStep.__optional_keys__
    assert set(TimeScope.__annotations__) == {
        "mode",
        "years",
        "periods",
        "assumption",
    }
    assert {
        "tool",
        "code",
        "period",
        "args",
        "result",
        "status",
        "error",
        "duration_ms",
    } <= set(ToolResult.__annotations__)


def test_append_list_merges_without_mutating_inputs():
    """append_list 返回新列表，不修改 old/new，并兼容空值。"""
    old = [{"id": 1}]
    new = [{"id": 2}]

    merged = append_list(old, new)

    assert merged == [{"id": 1}, {"id": 2}]
    assert merged is not old
    assert merged is not new
    assert old == [{"id": 1}]
    assert new == [{"id": 2}]
    assert append_list(None, [1]) == [1]
    assert append_list([1], None) == [1]
    assert append_list([], []) == []


def test_merge_usage_accumulates_numeric_values_without_mutation():
    """merge_usage 累加数值项、覆盖非数值项，不修改原字典。"""
    old = {
        "prompt_tokens": 10,
        "completion_tokens": 2,
        "model": "model-a",
        "flag": True,
    }
    new = {
        "prompt_tokens": 5,
        "completion_tokens": 3,
        "model": "model-b",
        "flag": False,
        "latency_ms": 1.5,
    }

    merged = merge_usage(old, new)

    assert merged == {
        "prompt_tokens": 15,
        "completion_tokens": 5,
        "model": "model-b",
        "flag": False,
        "latency_ms": 1.5,
    }
    assert old["prompt_tokens"] == 10
    assert old["model"] == "model-a"
    assert merge_usage(None, {"a": 1}) == {"a": 1}
    assert merge_usage({"a": 1}, None) == {"a": 1}


def test_structural_reservation_fields_can_be_written_and_read():
    """codes / time_scope / ToolResult 预留字段可被节点读写并合并。"""
    time_scope: TimeScope = {
        "mode": "explicit",
        "years": [2025],
        "periods": ["2025-12-31"],
        "assumption": "",
    }

    def write_node(state: ResearchState) -> dict[str, Any]:
        assert state["question"] == "对比两家公司 2025 年盈利能力"
        return {
            "codes": ["601088", "600519"],
            "time_scope": time_scope,
            "tool_results": [
                {
                    "tool": "calc_metrics",
                    "code": "601088",
                    "period": "2025-12-31",
                    "args": {"metrics": ["roe"]},
                    "result": {"roe": {"value": 0.2}},
                    "status": "ok",
                    "error": None,
                    "duration_ms": 12.5,
                }
            ],
        }

    graph = StateGraph(ResearchState)
    graph.add_node("write", write_node)
    graph.add_edge(START, "write")
    graph.add_edge("write", END)

    result = graph.compile().invoke(
        {"question": "对比两家公司 2025 年盈利能力"}
    )

    assert result["codes"] == ["601088", "600519"]
    assert result["time_scope"] == time_scope
    assert result["tool_results"][0]["code"] == "601088"
    assert result["tool_results"][0]["period"] == "2025-12-31"
    assert result["tool_results"][0]["status"] == "ok"


def test_state_fields_can_be_read_and_written_by_graph_nodes():
    """节点能读取 question 并写入全部共享字段，结果可按 JSON 友好结构读取。"""
    plan_step: PlanStep = {
        "step": "retrieve",
        "tool": "search_disclosures",
        "reason": "检索公告证据",
    }

    def write_node(state: ResearchState) -> dict[str, Any]:
        assert state["question"] == "中国神华 2025 年营收多少？"
        return {
            "code": "601088",
            "intent": "fact",
            "plan": [plan_step],
            "docs": [{"doc_id": "doc-1", "page": 3, "text": "营业收入..."}],
            "tool_results": [{"tool": "get_financials", "status": "ok"}],
            "citations": [{"doc_id": "doc-1", "page": 3}],
            "notices": ["检索到 1 条相关公告片段"],
            "answer": "根据年报，营业收入为……",
            "retry_count": 1,
            "verify_passed": True,
            "verify_errors": [],
            "retry_target": "",
            "trace_id": "trace-001",
            "usage": {"prompt_tokens": 10, "completion_tokens": 5},
        }

    graph = StateGraph(ResearchState)
    graph.add_node("write", write_node)
    graph.add_edge(START, "write")
    graph.add_edge("write", END)

    result = graph.compile().invoke(
        {"question": "中国神华 2025 年营收多少？"}
    )

    assert result["question"] == "中国神华 2025 年营收多少？"
    assert result["code"] == "601088"
    assert result["intent"] == "fact"
    assert result["plan"] == [plan_step]
    assert result["docs"] == [
        {"doc_id": "doc-1", "page": 3, "text": "营业收入..."}
    ]
    assert result["tool_results"] == [
        {"tool": "get_financials", "status": "ok"}
    ]
    assert result["citations"] == [{"doc_id": "doc-1", "page": 3}]
    assert result["notices"] == ["检索到 1 条相关公告片段"]
    assert result["answer"] == "根据年报，营业收入为……"
    assert result["retry_count"] == 1
    assert result["verify_passed"] is True
    assert result["verify_errors"] == []
    assert result["retry_target"] == ""
    assert result["trace_id"] == "trace-001"
    assert result["usage"] == {"prompt_tokens": 10, "completion_tokens": 5}


def test_messages_accumulate_with_add_messages_reducer():
    """多个节点返回消息时，add_messages 追加而不是覆盖历史消息。"""

    def first_node(state: ResearchState) -> dict[str, Any]:
        return {"messages": [AIMessage(content="第一轮回复")]}

    def second_node(state: ResearchState) -> dict[str, Any]:
        assert len(state["messages"]) == 2
        return {"messages": [AIMessage(content="第二轮回复")]}

    graph = StateGraph(ResearchState)
    graph.add_node("first", first_node)
    graph.add_node("second", second_node)
    graph.add_edge(START, "first")
    graph.add_edge("first", "second")
    graph.add_edge("second", END)

    result = graph.compile().invoke(
        {
            "question": "多轮问题",
            "messages": [HumanMessage(content="用户问题")],
        }
    )

    assert [item.content for item in result["messages"]] == [
        "用户问题",
        "第一轮回复",
        "第二轮回复",
    ]


def test_append_and_usage_reducers_merge_across_graph_nodes():
    """docs/citations/notices/usage 等累积字段能跨节点合并，且初始状态可从 question 开始。"""

    def first_node(state: ResearchState) -> dict[str, Any]:
        assert state.get("docs", []) == []
        return {
            "docs": [{"doc_id": "doc-1"}],
            "tool_results": [{"tool": "calc_metrics", "status": "ok"}],
            "citations": [{"doc_id": "doc-1", "page": 1}],
            "notices": ["第一条提示"],
            "usage": {"prompt_tokens": 10, "completion_tokens": 2},
        }

    def second_node(state: ResearchState) -> dict[str, Any]:
        assert state["docs"] == [{"doc_id": "doc-1"}]
        assert state["notices"] == ["第一条提示"]
        return {
            "docs": [{"doc_id": "doc-2"}],
            "tool_results": [{"tool": "get_financials", "status": "ok"}],
            "citations": [{"doc_id": "doc-2", "page": 2}],
            "notices": ["第二条提示"],
            "usage": {"prompt_tokens": 5, "completion_tokens": 3},
        }

    graph = StateGraph(ResearchState)
    graph.add_node("first", first_node)
    graph.add_node("second", second_node)
    graph.add_edge(START, "first")
    graph.add_edge("first", "second")
    graph.add_edge("second", END)

    result = graph.compile().invoke({"question": "测试累积 reducer"})

    assert result["docs"] == [{"doc_id": "doc-1"}, {"doc_id": "doc-2"}]
    assert result["tool_results"] == [
        {"tool": "calc_metrics", "status": "ok"},
        {"tool": "get_financials", "status": "ok"},
    ]
    assert result["citations"] == [
        {"doc_id": "doc-1", "page": 1},
        {"doc_id": "doc-2", "page": 2},
    ]
    assert result["notices"] == ["第一条提示", "第二条提示"]
    assert result["usage"] == {
        "prompt_tokens": 15,
        "completion_tokens": 5,
    }
