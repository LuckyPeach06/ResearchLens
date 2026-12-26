"""工作流图短期记忆（checkpointer）测试。

不调用 LLM、数据库或外部检索服务，全部使用 mock 节点。覆盖：

1. 同一 thread_id 多轮调用保留 messages 历史，并重置本轮临时字段；
2. 不同 thread_id 的状态互相隔离；
3. 默认使用 InMemorySaver，且支持从外部注入 checkpointer；
4. 缺少 thread_id 时调用报错。
"""

from __future__ import annotations

import pytest
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.checkpoint.memory import InMemorySaver

import app.agent.graph as graph_module
from app.agent.graph import build_graph


@pytest.fixture(autouse=True)
def _stub_graph_nodes(monkeypatch):
    """为图测试提供离线节点 stub，避免访问 LLM、检索服务与真实数据库。"""
    monkeypatch.setattr(graph_module, "router", lambda state: {"intent": "fact"})
    monkeypatch.setattr(
        graph_module,
        "plan_node",
        lambda state: {
            "plan": [
                {
                    "step": "retrieve",
                    "tool": "search_disclosures",
                    "reason": "mock 检索",
                }
            ]
        },
    )
    monkeypatch.setattr(graph_module, "parse_params", lambda state: {})

    def fake_retrieve(state):
        question = state.get("question", "")
        return {
            "docs": [
                {
                    "doc_id": "mock-001",
                    "text": f"（mock 检索结果）与「{question}」相关的财报片段。",
                    "score": 0.9,
                }
            ],
            "citations": [{"doc_id": "mock-001", "page": 1}],
        }

    monkeypatch.setattr(graph_module, "retrieve_node", fake_retrieve)
    monkeypatch.setattr(graph_module, "act_node", lambda state: {"tool_results": []})

    def fake_answer(state):
        question = state.get("question", "")
        answer = f"[mock answer]\n问题：{question}"
        return {
            "answer": answer,
            "messages": [AIMessage(content=answer)],
        }

    monkeypatch.setattr(graph_module, "answer_node", fake_answer)


def _thread_config(thread_id: str) -> dict:
    """构造带 thread_id 的 LangGraph 调用配置。"""
    return {"configurable": {"thread_id": thread_id}}


def test_same_thread_keeps_messages_and_resets_turn_fields():
    """同一 thread 连续两轮保留消息历史，本轮 docs/citations 不跨轮累积。"""
    graph = build_graph()
    config = _thread_config("thread-multi-turn")

    graph.invoke({"question": "第一轮问题"}, config=config)
    graph.invoke({"question": "第二轮问题"}, config=config)

    state = graph.get_state(config).values

    messages = state["messages"]
    assert [type(message) for message in messages] == [
        HumanMessage,
        AIMessage,
        HumanMessage,
        AIMessage,
    ]
    assert messages[0].content == "第一轮问题"
    assert "第一轮问题" in messages[1].content
    assert messages[2].content == "第二轮问题"
    assert "第二轮问题" in messages[3].content

    # prepare_turn 使用 Overwrite 清空本轮临时字段，第二轮只保留本轮结果。
    assert len(state["docs"]) == 1
    assert len(state["citations"]) == 1
    assert state["tool_results"] == []
    assert state["notices"] == []
    assert state["question"] == "第二轮问题"
    assert "第二轮问题" in state["answer"]


def test_different_threads_are_isolated():
    """不同 thread_id 的状态、消息历史和本轮结果互相隔离。"""
    graph = build_graph()
    first_config = _thread_config("thread-a")
    second_config = _thread_config("thread-b")

    graph.invoke({"question": "A 的第一轮"}, config=first_config)
    graph.invoke({"question": "A 的第二轮"}, config=first_config)
    graph.invoke({"question": "B 的第一轮"}, config=second_config)

    first_state = graph.get_state(first_config).values
    second_state = graph.get_state(second_config).values

    assert len(first_state["messages"]) == 4
    assert [message.content for message in first_state["messages"][::2]] == [
        "A 的第一轮",
        "A 的第二轮",
    ]
    assert first_state["question"] == "A 的第二轮"
    assert len(first_state["docs"]) == 1

    assert len(second_state["messages"]) == 2
    assert second_state["messages"][0].content == "B 的第一轮"
    assert second_state["messages"][1].content.startswith("[mock answer]")
    assert second_state["question"] == "B 的第一轮"
    assert len(second_state["docs"]) == 1
    assert "B 的第一轮" in second_state["answer"]
    assert "A 的第一轮" not in second_state["answer"]


def test_build_graph_uses_in_memory_saver_by_default():
    """默认创建的图使用 InMemorySaver 作为 checkpointer。"""
    graph = build_graph()

    assert isinstance(graph.checkpointer, InMemorySaver)


def test_build_graph_accepts_injected_checkpointer():
    """传入自定义 checkpointer 时直接使用该实例。"""
    saver = InMemorySaver()
    graph = build_graph(checkpointer=saver)

    assert graph.checkpointer is saver

    config = _thread_config("thread-injected")
    result = graph.invoke({"question": "注入 saver 的测试问题"}, config=config)

    assert result["docs"]
    assert result["citations"]
    assert result["answer"]


def test_invoke_without_thread_id_raises_value_error():
    """带 checkpointer 的图调用时必须提供 thread_id。"""
    graph = build_graph()

    with pytest.raises(ValueError, match="thread_id"):
        graph.invoke({"question": "缺少 thread_id 的调用"})


def test_route_after_parse_params_skips_retrieve_without_retrieve_step():
    """计划中没有 retrieve 步骤时直接进入 act；有则保持进入 retrieve。"""
    from app.agent.graph import route_after_parse_params

    assert route_after_parse_params(
        {
            "plan": [
                {"step": "act", "tool": "run_factor_backtest", "reason": "回测"},
                {"step": "compose", "tool": None, "reason": "总结"},
            ]
        }
    ) == "act"
    assert route_after_parse_params(
        {
            "plan": [
                {"step": "retrieve", "tool": "search_disclosures", "reason": "检索"}
            ]
        }
    ) == "retrieve"
    # 计划缺失或为空时保持旧行为，仍然执行检索。
    assert route_after_parse_params({}) == "retrieve"
    assert route_after_parse_params({"plan": []}) == "retrieve"


def test_backtest_plan_skips_retrieve_node(monkeypatch):
    """回测计划经过 parse_params 后直接进入 act，不调用 retrieve 节点。"""
    calls: list[str] = []

    monkeypatch.setattr(graph_module, "router", lambda state: {"intent": "backtest"})
    monkeypatch.setattr(
        graph_module,
        "plan_node",
        lambda state: {
            "plan": [
                {
                    "step": "act",
                    "tool": "run_factor_backtest",
                    "reason": "mock 回测",
                },
                {"step": "compose", "tool": None, "reason": "mock 总结"},
            ]
        },
    )
    monkeypatch.setattr(graph_module, "parse_params", lambda state: {})

    def fail_retrieve(state):
        calls.append("retrieve")
        raise AssertionError("回测链路不应调用 retrieve")

    def fake_act(state):
        calls.append("act")
        return {"tool_results": []}

    def fake_answer(state):
        answer = "[mock backtest answer]"
        return {"answer": answer, "messages": [AIMessage(content=answer)]}

    monkeypatch.setattr(graph_module, "retrieve_node", fail_retrieve)
    monkeypatch.setattr(graph_module, "act_node", fake_act)
    monkeypatch.setattr(graph_module, "answer_node", fake_answer)

    graph = build_graph()
    config = _thread_config("thread-backtest")
    result = graph.invoke({"question": "按动量因子回测一下"}, config=config)

    assert calls == ["act"]
    assert result["intent"] == "backtest"
    assert result["answer"] == "[mock backtest answer]"
