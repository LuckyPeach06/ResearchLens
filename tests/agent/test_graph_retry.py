"""条件路由与重试闭环测试。

全部使用 mock 节点，不访问 LLM、数据库或外部检索服务。通过在
``build_graph()`` 之前 monkeypatch 模块级节点函数来模拟 verify 失败、
统计 retrieve/act 调用次数。覆盖：

1. 校验通过：直接结束，不触发重试；
2. 失败一次后通过（retry_target=retrieve）：回到 retrieve 重新检索，
   重试前清空旧 docs/citations；
3. 失败一次后通过（retry_target=act）：回到 act 重新执行，重试前清空
   旧 tool_results；
4. 一直失败：首次 + 2 次重试后终止，不会无限循环；
5. 下一轮开始时 retry_count/verify_* 被 prepare_turn 重置；
6. 路由函数作为纯函数的行为边界。
"""

from __future__ import annotations

from typing import Any

import pytest
from langchain_core.messages import HumanMessage

import app.agent.graph as graph_module
from app.agent.graph import (
    MAX_RETRIES,
    build_graph,
    route_after_verify,
    route_retry_target,
)


def _thread_config(thread_id: str) -> dict[str, Any]:
    """构造带 thread_id 的 LangGraph 调用配置。"""
    return {"configurable": {"thread_id": thread_id}}


@pytest.fixture(autouse=True)
def _stub_graph_dependencies(monkeypatch):
    """为图测试提供离线节点 stub，避免访问 LLM、检索服务与真实数据库。"""
    monkeypatch.setattr(graph_module, "router", lambda state: {"intent": "fact"})
    monkeypatch.setattr(graph_module, "plan_node", lambda state: {"plan": []})
    monkeypatch.setattr(graph_module, "parse_params", lambda state: {})

    def fake_retrieve(state):
        return {
            "docs": [
                {
                    "doc_id": "mock-001",
                    "text": f"（mock 检索结果）与「{state.get('question', '')}」相关的财报片段。",
                    "score": 0.9,
                }
            ],
            "citations": [{"doc_id": "mock-001", "page": 1}],
        }

    monkeypatch.setattr(graph_module, "retrieve_node", fake_retrieve)
    monkeypatch.setattr(graph_module, "act_node", lambda state: {"tool_results": []})
    monkeypatch.setattr(
        graph_module,
        "answer_node",
        lambda state: {"answer": "mock answer"},
    )


def test_verify_pass_ends_without_retry():
    """默认 mock 节点校验通过：不触发重试并正常结束。"""
    graph = build_graph()
    config = _thread_config("retry-pass")

    graph.invoke({"question": "中国神华 2025 年营收多少？"}, config=config)

    snapshot = graph.get_state(config)
    state = snapshot.values
    assert state["verify_passed"] is True
    assert state["retry_count"] == 0
    assert state["verify_errors"] == []
    assert state["retry_target"] == ""
    assert not snapshot.next


def test_retry_retrieve_once_then_pass_clears_old_evidence(monkeypatch):
    """失败一次且 target=retrieve：重新检索后通过，旧 docs/citations 被清理。"""
    original_retrieve = graph_module.retrieve_node
    retrieve_calls: list[str] = []

    def counting_retrieve(state):
        retrieve_calls.append(state.get("question", ""))
        return original_retrieve(state)

    verify_calls: list[int] = []

    def fake_verify(state):
        verify_calls.append(state.get("retry_count", 0))
        if len(verify_calls) == 1:
            return {
                "verify_passed": False,
                "verify_errors": ["引用无效"],
                "retry_target": "retrieve",
            }
        return {
            "verify_passed": True,
            "verify_errors": [],
            "retry_target": "",
        }

    monkeypatch.setattr(graph_module, "retrieve_node", counting_retrieve)
    monkeypatch.setattr(graph_module, "verify_node", fake_verify)

    graph = build_graph()
    config = _thread_config("retry-to-retrieve")
    graph.invoke({"question": "中国神华 2025 年营收多少？"}, config=config)

    snapshot = graph.get_state(config)
    state = snapshot.values

    assert len(retrieve_calls) == 2
    assert verify_calls == [0, 1]
    assert state["retry_count"] == 1
    assert state["verify_passed"] is True
    assert state["verify_errors"] == []
    assert state["retry_target"] == ""
    # prepare_retry 清空第一次的 docs/citations，最终只保留最后一次检索的 1 条。
    assert len(state["docs"]) == 1
    assert len(state["citations"]) == 1
    assert not snapshot.next


def test_retry_act_once_then_pass_clears_old_tool_results(monkeypatch):
    """失败一次且 target=act：回到 act 重试，旧 tool_results 被清理。"""
    original_retrieve = graph_module.retrieve_node
    retrieve_calls: list[int] = []

    def counting_retrieve(state):
        retrieve_calls.append(state.get("retry_count", 0))
        return original_retrieve(state)

    act_calls: list[int] = []

    def fake_act(state):
        act_calls.append(state.get("retry_count", 0))
        return {
            "tool_results": [
                {
                    "tool": "get_financials",
                    "status": "ok",
                    "args": {"code": "601088"},
                }
            ]
        }

    verify_calls: list[int] = []

    def fake_verify(state):
        verify_calls.append(state.get("retry_count", 0))
        if len(verify_calls) == 1:
            return {
                "verify_passed": False,
                "verify_errors": ["数字与工具结果不一致"],
                "retry_target": "act",
            }
        return {
            "verify_passed": True,
            "verify_errors": [],
            "retry_target": "",
        }

    monkeypatch.setattr(graph_module, "retrieve_node", counting_retrieve)
    monkeypatch.setattr(graph_module, "act_node", fake_act)
    monkeypatch.setattr(graph_module, "verify_node", fake_verify)

    graph = build_graph()
    config = _thread_config("retry-to-act")
    graph.invoke({"question": "中国神华 2025 年营收多少？"}, config=config)

    snapshot = graph.get_state(config)
    state = snapshot.values

    assert retrieve_calls == [0]
    assert act_calls == [0, 1]
    assert verify_calls == [0, 1]
    assert state["retry_count"] == 1
    assert state["verify_passed"] is True
    # prepare_retry 清空第一次的 tool_results，最终只有重试后的 1 条。
    assert len(state["tool_results"]) == 1
    assert state["tool_results"][0]["tool"] == "get_financials"
    assert not snapshot.next


def test_retry_exhausted_after_max_retries_and_terminates(monkeypatch):
    """一直失败时首次 + 2 次重试后终止，不会无限循环。"""
    original_retrieve = graph_module.retrieve_node
    retrieve_calls: list[int] = []

    def counting_retrieve(state):
        retrieve_calls.append(state.get("retry_count", 0))
        return original_retrieve(state)

    verify_calls: list[int] = []

    def always_fail_verify(state):
        verify_calls.append(state.get("retry_count", 0))
        return {
            "verify_passed": False,
            "verify_errors": ["引用校验失败"],
            "retry_target": "retrieve",
        }

    monkeypatch.setattr(graph_module, "retrieve_node", counting_retrieve)
    monkeypatch.setattr(graph_module, "verify_node", always_fail_verify)

    graph = build_graph()
    config = _thread_config("retry-exhausted")
    graph.invoke({"question": "中国神华 2025 年营收多少？"}, config=config)

    snapshot = graph.get_state(config)
    state = snapshot.values

    assert MAX_RETRIES == 2
    assert len(verify_calls) == 3
    assert verify_calls == [0, 1, 2]
    assert retrieve_calls == [0, 1, 2]
    assert state["retry_count"] == MAX_RETRIES
    assert state["verify_passed"] is False
    assert state["verify_errors"] == ["引用校验失败"]
    assert state["retry_target"] == "retrieve"
    assert len(state["docs"]) == 1
    assert not snapshot.next


def test_next_turn_resets_retry_state_in_same_thread(monkeypatch):
    """同一 thread 下一轮会重置重试计数与校验状态，消息历史继续累积。"""

    def question_based_verify(state):
        if "校验失败" in state.get("question", ""):
            return {
                "verify_passed": False,
                "verify_errors": ["模拟校验失败"],
                "retry_target": "retrieve",
            }
        return {
            "verify_passed": True,
            "verify_errors": [],
            "retry_target": "",
        }

    monkeypatch.setattr(graph_module, "verify_node", question_based_verify)

    graph = build_graph()
    config = _thread_config("retry-next-turn")

    graph.invoke({"question": "校验失败的问题"}, config=config)
    first_state = graph.get_state(config).values
    assert first_state["retry_count"] == MAX_RETRIES
    assert first_state["verify_passed"] is False
    assert first_state["verify_errors"] == ["模拟校验失败"]

    graph.invoke({"question": "正常问题"}, config=config)
    snapshot = graph.get_state(config)
    state = snapshot.values

    assert state["question"] == "正常问题"
    assert state["retry_count"] == 0
    assert state["verify_passed"] is True
    assert state["verify_errors"] == []
    assert state["retry_target"] == ""
    assert [
        message.content
        for message in state["messages"]
        if isinstance(message, HumanMessage)
    ] == ["校验失败的问题", "正常问题"]
    assert not snapshot.next


@pytest.mark.parametrize(
    ("state", "expected"),
    [
        ({"verify_passed": True}, "pass"),
        ({"verify_passed": True, "retry_count": 2}, "pass"),
        ({"verify_passed": False, "retry_count": 0}, "retry"),
        ({"verify_passed": False, "retry_count": 1}, "retry"),
        ({"verify_passed": False, "retry_count": 2}, "give_up"),
        ({"verify_passed": False, "retry_count": 3}, "give_up"),
    ],
)
def test_route_after_verify_is_pure_and_respects_max_retries(
    state,
    expected,
):
    """route_after_verify 只根据状态返回路由 key，且达到上限返回 give_up。"""
    original = dict(state)
    assert route_after_verify(state) == expected
    assert state == original


@pytest.mark.parametrize(
    ("state", "expected"),
    [
        ({"retry_target": "act"}, "act"),
        ({"retry_target": "retrieve"}, "retrieve"),
        ({"retry_target": ""}, "retrieve"),
        ({"retry_target": "unknown"}, "retrieve"),
        ({}, "retrieve"),
    ],
)
def test_route_retry_target_defaults_to_retrieve(state, expected):
    """只有 retry_target 为 act 时回到 act，其他情况都回到 retrieve。"""
    assert route_retry_target(state) == expected
