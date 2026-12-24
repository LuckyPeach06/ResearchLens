"""会话内记忆压缩与 prepare_turn 接入测试。

不访问真实 LLM、数据库或检索服务：图节点用轻量 stub，摘要调用通过
monkeypatch ``app.agent.memory.invoke_llm`` 控制。覆盖：

1. 短对话不触发压缩、不调用摘要 LLM，messages 原样累积；
2. 超预算时旧消息被 ``RemoveMessage`` 移除，最近两轮原文保留，
   滚动摘要写入 ``memory_summary``，摘要 Prompt 只包含被压缩的旧消息；
3. 摘要 LLM 异常时退回确定性截断兜底，本轮流程仍正常完成；
4. 未触发压缩时 ``prepare_turn`` 不覆盖已有 ``memory_summary``。
"""

from __future__ import annotations

import pytest
from langchain_core.messages import AIMessage, HumanMessage, RemoveMessage
from langgraph.graph.message import add_messages

import app.agent.graph as graph_module
import app.agent.memory as memory_module
from app.agent.graph import build_graph, prepare_turn
from app.agent.memory import estimate_tokens
from app.llm import LLMResponse


@pytest.fixture(autouse=True)
def _stub_graph_nodes(monkeypatch):
    """为图测试提供离线节点 stub，保留真实 prepare_turn 与 verify。"""
    monkeypatch.setattr(graph_module, "router", lambda state: {"intent": "fact"})
    monkeypatch.setattr(
        graph_module,
        "plan_node",
        lambda state: {"plan": []},
    )
    monkeypatch.setattr(graph_module, "parse_params", lambda state: {})
    monkeypatch.setattr(
        graph_module,
        "retrieve_node",
        lambda state: {"docs": [], "citations": []},
    )
    monkeypatch.setattr(graph_module, "act_node", lambda state: {"tool_results": []})

    def fake_answer(state):
        return {
            "answer": "回答",
            "messages": [AIMessage(content="回答")],
        }

    monkeypatch.setattr(graph_module, "answer_node", fake_answer)


def _thread_config(thread_id: str) -> dict:
    """构造带 thread_id 的 LangGraph 调用配置。"""
    return {"configurable": {"thread_id": thread_id}}


def _long_turn(index: int, length: int = 300) -> list:
    """构造一轮正文足够长（约 600+ token）的历史问答。"""
    return [
        HumanMessage(content=f"旧问题{index}：" + "问" * length, id=f"h{index}"),
        AIMessage(content=f"旧回答{index}：" + "答" * length, id=f"a{index}"),
    ]


def _long_history() -> list:
    """构造四轮长历史，总 token 超过 2000，超过后仅保留最近两轮。"""
    return [
        *_long_turn(1),
        *_long_turn(2),
        *_long_turn(3),
        *_long_turn(4),
    ]


# ---------------------------------------------------------------------------
# 短对话：不压缩
# ---------------------------------------------------------------------------

def test_short_conversation_does_not_compress_or_call_summarizer(monkeypatch):
    """短对话不触发压缩，不调用摘要 LLM，摘要字段保持为空。"""
    monkeypatch.setattr(
        memory_module,
        "invoke_llm",
        lambda prompt: pytest.fail("短对话不应调用摘要 LLM"),
    )
    graph = build_graph()
    config = _thread_config("thread-memory-short")

    graph.invoke({"question": "第一轮问题"}, config=config)
    graph.invoke({"question": "第二轮问题"}, config=config)

    state = graph.get_state(config).values
    assert [type(message) for message in state["messages"]] == [
        HumanMessage,
        AIMessage,
        HumanMessage,
        AIMessage,
    ]
    assert [message.content for message in state["messages"][::2]] == [
        "第一轮问题",
        "第二轮问题",
    ]
    assert state.get("memory_summary", "") == ""


# ---------------------------------------------------------------------------
# 超预算：移除旧消息、保留最近两轮、写入滚动摘要
# ---------------------------------------------------------------------------

def test_overflow_history_is_compressed_before_new_question(monkeypatch):
    """超预算时旧消息被移除、最近两轮原文保留、摘要写入并被后续 compose 使用。"""
    prompts: list[str] = []

    def fake_invoke_llm(prompt: str) -> LLMResponse:
        prompts.append(prompt)
        return LLMResponse(
            content="前两轮滚动摘要",
            model="fake-model",
            usage={},
            latency_ms=1.0,
        )

    monkeypatch.setattr(memory_module, "invoke_llm", fake_invoke_llm)
    graph = build_graph()
    config = _thread_config("thread-memory-overflow")
    initial_messages = _long_history()

    result = graph.invoke(
        {"question": "本轮新问题", "messages": initial_messages},
        config=config,
    )
    state = graph.get_state(config).values

    assert result["memory_summary"] == "前两轮滚动摘要"
    assert state["memory_summary"] == "前两轮滚动摘要"

    contents = [message.content for message in state["messages"]]
    assert len(contents) == 6
    assert contents[0].startswith("旧问题3：")
    assert contents[1].startswith("旧回答3：")
    assert contents[2].startswith("旧问题4：")
    assert contents[3].startswith("旧回答4：")
    assert contents[4] == "本轮新问题"
    assert contents[5] == "回答"
    assert all("旧问题1" not in content for content in contents)
    assert all("旧问题2" not in content for content in contents)

    assert len(prompts) == 1
    summarize_prompt = prompts[0]
    assert "旧问题1" in summarize_prompt
    assert "旧问题2" in summarize_prompt
    assert "旧问题3" not in summarize_prompt
    assert "旧问题4" not in summarize_prompt
    assert "本轮新问题" not in summarize_prompt


def test_overflow_summary_llm_failure_falls_back_and_completes(monkeypatch):
    """摘要 LLM 异常时使用确定性兜底，图流程仍正常完成且旧消息被移除。"""
    monkeypatch.setattr(
        memory_module,
        "invoke_llm",
        lambda prompt: (_ for _ in ()).throw(RuntimeError("LLM 不可用")),
    )
    graph = build_graph()
    config = _thread_config("thread-memory-fallback")

    result = graph.invoke(
        {"question": "本轮新问题", "messages": _long_history()},
        config=config,
    )
    state = graph.get_state(config).values

    summary = state["memory_summary"]
    assert summary
    assert estimate_tokens(summary) <= memory_module.SUMMARY_TOKEN_BUDGET
    assert "旧问题1" in summary
    assert result["answer"] == "回答"

    contents = [message.content for message in state["messages"]]
    assert len(contents) == 6
    assert contents[-2] == "本轮新问题"
    assert contents[-1] == "回答"
    assert all("旧问题1" not in content for content in contents)


# ---------------------------------------------------------------------------
# prepare_turn 直接行为
# ---------------------------------------------------------------------------

def test_prepare_turn_keeps_existing_summary_when_within_budget(monkeypatch):
    """未触发压缩时不覆盖已有摘要，只重置本轮字段并追加当前问题。"""
    monkeypatch.setattr(
        memory_module,
        "invoke_llm",
        lambda prompt: pytest.fail("预算内不应调用摘要 LLM"),
    )
    state = {
        "question": "新问题",
        "memory_summary": "已有摘要",
        "messages": [
            HumanMessage(content="旧问题", id="h1"),
            AIMessage(content="旧回答", id="a1"),
        ],
    }

    update = prepare_turn(state)

    assert "memory_summary" not in update
    assert "messages" in update
    assert len(update["messages"]) == 1
    assert isinstance(update["messages"][0], HumanMessage)
    assert update["messages"][0].content == "新问题"
    assert state["memory_summary"] == "已有摘要"
    assert state["messages"][0].content == "旧问题"


def test_prepare_turn_builds_remove_messages_for_summarized_history(monkeypatch):
    """触发压缩时返回旧消息的 RemoveMessage，reducer 合并后只保留最近轮与新问题。"""
    monkeypatch.setattr(
        memory_module,
        "invoke_llm",
        lambda prompt: LLMResponse(
            content="滚动摘要",
            model="fake-model",
            usage={},
            latency_ms=1.0,
        ),
    )
    messages = _long_history()
    state = {"question": "新问题", "messages": messages}

    update = prepare_turn(state)

    assert update["memory_summary"] == "滚动摘要"
    delta = update["messages"]
    removals = [item for item in delta if isinstance(item, RemoveMessage)]
    assert [item.id for item in removals] == ["h1", "a1", "h2", "a2"]
    assert isinstance(delta[-1], HumanMessage)
    assert delta[-1].content == "新问题"

    merged = add_messages(messages, delta)
    assert [message.content for message in merged[:4]] == [
        message.content for message in messages[4:]
    ]
    assert merged[4].content == "新问题"
    # 原状态消息列表不被原地修改。
    assert len(state["messages"]) == 8
