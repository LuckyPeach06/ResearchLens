"""范围/合规固定回复节点与图分支测试。

覆盖：
1. ``DIRECT_REPLY_TEMPLATES`` 三类固定文案与 ``direct_reply`` 节点返回值；
2. ``route_after_router`` 对投研意图与 chitchat / out_of_scope / restricted
   的分流；
3. 真实 ``build_graph()`` 下，寒暄 / 非投研 / 合规问题直接走
   ``direct_reply`` → END，**不调用** plan / parse_params / retrieve / act /
   answer / verify；
4. 多轮场景：首轮正常投研后，第二轮合规问题被拦截且不检索，第三轮仍可
   继续投研；续聊省略追问被 LLM 误判为 out_of_scope 时回退投研意图。

所有测试使用假节点 / 假 LLM，不访问真实外部服务。
"""

from __future__ import annotations

import pytest
from langchain_core.messages import AIMessage

import app.agent.graph as graph_module
import app.agent.nodes.router as router_module
from app.agent.graph import build_graph, route_after_router
from app.agent.nodes.direct_reply import DIRECT_REPLY_TEMPLATES, direct_reply


# ---------------------------------------------------------------------------
# 固定模板与纯函数
# ---------------------------------------------------------------------------


def test_direct_reply_templates_cover_three_intents():
    """三类固定文案齐全，合规文案明确拒绝买卖建议且给出替代方向。"""
    assert set(DIRECT_REPLY_TEMPLATES) == {
        "chitchat",
        "out_of_scope",
        "restricted",
    }
    for template in DIRECT_REPLY_TEMPLATES.values():
        assert isinstance(template, str) and len(template) > 20

    assert "研镜" in DIRECT_REPLY_TEMPLATES["chitchat"]
    assert "不属于 A 股投研分析范围" in DIRECT_REPLY_TEMPLATES["out_of_scope"]
    restricted = DIRECT_REPLY_TEMPLATES["restricted"]
    assert "不能提供买入/卖出建议" in restricted
    assert "目标价" in restricted
    assert "股价预测" in restricted


def test_direct_reply_node_writes_answer_message_and_flag():
    """direct_reply 写入固定答案、一条 AIMessage，并标记 direct_reply=True。"""
    result = direct_reply({"intent": "restricted"})

    template = DIRECT_REPLY_TEMPLATES["restricted"]
    assert result["answer"] == template
    assert result["direct_reply"] is True
    messages = result["messages"]
    assert len(messages) == 1
    assert isinstance(messages[0], AIMessage)
    assert messages[0].content == template


def test_direct_reply_node_falls_back_to_out_of_scope_template():
    """未知 intent 时退回非投研提示，不抛异常。"""
    result = direct_reply({"intent": "unknown"})
    assert result["answer"] == DIRECT_REPLY_TEMPLATES["out_of_scope"]
    assert result["direct_reply"] is True


@pytest.mark.parametrize(
    ("intent", "expected"),
    [
        ("chitchat", "direct_reply"),
        ("out_of_scope", "direct_reply"),
        ("restricted", "direct_reply"),
        ("fact", "plan"),
        ("compare", "plan"),
        ("analyze", "plan"),
        ("screen", "plan"),
        ("backtest", "plan"),
        (None, "plan"),
    ],
)
def test_route_after_router(intent, expected):
    """router 之后按 intent 分流到固定回复或投研计划。"""
    state = {} if intent is None else {"intent": intent}
    assert route_after_router(state) == expected


# ---------------------------------------------------------------------------
# 图级测试
# ---------------------------------------------------------------------------


def _block_research_nodes(monkeypatch: pytest.MonkeyPatch) -> None:
    """让所有投研节点与 LLM 调用直接失败，证明直接回复路径不会触达它们。"""

    def fail(*args: object, **kwargs: object) -> None:
        raise AssertionError("直接回复路径不应执行投研节点或调用 LLM")

    for name in (
        "plan_node",
        "parse_params",
        "retrieve_node",
        "act_node",
        "answer_node",
        "verify_node",
    ):
        monkeypatch.setattr(graph_module, name, fail)
    monkeypatch.setattr(router_module, "invoke_llm", fail)


@pytest.mark.parametrize(
    ("question", "intent"),
    [
        ("hi", "chitchat"),
        ("今天天气怎么样", "out_of_scope"),
        ("现在能买吗？", "restricted"),
    ],
)
def test_graph_direct_reply_skips_research_chain(
    monkeypatch,
    question,
    intent,
):
    """真实 build_graph 下三类范围/合规问题只走 prepare_turn → router → direct_reply。"""
    _block_research_nodes(monkeypatch)
    graph = build_graph()

    result = graph.invoke(
        {"question": question},
        config={"configurable": {"thread_id": f"direct-{intent}"}},
    )

    template = DIRECT_REPLY_TEMPLATES[intent]
    assert result["intent"] == intent
    assert result["direct_reply"] is True
    assert result["answer"] == template
    assert list(result.get("citations", [])) == []
    assert list(result.get("tool_results", [])) == []
    assert list(result.get("docs", [])) == []
    contents = [message.content for message in result.get("messages", [])]
    assert contents == [question, template]


def _install_fake_research_nodes(
    monkeypatch: pytest.MonkeyPatch,
) -> dict[str, int]:
    """安装可计数的假投研节点，验证正常链路与直接回复互不影响。"""
    counts = {"retrieve": 0}

    monkeypatch.setattr(
        graph_module,
        "plan_node",
        lambda state: {
            "plan": [
                {"step": "retrieve", "tool": "search_disclosures", "reason": "检索"}
            ]
        },
    )
    monkeypatch.setattr(graph_module, "parse_params", lambda state: {})

    def fake_retrieve(state):
        counts["retrieve"] += 1
        return {"docs": [], "citations": []}

    monkeypatch.setattr(graph_module, "retrieve_node", fake_retrieve)
    monkeypatch.setattr(graph_module, "act_node", lambda state: {"tool_results": []})
    monkeypatch.setattr(
        graph_module,
        "answer_node",
        lambda state: {
            "answer": "这是研究回答",
            "messages": [AIMessage(content="这是研究回答")],
        },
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
    return counts


def test_graph_multi_turn_restricted_in_followup_then_research_continues(
    monkeypatch,
):
    """续聊中的买卖建议被拦截且不检索，下一轮投研问题仍可正常继续。"""
    counts = _install_fake_research_nodes(monkeypatch)
    graph = build_graph()
    config = {"configurable": {"thread_id": "multi-turn-scope"}}

    first = graph.invoke(
        {"question": "分析中国神华 2025 年 ROE"},
        config=config,
    )
    assert first["intent"] == "analyze"
    assert first["direct_reply"] is False
    assert first["answer"] == "这是研究回答"
    assert counts["retrieve"] == 1

    second = graph.invoke(
        {"question": "那现在能买吗？"},
        config=config,
    )
    assert second["intent"] == "restricted"
    assert second["direct_reply"] is True
    assert second["answer"] == DIRECT_REPLY_TEMPLATES["restricted"]
    # 合规拦截不应触发检索
    assert counts["retrieve"] == 1

    third = graph.invoke(
        {"question": "那它的毛利率是多少？"},
        config=config,
    )
    assert third["intent"] == "fact"
    assert third["direct_reply"] is False
    assert third["answer"] == "这是研究回答"
    assert counts["retrieve"] == 2

    contents = [message.content for message in third.get("messages", [])]
    assert "那现在能买吗？" in contents
    assert DIRECT_REPLY_TEMPLATES["restricted"] in contents
    assert "那它的毛利率是多少？" in contents


def test_graph_followup_llm_misclassification_does_not_reject(monkeypatch):
    """续聊省略追问被 LLM 误判 out_of_scope 时，经上下文保护继续走投研流程。"""
    counts = _install_fake_research_nodes(monkeypatch)
    monkeypatch.setattr(
        router_module,
        "invoke_llm",
        lambda prompt: type(
            "FakeLLMResponse",
            (),
            {"content": "out_of_scope", "usage": {}},
        )(),
    )
    graph = build_graph()
    config = {"configurable": {"thread_id": "followup-context"}}

    first = graph.invoke(
        {"question": "分析中国神华 2025 年 ROE"},
        config=config,
    )
    assert first["intent"] == "analyze"

    second = graph.invoke(
        {"question": "那 2023 年呢？"},
        config=config,
    )
    assert second["intent"] == "analyze"
    assert second["direct_reply"] is False
    assert second["answer"] == "这是研究回答"
    assert counts["retrieve"] == 2


# ---------------------------------------------------------------------------
# 长期记忆显式指令分支
# ---------------------------------------------------------------------------

def test_route_after_prepare_turn_and_memory_command_direct_reply():
    """有记忆指令回复时直接走 direct_reply，并清空标记避免下轮误走。"""
    from app.agent.graph import route_after_prepare_turn

    assert route_after_prepare_turn({}) == "router"
    assert route_after_prepare_turn({"memory_command_reply": "  "}) == "router"
    assert route_after_prepare_turn({"memory_command_reply": 123}) == "router"
    assert (
        route_after_prepare_turn({"memory_command_reply": "已记住偏好（输出格式）：回答简洁。"})
        == "direct_reply"
    )

    result = direct_reply(
        {
            "intent": "fact",
            "memory_command_reply": "  已记住偏好（输出格式）：回答简洁。  ",
        }
    )
    assert result["answer"] == "已记住偏好（输出格式）：回答简洁。"
    assert result["direct_reply"] is True
    assert result["memory_command_reply"] == ""
    messages = result["messages"]
    assert len(messages) == 1
    assert isinstance(messages[0], AIMessage)
    assert messages[0].content == result["answer"]


def test_graph_memory_command_skips_router_and_research_nodes(monkeypatch):
    """memory_command_reply 非空时图只经过 prepare_turn → direct_reply → END。"""
    from app.agent.graph import route_after_prepare_turn  # noqa: F401

    def fail(*args: object, **kwargs: object) -> None:
        raise AssertionError("长期记忆指令不应执行投研节点或调用 LLM")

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

    graph = build_graph()
    config = {"configurable": {"thread_id": "memory-command"}}
    result = graph.invoke(
        {
            "question": "记住：回答简洁",
            "memory_command_reply": "已记住偏好（输出格式）：回答简洁。",
        },
        config=config,
    )

    assert result["answer"] == "已记住偏好（输出格式）：回答简洁。"
    assert result["direct_reply"] is True
    assert result["memory_command_reply"] == ""
    contents = [getattr(message, "content", "") for message in result["messages"]]
    assert "记住：回答简洁" in contents
    assert "已记住偏好（输出格式）：回答简洁。" in contents
    assert result["docs"] == []
    assert result["tool_results"] == []
