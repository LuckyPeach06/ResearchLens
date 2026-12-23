"""最小可运行的 LangGraph 工作流骨架（带 checkpointer 短期记忆）。

当前流程：prepare_turn → plan（mock）→ retrieve（mock）→ answer（mock），
用于验证工作流骨架、共享状态合并和基于 ``thread_id`` 的多轮短期记忆。
后续会逐步替换为真实节点（router → planner → parse_params → retrieve →
act → verify → compose）。

短期记忆机制
------------
1. ``build_graph()`` 在编译时接入 checkpointer（默认 ``InMemorySaver``），
   每次节点执行后按 ``thread_id`` 保存一份 ``ResearchState`` 快照；
2. 调用方必须在 ``config={"configurable": {"thread_id": "..."}}`` 中提供
   会话标识：同一 ``thread_id`` 再次调用会恢复上一轮状态，不同
   ``thread_id`` 完全隔离；
3. ``messages`` 使用 ``add_messages`` reducer，跨轮累积完整的用户/助手
   消息历史；``plan_node`` 写入用户消息，``answer_node`` 写入助手消息；
4. 每轮开始时 ``prepare_turn`` 用 ``Overwrite`` 清空只属于本轮的证据与
   结果字段（docs / citations / tool_results / notices / answer），避免
   上一轮内容污染本轮回答，同时保留 messages 等会话级上下文。
"""

from __future__ import annotations

from typing import Any

from langchain_core.messages import AIMessage, HumanMessage
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.types import Overwrite

from .state import ResearchState


def prepare_turn(state: ResearchState) -> dict[str, Any]:
    """每轮开始前重置只属于本轮的状态字段。

    参数
    ----
    state:
        LangGraph 当前共享状态；本节点不读取其内容，仅利用 LangGraph
        节点签名接收状态并返回需要覆盖的字段。

    返回
    ----
    dict[str, Any]
        本轮临时字段的清空增量：

        - ``docs / citations / tool_results / notices`` 使用
          ``Overwrite([])`` 覆盖为空列表。这些字段的 reducer 是
          ``append_list``，普通返回 ``[]`` 不会清除旧值，必须通过
          ``Overwrite`` 绕过 reducer 才能重置；
        - ``answer`` 是普通字段，直接返回空字符串覆盖。

    说明
    ----
    - 不重置 ``messages``：对话历史需要跨轮保留，供多轮上下文使用；
    - 不重置 ``code / codes / time_scope``：它们可能由本轮入口传入，
      也暂作为最小的跨轮实体/时间上下文保留。
    """
    return {
        "docs": Overwrite([]),
        "citations": Overwrite([]),
        "tool_results": Overwrite([]),
        "notices": Overwrite([]),
        "answer": "",
    }


def plan_node(state: ResearchState) -> dict[str, Any]:
    """mock 规划节点：生成占位计划并把用户问题追加到消息历史。

    参数
    ----
    state:
        工作流共享状态，读取 ``question``。

    返回
    ----
    dict[str, Any]
        增量状态：占位 ``plan`` 列表，以及包含本轮 ``HumanMessage`` 的
        ``messages`` 列表（由 ``add_messages`` reducer 追加到历史）。
    """
    question = state.get("question", "")
    return {
        "plan": [
            f"检索与「{question}」相关的财报/公告",
            "调用财务指标工具核对数字",
            "生成带引用的结论",
        ],
        "messages": [HumanMessage(content=question)],
    }


def retrieve_node(state: ResearchState) -> dict[str, Any]:
    """mock 检索节点：返回一条占位检索片段和引用。

    参数
    ----
    state:
        工作流共享状态，读取 ``question`` 用于构造占位文本。

    返回
    ----
    dict[str, Any]
        增量状态：包含一条 mock 片段的 ``docs`` 与对应 ``citations``。

    说明
    ----
    后续替换为真实混合检索节点（BM25 + Qdrant + Rerank）。
    """
    question = state.get("question", "")
    docs = [
        {
            "doc_id": "mock-001",
            "text": f"（mock 检索结果）与「{question}」相关的财报片段。",
            "score": 0.9,
        }
    ]
    return {
        "docs": docs,
        "citations": [{"doc_id": "mock-001", "page": 1}],
    }


def answer_node(state: ResearchState) -> dict[str, Any]:
    """mock 回答节点：基于首条检索片段生成占位答案并追加助手消息。

    参数
    ----
    state:
        工作流共享状态，读取 ``question`` 和 ``docs``。

    返回
    ----
    dict[str, Any]
        增量状态：``answer`` 占位答案，以及包含本轮 ``AIMessage`` 的
        ``messages`` 列表（由 ``add_messages`` reducer 追加到历史）。

    说明
    ----
    后续替换为 compose 节点：接入 ChatOpenAI/DeepSeek，生成带引用和
    免责声明的答案。
    """
    question = state.get("question", "")
    docs = state.get("docs", [])
    evidence = docs[0]["text"] if docs else "无"
    answer = f"[mock answer]\n问题：{question}\n依据：{evidence}\n"
    return {
        "answer": answer,
        "messages": [AIMessage(content=answer)],
    }


def build_graph(
    checkpointer: BaseCheckpointSaver | None = None,
) -> CompiledStateGraph:
    """构建并编译带短期记忆的工作流图。

    参数
    ----
    checkpointer:
        可选的 checkpointer 实例；传 None 时内部创建新的
        ``InMemorySaver``。测试可以每次传入新 saver 隔离历史，后续
        生产环境可替换为持久化 checkpointer。

    返回
    ----
    CompiledStateGraph
        编译后的工作流图，已接入 checkpointer。调用方使用
        ``graph.invoke(input, config={"configurable": {"thread_id": ...}})``
        时必须提供 ``thread_id``，否则 LangGraph 抛出 ``ValueError``。

    说明
    ----
    - ``InMemorySaver`` 仅保存在当前进程内存中，进程退出即丢失；
    - 每次调用 ``build_graph()`` 默认都会创建独立 saver，同一
      ``thread_id`` 的状态不会跨图实例共享。
    """
    saver = checkpointer if checkpointer is not None else InMemorySaver()
    graph = StateGraph(ResearchState)
    graph.add_node("prepare_turn", prepare_turn)
    graph.add_node("plan", plan_node)
    graph.add_node("retrieve", retrieve_node)
    graph.add_node("answer", answer_node)

    graph.add_edge(START, "prepare_turn")
    graph.add_edge("prepare_turn", "plan")
    graph.add_edge("plan", "retrieve")
    graph.add_edge("retrieve", "answer")
    graph.add_edge("answer", END)
    return graph.compile(checkpointer=saver)


__all__ = [
    "answer_node",
    "build_graph",
    "plan_node",
    "prepare_turn",
    "retrieve_node",
]
