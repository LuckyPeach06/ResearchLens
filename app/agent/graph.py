"""LangGraph 工作流图：真实节点链路、checkpointer 短期记忆与重试闭环。

当前流程：prepare_turn → router → plan → parse_params → retrieve → act →
answer（compose）→ verify（数字回查 + 引用校验）。所有节点均为真实节点：
``answer`` 由 compose 调用 LLM 生成正文并统一拼装口径说明、参考引用和
免责声明；``verify`` 对答案数字和引用进行确定性校验并触发重试闭环。

重试闭环
--------
- ``verify_node`` 写入 ``verify_passed / verify_errors / retry_target``；
- ``route_after_verify`` 是纯路由函数：通过则结束；失败且
  ``retry_count < MAX_RETRIES`` 则进入 ``prepare_retry``；达到上限则终止；
- ``prepare_retry`` 把 ``retry_count`` 加 1，并清理重试目标阶段上一次尝试的
  产物（回到 retrieve 清 docs/citations，回到 act 清 tool_results）；
- ``route_retry_target`` 根据 ``retry_target`` 选择回到 retrieve 或 act。

短期记忆机制
------------
1. ``build_graph()`` 在编译时接入 checkpointer（默认 ``InMemorySaver``），
   每次节点执行后按 ``thread_id`` 保存一份 ``ResearchState`` 快照；
2. 调用方必须在 ``config={"configurable": {"thread_id": "..."}}`` 中提供
   会话标识：同一 ``thread_id`` 再次调用会恢复上一轮状态，不同
   ``thread_id`` 完全隔离；
3. ``messages`` 使用 ``add_messages`` reducer，跨轮累积完整的用户/助手
   消息历史；``prepare_turn`` 每轮写入一条 ``HumanMessage``，``answer_node``
   在回答时写入一条 ``AIMessage``；
4. 每轮开始时 ``prepare_turn`` 用 ``Overwrite`` 清空只属于本轮的证据与
   结果字段（docs / citations / tool_results / notices / answer），并重置
   重试与校验状态，避免上一轮内容污染本轮回答，同时保留 messages 等
   会话级上下文；
5. 会话内记忆压缩：``prepare_turn`` 在追加本轮用户消息前检查上一轮结束时
   的历史消息与 ``memory_summary``，超出历史 token 预算时保留最近轮原文、
   把更早消息压缩进滚动摘要，并移除已被摘要的旧消息；摘要 LLM 失败时由
   ``app.agent.memory`` 内部退回确定性截断兜底，不中断主流程。
"""

from __future__ import annotations

from typing import Any

from langchain_core.messages import HumanMessage, RemoveMessage
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.types import Overwrite

from .memory import HISTORY_TOKEN_BUDGET, compress_history
from .nodes.act import act as act_node
from .nodes.compose import compose as answer_node
from .nodes.params import parse_params
from .nodes.planner import plan as plan_node
from .nodes.retrieve import retrieve as retrieve_node
from .nodes.router import router
from .nodes.verify import verify as verify_node
from .state import ResearchState


# 单个问题允许的最大重试次数：首次执行 + 最多 2 次重试（共 3 次校验）。
MAX_RETRIES = 2

__all__ = [
    "MAX_RETRIES",
    "act_node",
    "answer_node",
    "build_graph",
    "parse_params",
    "plan_node",
    "prepare_retry",
    "prepare_turn",
    "retrieve_node",
    "route_after_verify",
    "route_retry_target",
    "router",
    "verify_node",
]


def prepare_turn(state: ResearchState) -> dict[str, Any]:
    """每轮开始前压缩历史、重置本轮字段，并把用户问题追加到消息历史。

    参数
    ----
    state:
        LangGraph 当前共享状态；读取 ``question`` 用于写入本轮用户消息，
        读取 ``messages`` 与 ``memory_summary`` 判断是否需要压缩历史。

    返回
    ----
    dict[str, Any]
        本轮增量：

        - ``messages``：问题非空时追加一条 ``HumanMessage``。重试只回到
          retrieve/act，不会重新经过本节点，因此每轮用户问题只记录一次；
          若本轮开始前触发了历史压缩，列表中先包含针对被摘要旧消息的
          ``RemoveMessage``，由 ``add_messages`` reducer 从历史中移除；
        - ``memory_summary``：仅在历史超出预算触发压缩时写入新的滚动摘要，
          未触发压缩时保持原值不变；
        - ``docs / citations / tool_results / notices`` 使用
          ``Overwrite([])`` 覆盖为空列表。这些字段的 reducer 是
          ``append_list``，普通返回 ``[]`` 不会清除旧值，必须通过
          ``Overwrite`` 绕过 reducer 才能重置；
        - ``answer`` 是普通字段，直接返回空字符串覆盖；
        - ``retry_count / verify_passed / verify_errors / retry_target``
          重置为初值，避免上一轮的失败计数和校验报错影响本轮。

    说明
    ----
    - 在追加本轮 ``HumanMessage`` 之前压缩上一轮结束时的历史，当前问题不会
      被写入摘要，也不会在压缩时被移除；
    - 历史压缩复用 ``app.agent.memory.compress_history``：预算内零 LLM 调用，
      超预算时保留最近轮原文、把更早消息滚入摘要；摘要失败在内部兜底，
      本节点不会因摘要 LLM 异常而中断；
    - 不重置 ``messages`` 中未被压缩的历史消息：对话历史需要跨轮保留；
    - 不重置 ``code / codes / time_scope``：它们可能由本轮入口传入，
      也暂作为最小的跨轮实体/时间上下文保留。
    """
    raw_messages = state.get("messages")
    previous_messages = (
        raw_messages if isinstance(raw_messages, (list, tuple)) else []
    )
    raw_summary = state.get("memory_summary")
    existing_summary = raw_summary if isinstance(raw_summary, str) else ""
    compression = compress_history(
        previous_messages,
        summary=existing_summary,
        max_tokens=HISTORY_TOKEN_BUDGET,
    )

    message_updates: list[Any] = []
    if compression.compressed:
        # 被摘要的旧消息通过 RemoveMessage 从 checkpoint 消息历史中移除；
        # 缺少 id 的消息无法被 reducer 定位，保留在历史中由预算格式化兜底。
        for message in compression.removed_messages:
            message_id = getattr(message, "id", None)
            if message_id:
                message_updates.append(RemoveMessage(id=message_id))

    question = state.get("question")
    if isinstance(question, str) and question:
        message_updates.append(HumanMessage(content=question))

    update: dict[str, Any] = {
        "docs": Overwrite([]),
        "citations": Overwrite([]),
        "tool_results": Overwrite([]),
        "notices": Overwrite([]),
        "answer": "",
        "retry_count": 0,
        "verify_passed": False,
        "verify_errors": [],
        "retry_target": "",
    }
    if message_updates:
        update["messages"] = message_updates
    if compression.compressed:
        update["memory_summary"] = compression.summary
    return update


def prepare_retry(state: ResearchState) -> dict[str, Any]:
    """校验失败后准备重试：累加计数并清理重试目标阶段的旧产物。

    参数
    ----
    state:
        工作流共享状态，读取 ``retry_count`` 和 ``retry_target``。

    返回
    ----
    dict[str, Any]
        增量状态：``retry_count`` 加 1；``retry_target`` 归一化为
        ``"retrieve"`` 或 ``"act"``；同时按目标清理旧产物：

        - 回到 retrieve：用 ``Overwrite([])`` 清空 ``docs / citations``；
        - 回到 act：用 ``Overwrite([])`` 清空 ``tool_results``。

    说明
    ----
    这些字段的 reducer 是 ``append_list``，若不清空，重试会不断追加
    重复或过期的证据/工具结果；路由函数本身不能修改状态，所以计数
    和清理都放在本节点完成。
    """
    retry_count = state.get("retry_count", 0) + 1
    target = state.get("retry_target") or "retrieve"
    if target not in ("retrieve", "act"):
        target = "retrieve"

    update: dict[str, Any] = {
        "retry_count": retry_count,
        "retry_target": target,
    }
    if target == "retrieve":
        update["docs"] = Overwrite([])
        update["citations"] = Overwrite([])
    else:
        update["tool_results"] = Overwrite([])
    return update


def route_after_verify(state: ResearchState) -> str:
    """verify 之后的条件路由函数（纯函数，只读状态）。

    参数
    ----
    state:
        工作流共享状态，读取 ``verify_passed`` 和 ``retry_count``。

    返回
    ----
    str
        路由 key：

        - ``"pass"``：校验通过，流程结束；
        - ``"give_up"``：校验失败且 ``retry_count >= MAX_RETRIES``，
          重试次数用尽，流程终止；
        - ``"retry"``：校验失败且还有重试次数，进入 ``prepare_retry``。
    """
    if state.get("verify_passed"):
        return "pass"
    if state.get("retry_count", 0) >= MAX_RETRIES:
        return "give_up"
    return "retry"


def route_retry_target(state: ResearchState) -> str:
    """重试准备之后的条件路由函数：决定回到 retrieve 还是 act。

    参数
    ----
    state:
        工作流共享状态，读取 ``retry_target``。

    返回
    ----
    str
        ``"act"`` 当 ``retry_target == "act"``；其他情况（包括缺失、空串
        或非法值）统一返回 ``"retrieve"``，保证重试路径总是合法的。
    """
    return "act" if state.get("retry_target") == "act" else "retrieve"


def build_graph(
    checkpointer: BaseCheckpointSaver | None = None,
) -> CompiledStateGraph:
    """构建并编译带短期记忆与重试闭环的工作流图。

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
    - 流程：START → prepare_turn → router → plan → parse_params →
      retrieve → act → answer → verify；verify 之后通过条件边决定结束、
      重试（回到 retrieve/act）或重试次数用尽后终止；
    - ``InMemorySaver`` 仅保存在当前进程内存中，进程退出即丢失；
    - 每次调用 ``build_graph()`` 默认都会创建独立 saver，同一
      ``thread_id`` 的状态不会跨图实例共享。
    """
    saver = checkpointer if checkpointer is not None else InMemorySaver()
    graph = StateGraph(ResearchState)
    graph.add_node("prepare_turn", prepare_turn)
    graph.add_node("router", router)
    graph.add_node("plan", plan_node)
    graph.add_node("parse_params", parse_params)
    graph.add_node("retrieve", retrieve_node)
    graph.add_node("act", act_node)
    graph.add_node("answer", answer_node)
    graph.add_node("verify", verify_node)
    graph.add_node("prepare_retry", prepare_retry)

    graph.add_edge(START, "prepare_turn")
    graph.add_edge("prepare_turn", "router")
    graph.add_edge("router", "plan")
    graph.add_edge("plan", "parse_params")
    graph.add_edge("parse_params", "retrieve")
    graph.add_edge("retrieve", "act")
    graph.add_edge("act", "answer")
    graph.add_edge("answer", "verify")

    graph.add_conditional_edges(
        "verify",
        route_after_verify,
        {
            "pass": END,
            "give_up": END,
            "retry": "prepare_retry",
        },
    )
    graph.add_conditional_edges(
        "prepare_retry",
        route_retry_target,
        {
            "retrieve": "retrieve",
            "act": "act",
        },
    )
    return graph.compile(checkpointer=saver)
