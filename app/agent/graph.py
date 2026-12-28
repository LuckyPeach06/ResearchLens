"""LangGraph 工作流图：真实节点链路、checkpointer 短期记忆与重试闭环。

当前流程：prepare_turn →（显式长期记忆指令分支）
- 长期记忆指令（``memory_command_reply`` 非空）：prepare_turn → direct_reply
  （固定回复，写入会话历史）→ END，不进入 router / 检索 / 工具 / 校验；
- 投研意图：prepare_turn → router → plan → parse_params →（按计划条件：
  包含 retrieve 步骤时进入 retrieve，回测/因子计划跳过检索直接进入 act）→
  act → answer（compose）→ verify（数字回查 + 引用校验）；
- 范围/合规意图（chitchat / out_of_scope / restricted）：
  router → direct_reply（固定回复）→ END，不检索、不调工具、不校验。

所有投研节点均为真实节点：``answer`` 由 compose 调用 LLM 生成正文并统一
拼装口径说明、参考引用和免责声明；``verify`` 对答案数字和引用进行确定性
校验并触发重试闭环。``router`` 的规则优先 + LLM 兜底会先做合规红线、
寒暄与非投研范围判定，再给出投研意图。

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

Trace 记录
----------
- 默认关闭：``build_graph()`` 返回普通 ``CompiledStateGraph``，不写 Trace，
  已有调用方与离线测试无需改动；
- 显式开启：``build_graph(trace_enabled=True)`` 会为每个节点套上
  ``app.observe.trace.trace_node`` 包装并返回 ``TracedGraph`` 代理，每次
  ``invoke()`` 生成 trace_id 写入 ``ResearchState.trace_id``，在请求结束时
  把节点 span、工具 span 与 run 摘要写入主库 DuckDB 的 ``logs`` schema；
- 失败路径同样记录：节点异常记入对应 span，图异常记入 run 并保留原始
  异常抛出；Trace 持久化失败只记 warning，不影响业务结果；
- 详见 ``docs/observability.md``。
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from langchain_core.messages import HumanMessage, RemoveMessage
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.types import Overwrite

from app.observe.trace import TracedGraph, trace_node

from .memory import HISTORY_TOKEN_BUDGET, compress_history
from .nodes.act import act as act_node
from .nodes.compose import compose as answer_node
from .nodes.direct_reply import direct_reply as direct_reply_node
from .nodes.params import parse_params
from .nodes.planner import plan as plan_node
from .nodes.retrieve import retrieve as retrieve_node
from .nodes.router import DIRECT_REPLY_INTENTS, router
from .nodes.verify import verify as verify_node
from .state import ResearchState


# 单个问题允许的最大重试次数：首次执行 + 最多 2 次重试（共 3 次校验）。
MAX_RETRIES = 2

__all__ = [
    "MAX_RETRIES",
    "act_node",
    "answer_node",
    "build_graph",
    "direct_reply_node",
    "parse_params",
    "plan_node",
    "prepare_retry",
    "prepare_turn",
    "retrieve_node",
    "route_after_parse_params",
    "route_after_prepare_turn",
    "route_after_router",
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
    # 先对上一轮历史做 token 预算压缩，再追加本轮问题，保证当前问题不参与摘要。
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
        # 只在问题非空时追加 HumanMessage，重试不会再次经过本节点导致重复记录。
        message_updates.append(HumanMessage(content=question))

    # 本轮临时字段必须通过 Overwrite 覆盖 append_list reducer，避免旧证据串轮。
    update: dict[str, Any] = {
        "docs": Overwrite([]),
        "citations": Overwrite([]),
        "tool_results": Overwrite([]),
        "notices": Overwrite([]),
        "answer": "",
        "direct_reply": False,
        "query_rewrite": {},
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
    # 路由函数只读状态，重试计数与旧产物清理统一在本节点完成。
    retry_count = state.get("retry_count", 0) + 1
    target = state.get("retry_target") or "retrieve"
    if target not in ("retrieve", "act"):
        # 非法/缺失目标统一回退到 retrieve，保证重试路径始终有合法后继。
        target = "retrieve"

    update: dict[str, Any] = {
        "retry_count": retry_count,
        "retry_target": target,
    }
    if target == "retrieve":
        # 回到检索前清空 docs/citations，防止 append_list 累积上一次的证据。
        update["docs"] = Overwrite([])
        update["citations"] = Overwrite([])
    else:
        # 回到工具前清空 tool_results，避免旧工具结果与新参数结果混在一起。
        update["tool_results"] = Overwrite([])
    return update


def route_after_prepare_turn(state: ResearchState) -> str:
    """prepare_turn 之后的条件路由函数（纯函数，只读状态）。

    参数
    ----
    state:
        工作流共享状态，读取 ``memory_command_reply``。

    返回
    ----
    str
        路由 key：

        - ``"direct_reply"``：``memory_command_reply`` 为非空字符串，说明
          ``/chat`` 路由已执行显式“记住/忘记/清空长期记忆”指令，本轮直接
          走固定回复并结束，不再进入 router / 检索 / 工具 / 校验；
        - ``"router"``：正常投研/范围分类流程，节点顺序与改造前保持一致。
    """
    reply = state.get("memory_command_reply")
    if isinstance(reply, str) and reply.strip():
        # 显式“记住/忘记/清空记忆”指令已经产生回复，直接走固定回复分支。
        return "direct_reply"
    return "router"


def route_after_router(state: ResearchState) -> str:
    """router 之后的条件路由函数（纯函数，只读状态）。

    参数
    ----
    state:
        工作流共享状态，读取 ``intent``。

    返回
    ----
    str
        路由 key：

        - ``"direct_reply"``：``intent`` 属于 ``chitchat / out_of_scope /
          restricted``，进入固定回复节点直接结束，不检索、不调工具；
        - ``"plan"``：投研意图（``fact / compare / analyze / screen /
          backtest`` 或缺失值），进入原有投研流程。
    """
    # 寒暄/非投研/合规红线走固定回复；其余投研意图进入计划节点。
    return (
        "direct_reply"
        if state.get("intent") in DIRECT_REPLY_INTENTS
        else "plan"
    )


def route_after_parse_params(state: ResearchState) -> str:
    """parse_params 之后的条件路由函数：按计划决定是否执行公告检索。

    参数
    ----
    state:
        工作流共享状态，读取 ``plan``。

    返回
    ----
    str
        路由 key：

        - ``"retrieve"``：计划中包含 ``step == "retrieve"`` 的步骤，
          或计划缺失/为空（保持旧行为），进入检索节点；
        - ``"act"``：计划明确不包含检索步骤（如回测/因子查询计划），
          直接进入工具执行节点，避免无关检索与假引用。

    说明
    ----
    检索节点本身不修改计划步骤；该条件边只是让“计划中没有 retrieve”
    的意图跳过检索阶段，其他投研意图（fact / compare / analyze /
    screen）的计划都包含 retrieve 步骤，行为保持不变。
    """
    plan = state.get("plan")
    if not isinstance(plan, (list, tuple)) or not plan:
        # 计划缺失时保持旧行为，默认执行检索。
        return "retrieve"
    # 只有计划明确包含 retrieve 步骤时才进入检索；回测/因子计划直接去 act。
    has_retrieve = any(
        isinstance(step, dict) and step.get("step") == "retrieve"
        for step in plan
    )
    return "retrieve" if has_retrieve else "act"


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
        # 数字与引用校验通过，正常结束。
        return "pass"
    if state.get("retry_count", 0) >= MAX_RETRIES:
        # 重试次数耗尽仍失败，终止链路并保留当前答案与校验错误。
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
    *,
    trace_enabled: bool = False,
    trace_db_path: str | Path | None = None,
) -> CompiledStateGraph | TracedGraph:
    """构建并编译带短期记忆与重试闭环的工作流图。

    参数
    ----
    checkpointer:
        可选的 checkpointer 实例；传 None 时内部创建新的
        ``InMemorySaver``。测试可以每次传入新 saver 隔离历史，后续
        生产环境可替换为持久化 checkpointer。
    trace_enabled:
        是否开启 Trace 记录，默认 ``False``（不写数据库，行为与旧版完全
        一致）。为 True 时每个节点套上 ``trace_node`` 包装，并返回
        ``TracedGraph`` 代理；代理在每次 ``invoke()`` 时自动创建 Trace
        会话并持久化到 ``logs.trace_run`` / ``logs.trace_span``。
    trace_db_path:
        可选的 Trace 持久化数据库路径；仅当 ``trace_enabled=True`` 时生效，
        传 None 时使用默认主库 ``data/research_lens.duckdb``。``trace_enabled``
        为 False 时该参数被忽略，不会创建文件或写库。

    返回
    ----
    CompiledStateGraph | TracedGraph
        默认返回编译后的 ``CompiledStateGraph``；开启 Trace 时返回带
        ``invoke`` 拦截的 ``TracedGraph`` 代理（其余属性如 ``get_state``、
        ``checkpointer`` 透传到底层图）。调用方使用
        ``graph.invoke(input, config={"configurable": {"thread_id": ...}})``
        时必须提供 ``thread_id``，否则 LangGraph 抛出 ``ValueError``。

    说明
    ----
    - 流程：START → prepare_turn → router；router 之后按 ``intent`` 分流：
      范围/合规意图进入 direct_reply → END，投研意图进入 plan →
      parse_params → retrieve → act → answer → verify，verify 之后通过
      条件边决定结束、重试（回到 retrieve/act）或重试次数用尽后终止；
    - ``InMemorySaver`` 仅保存在当前进程内存中，进程退出即丢失；
    - 每次调用 ``build_graph()`` 默认都会创建独立 saver，同一
      ``thread_id`` 的状态不会跨图实例共享；
    - 开启 Trace 时，节点 span 名使用图节点名（``prepare_turn`` / ``router``
      / ``plan`` / ``parse_params`` / ``retrieve`` / ``act`` / ``answer`` /
      ``verify`` / ``prepare_retry``），重试路径会产生重复节点 span；
      工具守卫记录的 tool span 通过父 span ID 挂到当前节点下。
    """
    # 未显式传入 checkpointer 时使用进程内短期记忆；重启后状态由外部持久化恢复。
    saver = checkpointer if checkpointer is not None else InMemorySaver()
    graph = StateGraph(ResearchState)

    # 节点顺序与 Span 名称保持一致：开启 Trace 时统一包一层 trace_node，
    # 未开启时直接注册原函数，避免默认路径产生任何额外开销。
    node_functions: tuple[tuple[str, Any], ...] = (
        ("prepare_turn", prepare_turn),
        ("router", router),
        ("direct_reply", direct_reply_node),
        ("plan", plan_node),
        ("parse_params", parse_params),
        ("retrieve", retrieve_node),
        ("act", act_node),
        ("answer", answer_node),
        ("verify", verify_node),
        ("prepare_retry", prepare_retry),
    )
    for node_name, node_function in node_functions:
        if trace_enabled:
            graph.add_node(node_name, trace_node(node_name, node_function))
        else:
            graph.add_node(node_name, node_function)

    # 主链路：每轮先整理历史与临时字段，再按入口条件分流到固定回复或投研流程。
    graph.add_edge(START, "prepare_turn")
    graph.add_conditional_edges(
        "prepare_turn",
        route_after_prepare_turn,
        {
            "direct_reply": "direct_reply",
            "router": "router",
        },
    )
    graph.add_conditional_edges(
        "router",
        route_after_router,
        {
            "direct_reply": "direct_reply",
            "plan": "plan",
        },
    )
    graph.add_edge("direct_reply", END)
    graph.add_edge("plan", "parse_params")
    graph.add_conditional_edges(
        "parse_params",
        route_after_parse_params,
        {
            "retrieve": "retrieve",
            "act": "act",
        },
    )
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
    # 编译时绑定 checkpointer；开启 Trace 时用代理拦截 invoke 并写节点 span。
    compiled = graph.compile(checkpointer=saver)
    if trace_enabled:
        return TracedGraph(compiled, trace_db_path=trace_db_path)
    return compiled
