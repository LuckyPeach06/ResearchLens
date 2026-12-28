"""`/chat` SSE 流式接口。

本模块是服务化阶段的最小 SSE 骨架：接收用户问题，通过 LangGraph
``graph.stream(stream_mode="updates")`` 按节点完成情况推送进度，答案正文
支持逐块增量（``reset`` / ``delta``），整张图结束后下发最终答案，并处理
心跳、客户端断连、流式超时与图执行异常。

SSE 协议（线格式统一为 ``event: <name>\\ndata: <json>\\n\\n``）
------------------------------------------------------------
- ``start``：请求开始，data 为 ``{"thread_id": "..."}``；
- ``progress``：节点执行完成，data 为
  ``{"node": "router", "status": "ok", "summary": {...}}``；
  summary 只包含安全摘要（如 intent、工具名、计数、verify_passed），
  不包含公告原文、Prompt 或完整答案；
- ``reset``：当前答案草稿重置，data 为 ``{"scope": "answer"}``；compose
  每次开始生成正文前发送（verify 失败重试时会再次发送），客户端收到后
  清空已显示的草稿文本；
- ``delta``：LLM 结论正文增量，data 为 ``{"seq": 1, "text": "..."}``；
  ``seq`` 在每个 ``reset`` 后从 1 重新递增；只包含正文，不含口径说明、
  提示、参考引用和免责声明；
- ``answer``：整张图结束且 verify 流程结束后下发一次最终答案，data 包含
  ``answer / citations / notices / verify_passed / retry_count / intent /
  thread_id``（如状态中有 ``trace_id`` 也会附带）；这是权威结果，会替换
  之前展示的流式草稿；
- ``done``：正常结束，data 为 ``{"status": "ok", "thread_id": "..."}``；
- ``error``：超时或图执行异常，data 为
  ``{"status": "error", "code": "timeout" | "stream_error", "message": "..."}``；
- 心跳：长时间没有事件时输出 SSE 注释行 ``: keep-alive``。

设计说明
--------
1. **不阻塞事件循环**：LangGraph 节点是同步函数（LLM / 检索 / DuckDB 均为
   同步调用），因此在后台 daemon 线程中消费 ``graph.stream``，通过
   ``asyncio.Queue`` + ``call_soon_threadsafe`` 把 SSE 文本交给异步生成器；
2. **心跳与断连**：异步生成器在等待事件时按心跳间隔输出注释行，并检查
   ``request.is_disconnected()``；客户端断连或超时后设置 ``stop_event``，
   后台线程不再向队列写入；Python 无法强制终止正在执行的节点线程，
   这一限制与工具守卫一致；
3. **答案只在最终状态发送**：``answer`` 节点可能在 verify 失败后重试，
   进度事件只报告 ``answer_length``，最终答案统一从图结束后的
   ``graph.get_state(config).values`` 读取，避免把未校验草稿当最终答案；
   ``reset`` / ``delta`` 只是流式展示用的未校验草稿，最终仍由 ``answer``
   替换；
4. **基础校验、请求守卫与会话记录**：``POST /chat`` 的 ``Content-Type`` /
   请求体大小与按客户端 IP 限流由 ``app.api.guard`` 中间件处理（415 / 413 /
   429）；question / thread_id 语义校验复用 guard 规则（422）；流式总超时
   使用 guard ``Deadline``，首次进度前失败按 ``RetryPolicy`` 自动重试；
   进入路由后调用会话存储 ``ensure`` 注册或续聊会话（``thread_id`` 即
   ``session_id``），SSE 事件格式保持不变；
5. **流式正文与 Trace**：后台线程通过
   ``app.agent.streaming.capture_answer_stream`` 捕获 compose 产生的正文
   增量并转为 ``reset`` / ``delta`` 事件；``stop_event`` 置位后事件被
   丢弃。开启 Trace 时，FastAPI 应用使用 ``TracedGraph``，``/chat`` 的
   ``graph.stream`` 由 ``TracedGraph.stream()`` 统一记录节点、工具与 LLM
   用量 Trace；``/chat`` 本身不直接读写 Trace 表。
"""

from __future__ import annotations

import asyncio
import json
import logging
import threading
from collections.abc import AsyncIterator, Mapping
from typing import Any

from fastapi import APIRouter, Depends, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, ConfigDict, Field, field_validator

from app.agent.long_term_memory import (
    execute_memory_command,
    extract_analysis_memory,
    format_long_term_memory,
)
from app.agent.streaming import (
    STREAM_EVENT_DELTA,
    STREAM_EVENT_RESET,
    AnswerStreamEvent,
    capture_answer_stream,
)
from app.api.auth import UserResponse, get_current_user
from app.api.guard import (
    GuardError,
    MAX_QUESTION_LENGTH,
    MAX_THREAD_ID_LENGTH,
    Deadline,
    RetryPolicy,
    redact_sensitive_text,
    validate_question_text,
    validate_thread_id_text,
)
# generate_thread_id 由会话模块统一维护（session_id 与 thread_id 同值），
# 此处重新导出以保持 ``app.api.chat.generate_thread_id`` 的兼容入口。
from app.api.sessions import (
    SessionStore,
    generate_thread_id,
    get_session_store,
)
from app.config import Settings, settings
from app.storage.app_db import (
    SessionOwnershipError,
    deserialize_graph_state,
)

logger = logging.getLogger(__name__)

# SSE 响应头：禁用缓存与代理缓冲，保持长连接。
SSE_MEDIA_TYPE = "text/event-stream"
SSE_HEADERS: dict[str, str] = {
    "Cache-Control": "no-cache",
    "Connection": "keep-alive",
    "X-Accel-Buffering": "no",
}

# 心跳注释行：SSE 规范以 ":" 开头的行是注释，客户端会忽略。
HEARTBEAT_COMMENT = ": keep-alive\n\n"

# 错误信息最大展示长度，避免把过长异常文本整段返回给客户端。
MAX_ERROR_MESSAGE_LENGTH = 500

__all__ = [
    "ChatRequest",
    "HEARTBEAT_COMMENT",
    "MAX_QUESTION_LENGTH",
    "MAX_THREAD_ID_LENGTH",
    "SSE_HEADERS",
    "SSE_MEDIA_TYPE",
    "build_answer_payload",
    "build_error_payload",
    "chat_stream",
    "format_sse_event",
    "generate_thread_id",
    "get_graph",
    "router",
    "summarize_node_update",
]


# ---------------------------------------------------------------------------
# 请求模型
# ---------------------------------------------------------------------------


class ChatRequest(BaseModel):
    """`/chat` 请求体。

    属性
    ----
    question:
        用户问题；去除首尾空白后必须非空，最大长度 2000 字符。
    thread_id:
        可选的会话 ID；不传时由服务端生成 ``chat-<12位十六进制>`` 并在
        ``start`` 事件中返回；显式传入时必须是非空字符串，最长 128 字符，
        且只允许字母、数字、下划线与连字符。首次使用的 ``thread_id`` 会
        自动注册为会话，后续相同 ``thread_id`` 续聊同一会话。
    """

    question: str = Field(min_length=1, max_length=MAX_QUESTION_LENGTH)
    thread_id: str | None = Field(
        default=None,
        min_length=1,
        max_length=MAX_THREAD_ID_LENGTH,
    )
    model_config = ConfigDict(extra="forbid")

    @field_validator("question")
    @classmethod
    def _validate_question(cls, value: str) -> str:
        """复用请求守卫的问题校验规则（去空白、长度、控制字符）。"""
        return validate_question_text(value)

    @field_validator("thread_id")
    @classmethod
    def _validate_thread_id(cls, value: str | None) -> str | None:
        """复用请求守卫的 thread_id 白名单校验规则。"""
        return validate_thread_id_text(value)


# ---------------------------------------------------------------------------
# SSE 文本格式化与事件摘要
# ---------------------------------------------------------------------------


def format_sse_event(event: str, data: Mapping[str, Any]) -> str:
    """把事件名与数据字典格式化为一条 SSE 文本块。

    参数
    ----
    event:
        SSE 事件名，必须是非空字符串且不能包含换行。
    data:
        事件数据映射；序列化为单行 JSON（中文不转义）。

    返回
    ----
    str
        形如 ``event: <name>\\ndata: <json>\\n\\n`` 的文本块。

    异常
    ----
    ValueError
        事件名为空、不是字符串或包含换行符时抛出。
    TypeError
        ``data`` 不是 Mapping 时抛出。
    """
    if (
        not isinstance(event, str)
        or not event.strip()
        or "\n" in event
        or "\r" in event
    ):
        raise ValueError("SSE 事件名必须是非空单行字符串")
    if not isinstance(data, Mapping):
        raise TypeError("SSE 事件数据必须是映射")
    payload = json.dumps(
        dict(data),
        ensure_ascii=False,
        default=str,
        allow_nan=False,
    )
    return f"event: {event}\ndata: {payload}\n\n"


def _truncate_text(text: str, limit: int) -> str:
    """把文本截断到指定长度；发生截断时末尾保留 ``"..."``。"""
    if len(text) <= limit:
        return text
    if limit <= 3:
        return text[:limit]
    return text[: limit - 3] + "..."


def _summarize_time_scope(value: Any) -> dict[str, Any]:
    """提取时间口径的安全摘要，只保留约定字段并截断说明文案。"""
    if not isinstance(value, Mapping):
        return {}
    summary: dict[str, Any] = {}
    mode = value.get("mode")
    if isinstance(mode, str):
        summary["mode"] = mode
    years = value.get("years")
    if isinstance(years, (list, tuple)):
        summary["years"] = [
            item
            for item in years[:10]
            if isinstance(item, int) and not isinstance(item, bool)
        ]
    periods = value.get("periods")
    if isinstance(periods, (list, tuple)):
        summary["periods"] = [
            item for item in periods[:10] if isinstance(item, str)
        ]
    assumption = value.get("assumption")
    if isinstance(assumption, str):
        summary["assumption"] = _truncate_text(assumption, 200)
    return summary


def summarize_node_update(node: str, update: Any) -> dict[str, Any]:
    """把节点增量更新转换为适合 SSE ``progress`` 事件的安全摘要。

    参数
    ----
    node:
        节点名（``prepare_turn`` / ``router`` / ``plan`` / ``parse_params`` /
        ``retrieve`` / ``act`` / ``answer`` / ``verify`` / ``prepare_retry``）。
    update:
        节点返回的增量字典；非 Mapping 时返回空摘要。

    返回
    ----
    dict[str, Any]
        只包含可对外展示的计数、状态、意图、工具名等安全字段：

        - ``router`` → ``intent``；
        - ``plan`` → ``tools``（计划中非空工具名列表）；
        - ``parse_params`` → ``code / codes / time_scope``；
        - ``retrieve`` → ``docs_count / citations_count``；
        - ``act`` → ``tool_results_count / tools``（工具名与状态）；
        - ``answer`` → ``answer_length``（不发送正文）；
        - ``verify`` → ``verify_passed / verify_errors_count / retry_target``；
        - ``prepare_retry`` → ``retry_target / retry_count``；
        - ``direct_reply`` 及其他节点返回空字典。

    说明
    ----
    不返回公告原文、Prompt、答案正文或错误详情，避免 SSE 进度事件泄露
    中间内容；未知节点统一返回空摘要。
    """
    if not isinstance(update, Mapping):
        return {}

    if node == "router":
        intent = update.get("intent")
        return {"intent": intent} if isinstance(intent, str) else {}

    if node == "plan":
        raw_plan = update.get("plan")
        tools: list[str] = []
        if isinstance(raw_plan, (list, tuple)):
            for step in raw_plan:
                if not isinstance(step, Mapping):
                    continue
                tool = step.get("tool")
                if isinstance(tool, str) and tool.strip():
                    tools.append(tool)
        return {"tools": tools}

    if node == "parse_params":
        summary: dict[str, Any] = {}
        code = update.get("code")
        if isinstance(code, str) and code:
            summary["code"] = code
        codes = update.get("codes")
        if isinstance(codes, (list, tuple)):
            summary["codes"] = [
                item for item in codes[:20] if isinstance(item, str)
            ]
        time_scope = _summarize_time_scope(update.get("time_scope"))
        if time_scope:
            summary["time_scope"] = time_scope
        return summary

    if node == "retrieve":
        summary = {}
        docs = update.get("docs")
        if isinstance(docs, (list, tuple)):
            summary["docs_count"] = len(docs)
        citations = update.get("citations")
        if isinstance(citations, (list, tuple)):
            summary["citations_count"] = len(citations)
        return summary

    if node == "act":
        raw_results = update.get("tool_results")
        results = (
            raw_results if isinstance(raw_results, (list, tuple)) else []
        )
        tools: list[dict[str, str]] = []
        for item in results[:20]:
            if not isinstance(item, Mapping):
                continue
            tool = item.get("tool")
            status = item.get("status")
            tools.append(
                {
                    "name": tool if isinstance(tool, str) else "unknown",
                    "status": status if isinstance(status, str) else "unknown",
                }
            )
        return {
            "tool_results_count": len(results),
            "tools": tools,
        }

    if node == "answer":
        answer = update.get("answer")
        if isinstance(answer, str):
            return {"answer_length": len(answer)}
        return {}

    if node == "verify":
        summary = {}
        if "verify_passed" in update:
            summary["verify_passed"] = bool(update.get("verify_passed"))
        errors = update.get("verify_errors")
        if isinstance(errors, (list, tuple)):
            summary["verify_errors_count"] = len(errors)
        retry_target = update.get("retry_target")
        if isinstance(retry_target, str):
            summary["retry_target"] = retry_target
        return summary

    if node == "prepare_retry":
        summary = {}
        retry_target = update.get("retry_target")
        if isinstance(retry_target, str):
            summary["retry_target"] = retry_target
        retry_count = update.get("retry_count")
        if isinstance(retry_count, int) and not isinstance(retry_count, bool):
            summary["retry_count"] = retry_count
        return summary

    return {}


def build_answer_payload(
    state: Mapping[str, Any],
    *,
    thread_id: str,
) -> dict[str, Any]:
    """从图最终状态构造 ``answer`` 事件数据。

    参数
    ----
    state:
        图执行结束后的最终状态（``graph.get_state(config).values``）。
    thread_id:
        本次请求使用的会话 ID。

    返回
    ----
    dict[str, Any]
        包含 ``answer / citations / notices / verify_passed / retry_count /
        intent / thread_id``；状态中存在非空字符串 ``trace_id`` 时一并附带。
    """
    raw_answer = state.get("answer")
    answer = raw_answer if isinstance(raw_answer, str) else ""

    raw_citations = state.get("citations")
    citations = (
        list(raw_citations)
        if isinstance(raw_citations, (list, tuple))
        else []
    )
    raw_notices = state.get("notices")
    notices = (
        [str(item) for item in raw_notices]
        if isinstance(raw_notices, (list, tuple))
        else []
    )

    raw_retry_count = state.get("retry_count")
    retry_count = (
        raw_retry_count
        if isinstance(raw_retry_count, int)
        and not isinstance(raw_retry_count, bool)
        and raw_retry_count >= 0
        else 0
    )
    raw_intent = state.get("intent")
    intent = raw_intent if isinstance(raw_intent, str) else ""

    payload: dict[str, Any] = {
        "answer": answer,
        "citations": citations,
        "notices": notices,
        "verify_passed": bool(state.get("verify_passed")),
        "retry_count": retry_count,
        "intent": intent,
        "thread_id": thread_id,
    }
    if state.get("direct_reply") is True:
        payload["direct_reply"] = True
    trace_id = state.get("trace_id")
    if isinstance(trace_id, str) and trace_id:
        payload["trace_id"] = trace_id
    return payload


def build_error_payload(
    code: str,
    *,
    error: BaseException | None = None,
    message: str | None = None,
) -> dict[str, Any]:
    """构造 ``error`` 事件数据。

    参数
    ----
    code:
        错误码：``timeout`` 表示流式超时，``stream_error`` 表示图执行失败。
    error:
        可选异常对象；未传 ``message`` 时使用异常文本（截断到 500 字符）。
    message:
        可选的直接错误信息（同样截断）；优先于 ``error``。

    返回
    ----
    dict[str, Any]
        ``{"status": "error", "code": code, "message": "..."}``。
    """
    if message is None:
        if error is not None:
            text = str(error).strip() or type(error).__name__
        else:
            text = ""
    else:
        text = str(message).strip()
    text = redact_sensitive_text(text)
    return {
        "status": "error",
        "code": code,
        "message": _truncate_text(text, MAX_ERROR_MESSAGE_LENGTH),
    }


# ---------------------------------------------------------------------------
# 图获取与配置
# ---------------------------------------------------------------------------


def get_graph(request: Request) -> Any:
    """从 FastAPI 应用状态中获取工作流图实例。

    参数
    ----
    request:
        当前请求；应用创建时（``create_app``）已把图实例挂在
        ``app.state.graph``。

    返回
    ----
    Any
        已编译的 LangGraph 图或测试注入的假图对象。
    """
    return request.app.state.graph


def _get_chat_settings(request: Request) -> Settings:
    """读取应用当前生效配置（优先 ``app.state.settings``，回退全局 settings）。"""
    current = getattr(request.app.state, "settings", None)
    return current if current is not None else settings


# ---------------------------------------------------------------------------
# 流式执行：后台线程消费 graph.stream + 异步生成器发送 SSE
# ---------------------------------------------------------------------------


def load_long_term_memory_context(
    memory_store: Any | None,
    user_id: str | None,
) -> str:
    """尽力加载当前用户的长期记忆上下文文本。

    参数
    ----
    memory_store:
        ``SqliteMemoryStore`` 或具备 ``list_memories`` 方法的存储对象；
        为 None 时直接返回空字符串。
    user_id:
        当前登录用户 ID；缺失或空白时返回空字符串。

    返回
    ----
    str
        由偏好与历史分析摘要格式化得到的上下文；没有记忆时为空字符串。

    说明
    ----
    长期记忆是旁路能力：读取/格式化异常只记录 warning 并返回空字符串，
    不能阻断本轮问答。
    """
    if memory_store is None or not isinstance(user_id, str) or not user_id.strip():
        return ""
    try:
        preferences = memory_store.list_memories(
            user_id,
            kind="preference",
        )
        analysis = memory_store.list_memories(
            user_id,
            kind="analysis",
        )
        return format_long_term_memory(preferences, analysis)
    except Exception as exc:  # noqa: BLE001 - 记忆读取失败不阻断问答
        logger.warning(
            "读取长期记忆上下文失败（user_id=%s）：%s: %s",
            user_id,
            type(exc).__name__,
            exc,
        )
        return ""


def save_analysis_memory_best_effort(
    memory_store: Any | None,
    user_id: str | None,
    session_id: str,
    state: Mapping[str, Any] | None,
) -> bool:
    """尽力把本轮成功分析摘要写入长期记忆。

    参数
    ----
    memory_store:
        长期记忆存储对象；为 None 时直接返回 False。
    user_id:
        当前登录用户 ID。
    session_id:
        来源会话 ID（thread_id）。
    state:
        图最终状态；由 ``extract_analysis_memory`` 判断是否满足保存条件
        （verify 通过、非固定回复、结论正文非空）。

    返回
    ----
    bool
        实际写入成功返回 True；不满足条件、未启用或异常时返回 False。

    说明
    ----
    写入失败只记录 warning，不影响已经生成的答案与 SSE 事件流程。
    """
    if (
        memory_store is None
        or not isinstance(user_id, str)
        or not user_id.strip()
        or not isinstance(state, Mapping)
    ):
        return False
    try:
        memory = extract_analysis_memory(state)
        if memory is None:
            return False
        memory_store.save_analysis(
            user_id,
            code=memory.get("code"),
            company_name=memory.get("company_name"),
            period=memory.get("period"),
            question=memory.get("question"),
            conclusion=memory.get("conclusion"),
            citations=memory.get("citations") or [],
            trace_id=memory.get("trace_id"),
            session_id=session_id,
        )
        return True
    except Exception as exc:  # noqa: BLE001 - 记忆写入失败不阻断回答
        logger.warning(
            "保存长期分析记忆失败（user_id=%s）：%s: %s",
            user_id,
            type(exc).__name__,
            exc,
        )
        return False


def _format_payload_exception(exc: BaseException) -> str:
    """把图执行异常转换为单行错误文本（不含 traceback，截断并脱敏）。"""
    text = str(exc).strip() or type(exc).__name__
    text = redact_sensitive_text(text)
    return _truncate_text(text, MAX_ERROR_MESSAGE_LENGTH)


async def _stream_chat_events(
    *,
    request: Request,
    graph: Any,
    question: str,
    thread_id: str,
    timeout_seconds: float,
    heartbeat_seconds: float,
    retry_policy: RetryPolicy | None = None,
    session_store: SessionStore | None = None,
    user_id: str | None = None,
    memory_store: Any | None = None,
    memory_command_reply: str = "",
) -> AsyncIterator[str]:
    """执行工作流并异步产出 SSE 文本块。

    参数
    ----
    request:
        FastAPI 请求对象，用于检测客户端断连（``request.is_disconnected()``）。
    graph:
        带 ``stream`` 与 ``get_state`` 方法的图对象；测试可注入假图。
    question:
        已校验的用户问题文本。
    thread_id:
        会话 ID；写入 LangGraph ``configurable.thread_id``。
    timeout_seconds:
        本次流式请求的最长持续时间（秒）。
    heartbeat_seconds:
        无事件时输出心跳注释的间隔（秒）。
    retry_policy:
        可选的流式失败重试策略；None 时默认不重试。只会在尚未输出任何
        ``progress`` 事件前按策略重试。
    session_store:
        可选的 SQLite 会话存储；传入时用于：

        - 续聊首轮若 checkpointer 无历史，从 ``state_json`` 恢复跨轮上下文
          （进程重启后仍可接着聊）；
        - 每轮结束/异常/停止时把最终状态快照写回 ``state_json``。
    user_id:
        当前登录用户 ID；用于按用户加载长期记忆上下文与保存分析摘要。
    memory_store:
        可选长期记忆存储；为 None 时不加载/不保存长期记忆。
    memory_command_reply:
        显式长期记忆指令的执行回复；非空时作为图输入
        ``memory_command_reply``，图会跳过 router 直接返回固定回复。

    生成
    ----
    str
        SSE 文本块：``start`` / ``progress`` / ``reset`` / ``delta`` /
        ``answer`` / ``done`` / ``error`` 事件或心跳注释行。

    说明
    ----
    - 后台 daemon 线程执行同步 ``graph.stream(..., stream_mode="updates")``，
      每个节点更新格式化为 ``progress`` 事件放入 asyncio 队列；
    - 后台线程通过答案流上下文捕获 compose 的正文增量：``reset`` 转为
      ``reset`` 事件（scope=answer），``delta`` 转为带递增 ``seq`` 的
      ``delta`` 事件；``stop_event`` 置位后不再入队；
    - 图正常结束后读取 ``graph.get_state(config)`` 的最终状态，发送一次
      ``answer`` 与 ``done``；
    - 图执行异常且尚未输出任何进度时，按 ``retry_policy`` 尝试重试；
      已有进度或重试耗尽后发送 ``error``（``code="stream_error"``）并结束；
    - 客户端断连或超过 ``timeout_seconds`` 时设置 ``stop_event`` 并结束生成器；
      超时会先发送 ``error``（``code="timeout"``）；
    - 后台线程无法被强制终止，超时/断连后它在当前节点结束后自行退出，
      期间不再向队列写入任何内容。
    """
    policy = retry_policy if retry_policy is not None else RetryPolicy()
    loop = asyncio.get_running_loop()
    queue: asyncio.Queue[str | None] = asyncio.Queue()
    stop_event = threading.Event()

    def enqueue(item: str | None) -> None:
        """线程安全地向队列放入 SSE 文本或结束哨兵。"""
        # 客户端断连/超时后停止入队；None 作为结束哨兵仍允许写入。
        if item is not None and stop_event.is_set():
            return
        try:
            loop.call_soon_threadsafe(queue.put_nowait, item)
        except RuntimeError:
            # 事件循环已关闭（例如客户端已断开）：忽略后台线程的迟到写入。
            return

    def close_iterator(iterator: Any) -> None:
        """尽力关闭 graph.stream 迭代器，避免资源泄漏。"""
        close = getattr(iterator, "close", None)
        if callable(close):
            try:
                close()
            except Exception:  # noqa: BLE001 - 关闭生成器失败不影响清理
                pass

    def worker() -> None:
        """后台线程入口：消费 graph.stream；首次进度前失败时按策略重试。"""
        try:
            enqueue(
                format_sse_event(
                    "start",
                    {"thread_id": thread_id},
                )
            )
            if stop_event.is_set():
                return

            config = {"configurable": {"thread_id": thread_id}}
            attempt = 1
            progress_emitted = False

            def snapshot_state() -> Mapping[str, Any] | None:
                """读取当前图状态快照；失败返回 None。"""
                try:
                    snapshot = graph.get_state(config)
                    values = getattr(snapshot, "values", snapshot)
                    return values if isinstance(values, Mapping) else None
                except Exception as exc:  # noqa: BLE001 - 状态读取失败不阻断
                    logger.warning(
                        "读取图状态失败（thread_id=%s）：%s: %s",
                        thread_id,
                        type(exc).__name__,
                        exc,
                    )
                    return None

            def persist_state(state: Mapping[str, Any] | None) -> None:
                """把图状态快照写入 SQLite 会话状态（失败只记 warning）。"""
                if session_store is None or not isinstance(state, Mapping):
                    return
                try:
                    session_store.save_state(thread_id, state)
                except Exception as exc:  # noqa: BLE001 - 保存失败不影响本轮回答
                    logger.warning(
                        "保存会话状态失败（thread_id=%s）：%s: %s",
                        thread_id,
                        type(exc).__name__,
                        exc,
                    )

            def build_stream_input() -> dict[str, Any]:
                """构造 graph.stream 输入：长期记忆上下文、指令回复与历史恢复。"""
                # 长期记忆上下文每轮重新读取（含本轮显式指令写入后的最新偏好）；
                # memory_store 为 None（未启用）时写入空字符串，避免同线程上一轮
                # 的长期记忆残留在状态中。
                payload: dict[str, Any] = {
                    "question": question,
                    "long_term_memory": load_long_term_memory_context(
                        memory_store,
                        user_id,
                    ),
                    "memory_command_reply": memory_command_reply or "",
                }
                if session_store is None:
                    return payload
                persisted = session_store.load_state(thread_id)
                if not isinstance(persisted, Mapping) or not persisted.get("messages"):
                    return payload
                existing = snapshot_state()
                existing_messages = (
                    existing.get("messages") if isinstance(existing, Mapping) else None
                )
                if isinstance(existing_messages, (list, tuple)) and existing_messages:
                    # 当前进程 checkpointer 已有状态，无需重复注入历史消息。
                    return payload
                # 进程重启后 checkpointer 为空：从 SQLite state_json 恢复历史消息与滚动摘要。
                restored = deserialize_graph_state(persisted)
                payload.update(restored)
                return payload

            # 本轮请求内的正文增量序号；每次收到 reset 重新从 1 开始。
            delta_seq = 0

            def forward_answer_event(event: AnswerStreamEvent) -> None:
                """把 compose 的答案流事件转换成 SSE reset / delta 文本入队。

                参数
                ----
                event:
                    ``app.agent.streaming.AnswerStream`` 分发的事件；
                    ``reset`` 重置序号并通知客户端清空草稿，``delta``
                    递增序号并转发正文增量。

                说明
                ----
                ``enqueue`` 内部已检查 ``stop_event``：客户端断连、超时或
                停止后不会再向队列写入，因此这里无需重复判断。
                """
                nonlocal delta_seq
                # 每次重新生成草稿（含 verify 重试）都重置序号，前端据此清空旧草稿。
                if event.kind == STREAM_EVENT_RESET:
                    delta_seq = 0
                    enqueue(
                        format_sse_event(
                            "reset",
                            {"scope": "answer"},
                        )
                    )
                    return
                if event.kind == STREAM_EVENT_DELTA:
                    delta_seq += 1
                    enqueue(
                        format_sse_event(
                            "delta",
                            {
                                "seq": delta_seq,
                                "text": event.text,
                            },
                        )
                    )

            while True:
                stream_iterator: Any = None
                try:
                    # 在后台线程内进入答案流上下文：compose 节点执行期间
                    # 产生的 reset / delta 会通过 forward_answer_event 进入
                    # SSE 队列；上下文覆盖整个 graph.stream 迭代。
                    with capture_answer_stream(forward_answer_event):
                        stream_iterator = graph.stream(
                            build_stream_input(),
                            config=config,
                            stream_mode="updates",
                        )
                        for chunk in stream_iterator:
                            if stop_event.is_set():
                                break
                            if not isinstance(chunk, Mapping):
                                continue
                            # 收到任意节点 chunk 后即视为已开始输出，后续失败不再重试。
                            progress_emitted = True
                            # 每个节点 update 转成 progress 事件；摘要隐藏内部大对象。
                            for node_name, update in chunk.items():
                                if stop_event.is_set():
                                    break
                                node = str(node_name)
                                enqueue(
                                    format_sse_event(
                                        "progress",
                                        {
                                            "node": node,
                                            "status": "ok",
                                            "summary": summarize_node_update(
                                                node,
                                                update,
                                            ),
                                        },
                                    )
                                )

                    if stop_event.is_set():
                        # 超时/断连时尽量保存已产生的状态（例如已写入的用户问题）。
                        persist_state(snapshot_state())
                        return

                    snapshot = graph.get_state(config)
                    state = getattr(snapshot, "values", snapshot)
                    if not isinstance(state, Mapping):
                        state = {}
                    # 先把最终状态落盘，再发送 answer/done，保证立即刷新或重启可见。
                    persist_state(state)
                    # 本轮成功且通过校验时保存分析摘要到长期记忆（旁路，失败不影响回答）。
                    save_analysis_memory_best_effort(
                        memory_store,
                        user_id,
                        thread_id,
                        state,
                    )
                    enqueue(
                        format_sse_event(
                            "answer",
                            build_answer_payload(state, thread_id=thread_id),
                        )
                    )
                    enqueue(
                        format_sse_event(
                            "done",
                            {"status": "ok", "thread_id": thread_id},
                        )
                    )
                    return
                except BaseException as exc:  # noqa: BLE001 - 后台线程异常需转成事件
                    if stop_event.is_set():
                        persist_state(snapshot_state())
                        return

                    # 只有尚未输出任何进度时才允许重试，避免重复展示已发出的事件。
                    if policy.should_retry(
                        failed_attempt=attempt,
                        emitted_output=progress_emitted,
                    ):
                        logger.warning(
                            "Chat 流式执行失败，准备重试"
                            "（thread_id=%s, attempt=%s/%s）：%s: %s",
                            thread_id,
                            attempt,
                            policy.max_retries,
                            type(exc).__name__,
                            _format_payload_exception(exc),
                        )
                        close_iterator(stream_iterator)
                        stream_iterator = None
                        if stop_event.wait(policy.delay_seconds):
                            return
                        attempt += 1
                        continue

                    logger.warning(
                        "Chat 流式执行失败（thread_id=%s）：%s: %s",
                        thread_id,
                        type(exc).__name__,
                        _format_payload_exception(exc),
                    )
                    # 异常时也尽量保存已产生的状态（例如 prepare_turn 写入的用户消息）。
                    persist_state(snapshot_state())
                    enqueue(
                        format_sse_event(
                            "error",
                            build_error_payload(
                                "stream_error",
                                error=exc,
                            ),
                        )
                    )
                    return
                finally:
                    close_iterator(stream_iterator)
        finally:
            enqueue(None)

    worker_thread = threading.Thread(
        target=worker,
        name=f"chat-stream-{thread_id}",
        daemon=True,
    )
    worker_thread.start()

    deadline = Deadline(timeout_seconds)
    try:
        while True:
            if await request.is_disconnected():
                stop_event.set()
                break

            remaining = deadline.remaining()
            if deadline.expired() or remaining <= 0:
                stop_event.set()
                yield format_sse_event(
                    "error",
                    build_error_payload(
                        "timeout",
                        message=(
                            f"请求处理超时（timeout={timeout_seconds:g}s）"
                        ),
                    ),
                )
                break

            wait_timeout = min(heartbeat_seconds, remaining)
            try:
                item = await asyncio.wait_for(
                    queue.get(),
                    timeout=wait_timeout,
                )
            except asyncio.TimeoutError:
                if await request.is_disconnected():
                    stop_event.set()
                    break
                if deadline.expired() or deadline.remaining() <= 0:
                    stop_event.set()
                    yield format_sse_event(
                        "error",
                        build_error_payload(
                            "timeout",
                            message=(
                                f"请求处理超时（timeout={timeout_seconds:g}s）"
                            ),
                        ),
                    )
                    break
                yield HEARTBEAT_COMMENT
                continue

            if item is None:
                break
            yield item
    except asyncio.CancelledError:
        # 客户端主动断开时 Starlette 可能取消生成器，确保通知后台线程停止。
        stop_event.set()
        raise
    finally:
        stop_event.set()


# ---------------------------------------------------------------------------
# 路由
# ---------------------------------------------------------------------------


router = APIRouter(tags=["chat"])


@router.post("/chat")
async def chat_stream(
    request: Request,
    payload: ChatRequest,
    user: UserResponse = Depends(get_current_user),
) -> StreamingResponse:
    """接收问题并以 SSE 流式返回处理进度与最终答案。

    参数
    ----
    request:
        FastAPI 请求对象，用于读取应用配置 / 图实例与检测客户端断连。
    payload:
        已校验的请求体（``question`` 必填，``thread_id`` 可选）。
    user:
        当前登录用户（Cookie 鉴权注入）；会话归属与隔离按 user_id 判断。

    返回
    ----
    StreamingResponse
        ``text/event-stream`` 流式响应；事件格式见模块顶部说明。

    说明
    ----
    - 在返回流式响应前调用 SQLite 会话存储 ``ensure``：新 ``thread_id`` 归属
      当前用户并自动注册，已有自己的 ``thread_id`` 刷新活跃时间、递增轮次并
      更新最近问题；若 ``thread_id`` 属于其他用户则返回 404；
    - 流式 worker 在续聊首轮自动从 SQLite 快照恢复跨轮上下文，并在每轮
      结束/异常/停止时保存最新状态，重启后历史仍然保留；
    - 会话存储未安装（独立使用路由的测试场景）时跳过会话记录与持久化，
      其余流程保持不变；
    - 启用长期记忆时，在进入流式响应对显式“记住/忘记/清空记忆”指令执行
      记忆操作：指令结果文案作为 ``memory_command_reply`` 传入图输入，由
      ``route_after_prepare_turn`` 直接送到 ``direct_reply`` 返回并记入会话；
      记忆操作异常只记录 warning 并返回失败提示，不影响其他请求流程。
    """
    chat_settings = _get_chat_settings(request)
    graph = get_graph(request)
    thread_id = payload.thread_id or generate_thread_id()
    session_store = get_session_store(request)
    if session_store is not None:
        try:
            session_store.ensure(
                user.user_id,
                thread_id,
                question=payload.question,
            )
        except SessionOwnershipError as exc:
            raise GuardError(
                404,
                "session_not_found",
                "会话不存在或已过期",
            ) from exc

    # 长期记忆显式指令：命中时执行存储操作并把固定回复送入图，图内直接
    # 返回 direct_reply 并写入会话历史/checkpointer；非指令问题返回 None。
    memory_store: Any | None = None
    memory_command_reply = ""
    if getattr(chat_settings, "memory_enabled", True):
        candidate_store = getattr(request.app.state, "memory_store", None)
        if candidate_store is not None:
            memory_store = candidate_store
            try:
                command_result = execute_memory_command(
                    memory_store,
                    user.user_id,
                    payload.question,
                )
            except Exception as exc:  # noqa: BLE001 - 记忆失败不阻断接口
                logger.warning(
                    "执行长期记忆指令失败（user_id=%s）：%s: %s",
                    user.user_id,
                    type(exc).__name__,
                    exc,
                )
                memory_command_reply = "长期记忆操作失败，请稍后重试。"
            else:
                if command_result is not None and command_result.handled:
                    memory_command_reply = command_result.reply

    retry_policy = RetryPolicy(
        max_retries=getattr(chat_settings, "api_max_retries", 0),
        backoff_seconds=getattr(
            chat_settings,
            "api_retry_backoff_seconds",
            0.0,
        ),
    )

    return StreamingResponse(
        _stream_chat_events(
            request=request,
            graph=graph,
            question=payload.question,
            thread_id=thread_id,
            timeout_seconds=chat_settings.chat_timeout_seconds,
            heartbeat_seconds=chat_settings.chat_heartbeat_seconds,
            retry_policy=retry_policy,
            session_store=session_store,
            user_id=user.user_id,
            memory_store=memory_store,
            memory_command_reply=memory_command_reply,
        ),
        media_type=SSE_MEDIA_TYPE,
        headers=dict(SSE_HEADERS),
    )
