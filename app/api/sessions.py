"""会话 / thread 管理：SQLite 会话注册表、用户隔离与 REST 接口。

本模块把 ``/chat`` 使用的 LangGraph ``thread_id`` 升级为可管理的“会话”：

1. **一会话一线程**：``session_id`` 与 ``thread_id`` 取同一个值，一个会话
   对应 checkpointer 中的一个 thread；同一会话多轮请求复用消息历史与滚动
   摘要，不同会话互相隔离；
2. **用户归属**：每个会话归属一个注册用户；会话列表、详情、删除都按
   ``get_current_user`` 注入的当前用户过滤，别人的会话统一视为不存在（404）；
3. **两种创建方式**：
   - 显式：``POST /sessions`` 生成 ``chat-<12位十六进制>`` 会话 ID；
   - 隐式：``POST /chat`` 首次使用某个 ``thread_id`` 时由服务端自动注册；
4. **生命周期**：创建 → 每次 ``/chat`` 刷新活跃时间并递增轮次 → 过期
   （默认空闲 30 天）、容量淘汰（每用户最多 1000 个，超限淘汰最久未活跃）
   或显式 ``DELETE`` 时移除；移除时同步清理 checkpointer 中对应 thread 的
   状态，删除后同一 ID 再次使用会得到全新会话；
5. **持久化**：会话元数据与多轮上下文快照保存在应用状态 SQLite 数据库
   （``app/storage/app_db.py``，默认 ``data/app_state.db``），进程重启后
   会话列表与聊天记录仍在；多轮上下文恢复由 ``/chat`` 在首轮续聊时完成；
6. **接口**：
   - ``POST /sessions``：创建会话（可选标题）；
   - ``GET /sessions``：分页列出当前用户的会话，按最近活跃时间倒序；
   - ``GET /sessions/{session_id}``：查看会话详情与消息历史（持久化快照）；
   - ``DELETE /sessions/{session_id}``：删除会话并清理 checkpointer。
"""

from __future__ import annotations

import logging
from collections.abc import Mapping
from typing import Any

from fastapi import APIRouter, Depends, Path, Query, Request
from langchain_core.messages import (
    AIMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)
from pydantic import BaseModel, ConfigDict, Field, field_validator

from app.api.auth import UserResponse, get_current_user
from app.api.guard import (
    GuardError,
    MAX_THREAD_ID_LENGTH,
    THREAD_ID_PATTERN,
)
from app.config import Settings
from app.storage.app_db import (
    AUTO_TITLE_LENGTH,
    DEFAULT_MAX_SESSIONS,
    DEFAULT_SESSION_LIST_LIMIT,
    DEFAULT_SESSION_TTL_SECONDS,
    MAX_LAST_QUESTION_LENGTH,
    MAX_SESSION_LIST_LIMIT,
    MAX_SESSION_TITLE_LENGTH,
    SessionRecord,
    SessionStore,
    derive_session_title,
    extract_messages_from_saved_state,
    generate_thread_id,
    init_app_schema,
    normalize_question_preview,
    resolve_app_db_path,
    validate_session_title,
)

logger = logging.getLogger(__name__)

__all__ = [
    "AUTO_TITLE_LENGTH",
    "DEFAULT_MAX_SESSIONS",
    "DEFAULT_SESSION_LIST_LIMIT",
    "DEFAULT_SESSION_TTL_SECONDS",
    "MAX_LAST_QUESTION_LENGTH",
    "MAX_SESSION_LIST_LIMIT",
    "MAX_SESSION_TITLE_LENGTH",
    "SessionCreateRequest",
    "SessionDeleteResponse",
    "SessionDetailResponse",
    "SessionListResponse",
    "SessionMessage",
    "SessionRecord",
    "SessionResponse",
    "SessionStore",
    "delete_thread_state",
    "derive_session_title",
    "extract_session_messages",
    "generate_thread_id",
    "get_session_store",
    "install_sessions",
    "normalize_question_preview",
    "router",
    "validate_session_title",
]


# ---------------------------------------------------------------------------
# checkpointer 清理与消息历史读取
# ---------------------------------------------------------------------------


def delete_thread_state(graph: Any, thread_id: str) -> bool:
    """删除 LangGraph checkpointer 中某个 thread 的全部状态。

    参数
    ----
    graph:
        已编译的图实例（``CompiledStateGraph`` 或 ``TracedGraph`` 代理），
        通过 ``graph.checkpointer`` 访问底层 checkpointer。
    thread_id:
        要清理的 thread ID（即会话 ID）。

    返回
    ----
    bool
        成功调用 ``delete_thread`` 返回 True；图没有 checkpointer 或
        清理失败返回 False。

    说明
    ----
    假图或未配置 checkpointer 的对象没有 ``delete_thread``，视为无需清理；
    真实 checkpointer 清理失败只记 warning，不向上抛出，避免会话删除接口
    因底层存储异常失败。
    """
    checkpointer = getattr(graph, "checkpointer", None)
    delete_thread = getattr(checkpointer, "delete_thread", None)
    if not callable(delete_thread):
        return False
    try:
        delete_thread(thread_id)
    except Exception as exc:  # noqa: BLE001 - 清理失败不阻断会话操作
        logger.warning(
            "清理 checkpointer 会话状态失败（thread_id=%s）：%s: %s",
            thread_id,
            type(exc).__name__,
            exc,
        )
        return False
    return True


def _message_kind(message: Any) -> str:
    """提取消息类型标识（兼容 LangChain 消息对象与字典形式）。"""
    if isinstance(message, Mapping):
        raw = message.get("role", message.get("type"))
    else:
        raw = getattr(message, "type", None)
    return raw if isinstance(raw, str) else ""


def _normalize_content(value: Any) -> str:
    """把消息内容规范化为纯文本字符串。"""
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    if isinstance(value, (list, tuple)):
        parts: list[str] = []
        for block in value:
            if isinstance(block, str):
                if block:
                    parts.append(block)
                continue
            if isinstance(block, Mapping):
                text = block.get("text")
                if isinstance(text, str) and text:
                    parts.append(text)
                    continue
                content = block.get("content")
                if isinstance(content, str) and content:
                    parts.append(content)
        if parts:
            return "\n".join(parts)
        return str(value)
    if isinstance(value, Mapping):
        text = value.get("text")
        if isinstance(text, str):
            return text
    return str(value)


def _message_role(message: Any) -> str:
    """把消息对象映射为对外角色名（user / assistant / system / tool / other）。"""
    if isinstance(message, HumanMessage):
        return "user"
    if isinstance(message, AIMessage):
        return "assistant"
    if isinstance(message, SystemMessage):
        return "system"
    if isinstance(message, ToolMessage):
        return "tool"
    kind = _message_kind(message)
    if kind in ("human", "user"):
        return "user"
    if kind in ("ai", "assistant"):
        return "assistant"
    if kind == "system":
        return "system"
    if kind == "tool":
        return "tool"
    return "other"


def _message_content(message: Any) -> str:
    """提取消息内容并规范化为纯文本字符串。"""
    if isinstance(message, Mapping):
        raw = message.get("content", message.get("text", ""))
    else:
        raw = getattr(message, "content", "")
    return _normalize_content(raw)


def extract_session_messages(
    graph: Any,
    thread_id: str,
) -> list[dict[str, str]]:
    """从 checkpointer 读取指定会话的消息历史并转换为对外结构。

    参数
    ----
    graph:
        带 ``get_state`` 的图对象；测试可注入假图。
    thread_id:
        会话 ID（即 LangGraph ``thread_id``）。

    返回
    ----
    list[dict[str, str]]
        按时间顺序的消息列表，每项为 ``{"role": ..., "content": ...}``。
        缺少 get_state、读取异常或没有消息时返回空列表（异常记 warning）。
    """
    get_state = getattr(graph, "get_state", None)
    if not callable(get_state):
        return []
    try:
        snapshot = get_state({"configurable": {"thread_id": thread_id}})
    except Exception as exc:  # noqa: BLE001 - 读取历史失败时降级为空列表
        logger.warning(
            "读取会话消息历史失败（thread_id=%s）：%s: %s",
            thread_id,
            type(exc).__name__,
            exc,
        )
        return []
    if isinstance(snapshot, Mapping):
        state = snapshot
    else:
        state = getattr(snapshot, "values", snapshot)
    if not isinstance(state, Mapping):
        return []
    raw_messages = state.get("messages")
    if not isinstance(raw_messages, (list, tuple)):
        return []
    return [
        {
            "role": _message_role(message),
            "content": _message_content(message),
        }
        for message in raw_messages
    ]


# ---------------------------------------------------------------------------
# 请求 / 响应模型
# ---------------------------------------------------------------------------


class SessionCreateRequest(BaseModel):
    """``POST /sessions`` 的可选请求体。

    属性
    ----
    title:
        可选会话标题；None 或空白表示无标题，后续首次 ``/chat`` 自动生成；
        去空白后最长 100 字符，不允许 NUL 等非法控制字符。
    """

    title: str | None = None
    model_config = ConfigDict(extra="forbid")

    @field_validator("title")
    @classmethod
    def _validate_title(cls, value: str | None) -> str:
        """复用会话标题校验规则（去空白、长度、控制字符）。"""
        return validate_session_title(value)


class SessionMessage(BaseModel):
    """会话消息历史中的单条消息。

    ``citations / intent / direct_reply / verify_passed / retry_count``
    为助手消息的可选元信息（历史元数据或从旧版答案文本恢复的引用），
    没有时响应中不输出这些字段。
    """

    role: str
    content: str
    citations: list[dict[str, Any]] = Field(default_factory=list)
    intent: str = ""
    direct_reply: bool = False
    verify_passed: bool | None = None
    retry_count: int = 0


class SessionResponse(BaseModel):
    """会话元数据响应。"""

    session_id: str
    thread_id: str
    title: str
    created_at: str
    updated_at: str
    last_question: str
    turn_count: int


class SessionDetailResponse(SessionResponse):
    """会话详情响应：元数据 + 消息历史（来自 SQLite 状态快照）。"""

    messages: list[SessionMessage] = Field(default_factory=list)


class SessionListResponse(BaseModel):
    """``GET /sessions`` 分页响应。"""

    sessions: list[SessionResponse]
    total: int


class SessionDeleteResponse(BaseModel):
    """``DELETE /sessions/{session_id}`` 成功响应。"""

    status: str = "deleted"
    session_id: str


# ---------------------------------------------------------------------------
# 路由
# ---------------------------------------------------------------------------


router = APIRouter(tags=["sessions"])


def get_session_store(request: Request) -> SessionStore | None:
    """从 FastAPI 应用状态读取会话存储实例；未安装时返回 None。"""
    return getattr(request.app.state, "session_store", None)


def _require_session_store(request: Request) -> SessionStore:
    """获取会话存储；未安装时抛出 503 统一守卫错误。"""
    store = get_session_store(request)
    if store is None:
        raise GuardError(
            503,
            "session_store_unavailable",
            "会话存储未初始化",
        )
    return store


@router.post(
    "/sessions",
    status_code=201,
    response_model=SessionResponse,
)
def create_session(
    request: Request,
    payload: SessionCreateRequest | None = None,
    user: UserResponse = Depends(get_current_user),
) -> SessionResponse:
    """为当前用户创建一个空会话并返回会话信息。"""
    store = _require_session_store(request)
    title = payload.title if payload is not None else ""
    record = store.create(user.user_id, title=title or "")
    return SessionResponse(**record.to_dict())


@router.get("/sessions", response_model=SessionListResponse)
def list_sessions(
    request: Request,
    limit: int = Query(
        default=DEFAULT_SESSION_LIST_LIMIT,
        ge=1,
        le=MAX_SESSION_LIST_LIMIT,
    ),
    offset: int = Query(default=0, ge=0),
    user: UserResponse = Depends(get_current_user),
) -> SessionListResponse:
    """分页列出当前用户的会话，按最近活跃时间倒序。"""
    store = _require_session_store(request)
    records, total = store.list(user.user_id, limit=limit, offset=offset)
    return SessionListResponse(
        sessions=[
            SessionResponse(**record.to_dict()) for record in records
        ],
        total=total,
    )


@router.get(
    "/sessions/{session_id}",
    response_model=SessionDetailResponse,
    response_model_exclude_unset=True,
)
def get_session(
    request: Request,
    session_id: str = Path(
        ...,
        min_length=1,
        max_length=MAX_THREAD_ID_LENGTH,
        pattern=THREAD_ID_PATTERN.pattern,
    ),
    user: UserResponse = Depends(get_current_user),
) -> SessionDetailResponse:
    """查询当前用户的单个会话元数据与消息历史。

    消息历史优先读取 SQLite 中保存的状态快照（重启后仍可用）；若快照为空
    且进程内 checkpointer 有历史（例如旧测试或保存前的状态），则降级读取
    checkpointer 消息。非本人或不存在统一返回 404。
    """
    store = _require_session_store(request)
    record = store.get(user.user_id, session_id)
    if record is None:
        raise GuardError(404, "session_not_found", "会话不存在或已过期")

    # 优先从 SQLite 持久化状态还原历史；空快照时回退读取进程内 checkpointer。
    saved_state = store.load_state(session_id)
    messages = extract_messages_from_saved_state(saved_state)
    if not messages:
        graph = getattr(request.app.state, "graph", None)
        if graph is not None:
            messages = extract_session_messages(graph, session_id)

    return SessionDetailResponse(
        **record.to_dict(),
        messages=[SessionMessage(**item) for item in messages],
    )


@router.delete(
    "/sessions/{session_id}",
    response_model=SessionDeleteResponse,
)
def delete_session(
    request: Request,
    session_id: str = Path(
        ...,
        min_length=1,
        max_length=MAX_THREAD_ID_LENGTH,
        pattern=THREAD_ID_PATTERN.pattern,
    ),
    user: UserResponse = Depends(get_current_user),
) -> SessionDeleteResponse:
    """删除当前用户的会话并清理对应 checkpointer 状态。"""
    store = _require_session_store(request)
    if not store.delete(user.user_id, session_id):
        raise GuardError(404, "session_not_found", "会话不存在或已过期")
    return SessionDeleteResponse(status="deleted", session_id=session_id)


# ---------------------------------------------------------------------------
# 应用装配
# ---------------------------------------------------------------------------


def install_sessions(application: Any, config: Settings) -> SessionStore:
    """为 FastAPI 应用安装 SQLite 会话存储与 checkpointer 清理回调。

    参数
    ----
    application:
        FastAPI 应用实例；要求 ``application.state.graph`` 已设置。
    config:
        当前生效配置；读取 ``session_ttl_seconds`` / ``session_max_sessions``
        与 ``app_db_path``。

    返回
    ----
    SessionStore
        已挂到 ``application.state.session_store`` 的 SQLite 会话存储实例。
    """
    graph = getattr(application.state, "graph", None)
    configured_path = getattr(application.state, "app_db_path", None)
    db_path = resolve_app_db_path(
        configured_path if configured_path else config.app_db_path
    )
    init_app_schema(db_path)

    def remove_thread_state(session_id: str) -> None:
        """会话被移除时清理对应 checkpointer thread 状态。"""
        # 删除/过期/LRU 淘汰都会回调这里，保证 SQLite 与 checkpointer 生命周期一致。
        if graph is not None:
            delete_thread_state(graph, session_id)

    store = SessionStore(
        db_path,
        ttl_seconds=getattr(
            config,
            "session_ttl_seconds",
            DEFAULT_SESSION_TTL_SECONDS,
        ),
        max_sessions=getattr(
            config,
            "session_max_sessions",
            DEFAULT_MAX_SESSIONS,
        ),
        on_remove=remove_thread_state,
    )
    application.state.session_store = store
    return store
