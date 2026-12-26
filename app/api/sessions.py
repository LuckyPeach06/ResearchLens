"""会话 / thread 管理：会话注册表、生命周期与 REST 接口。

本模块把 ``/chat`` 使用的 LangGraph ``thread_id`` 升级为可管理的“会话”：

1. **一会话一线程**：``session_id`` 与 ``thread_id`` 取同一个值，一个会话
   对应 checkpointer 中的一个 thread；同一会话的多轮请求复用同一 thread
   的消息历史与滚动摘要，不同会话互相隔离；
2. **两种创建方式**：
   - 显式：``POST /sessions`` 生成 ``chat-<12位十六进制>`` 会话 ID；
   - 隐式：``POST /chat`` 首次使用某个 ``thread_id`` 时由服务端自动注册；
3. **生命周期**：创建 → 每次 ``/chat`` 刷新活跃时间并递增轮次 → 过期
   （默认 24 小时未被使用）、容量淘汰（默认最多 1000 个会话，超限淘汰
   最久未使用）或显式 ``DELETE`` 时移除；移除时同步清理 checkpointer 中
   对应 thread 的状态，删除后同一 ID 再次使用会得到全新会话；
4. **接口**：
   - ``POST /sessions``：创建会话（可选标题）；
   - ``GET /sessions``：分页列出会话，按最近活跃时间倒序；
   - ``GET /sessions/{session_id}``：查看会话详情与消息历史；
   - ``DELETE /sessions/{session_id}``：删除会话并清理 checkpointer。

存储边界
--------
会话元数据保存在进程内存的 ``SessionStore`` 中（``threading.Lock`` 保护），
与默认的 ``InMemorySaver`` checkpointer 一致：进程重启即清空、多 worker
不共享。会话元数据持久化、多用户隔离与分布式共享会话留待后续扩展。
"""

from __future__ import annotations

import logging
import math
import threading
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from typing import Any
from uuid import uuid4

from fastapi import APIRouter, Path, Query, Request
from langchain_core.messages import (
    AIMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)
from pydantic import BaseModel, Field, field_validator

from app.api.guard import (
    GuardError,
    MAX_THREAD_ID_LENGTH,
    THREAD_ID_PATTERN,
    validate_thread_id_text,
)
from app.config import Settings

logger = logging.getLogger(__name__)

# 会话标题长度限制：显式传入标题最长 100 字符；自动标题取问题前 50 字符。
MAX_SESSION_TITLE_LENGTH = 100
AUTO_TITLE_LENGTH = 50

# 最近问题预览长度：写入会话元数据 last_question 的最大字符数。
MAX_LAST_QUESTION_LENGTH = 200

# 会话生命周期默认值：空闲 24 小时过期，最多保留 1000 个会话。
DEFAULT_SESSION_TTL_SECONDS = 86400.0
DEFAULT_MAX_SESSIONS = 1000

# 会话列表分页默认与上限：与路由层 Query 校验保持一致。
DEFAULT_SESSION_LIST_LIMIT = 20
MAX_SESSION_LIST_LIMIT = 100

# 标题允许的空白控制字符；NUL 与其他 C0 控制字符会被拒绝。
_ALLOWED_CONTROL_CHARS = frozenset({"\t", "\n", "\r"})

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
# 会话 ID 与文本工具
# ---------------------------------------------------------------------------


def generate_thread_id() -> str:
    """生成新的会话 / 线程 ID（``chat-`` + 12 位随机十六进制）。

    返回
    ----
    str
        形如 ``chat-3f9a1c2b4d5e`` 的字符串；符合 thread_id 白名单
        ``[A-Za-z0-9_-]`` 且长度远小于上限，可直接写入
        ``configurable.thread_id`` 与会话注册表。
    """
    return f"chat-{uuid4().hex[:12]}"


def validate_session_title(value: object) -> str:
    """校验并规范化可选的会话标题。

    参数
    ----
    value:
        请求中的 title 字段；允许 None、字符串。

    返回
    ----
    str
        None 转为空字符串；字符串返回去除首尾空白后的值（可为空字符串，
        表示无标题，后续由首次问题自动生成）。

    异常
    ----
    ValueError
        不是字符串 / None、去空白后超过 ``MAX_SESSION_TITLE_LENGTH`` 字符，
        或包含 NUL / 非法控制字符（允许 ``\\t``、``\\n``、``\\r``）时抛出。
    """
    if value is None:
        return ""
    if not isinstance(value, str):
        raise ValueError("title 必须是字符串或 null")
    stripped = value.strip()
    if len(stripped) > MAX_SESSION_TITLE_LENGTH:
        raise ValueError(
            f"title 长度不能超过 {MAX_SESSION_TITLE_LENGTH} 字符"
        )
    for char in stripped:
        code = ord(char)
        if (
            code == 0
            or code == 127
            or (code < 32 and char not in _ALLOWED_CONTROL_CHARS)
        ):
            raise ValueError("title 包含非法控制字符")
    return stripped


def _truncate_single_line(text: str, limit: int) -> str:
    """把文本折叠为单行并按字符数截断（截断时末尾保留 ``"..."``）。

    参数
    ----
    text:
        原始文本；连续空白（含换行、制表符）会被折叠为单个空格。
    limit:
        最大字符数；小于等于 0 时返回空字符串。

    返回
    ----
    str
        单行化并截断后的文本；空文本返回空字符串。
    """
    collapsed = " ".join(text.split())
    if not collapsed or limit <= 0:
        return ""
    if len(collapsed) <= limit:
        return collapsed
    if limit <= 3:
        return collapsed[:limit]
    return collapsed[: limit - 3] + "..."


def derive_session_title(
    question: str,
    limit: int = AUTO_TITLE_LENGTH,
) -> str:
    """根据首个用户问题生成会话标题。

    参数
    ----
    question:
        用户问题文本；非字符串或空白内容返回空字符串。
    limit:
        标题最大字符数，默认 ``AUTO_TITLE_LENGTH``（50）。

    返回
    ----
    str
        折叠连续空白并截断后的单行标题；超长部分以 ``"..."`` 结尾。
    """
    if not isinstance(question, str):
        return ""
    return _truncate_single_line(question, limit)


def normalize_question_preview(
    question: str,
    limit: int = MAX_LAST_QUESTION_LENGTH,
) -> str:
    """把用户问题规范化为写入 ``last_question`` 的单行预览。

    参数
    ----
    question:
        用户问题文本；非字符串或空白内容返回空字符串。
    limit:
        预览最大字符数，默认 ``MAX_LAST_QUESTION_LENGTH``（200）。

    返回
    ----
    str
        折叠连续空白并截断后的单行文本。
    """
    if not isinstance(question, str):
        return ""
    return _truncate_single_line(question, limit)


def _format_timestamp(value: float) -> str:
    """把 epoch 秒格式化为 ISO-8601 UTC 字符串（秒级精度）。

    参数
    ----
    value:
        Unix 时间戳（epoch 秒）。

    返回
    ----
    str
        形如 ``2026-12-26T08:00:00+00:00`` 的 UTC 时间字符串。
    """
    return datetime.fromtimestamp(value, tz=timezone.utc).isoformat(
        timespec="seconds"
    )


# ---------------------------------------------------------------------------
# 会话记录与内存存储
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SessionRecord:
    """会话元数据快照（不可变对象）。

    属性
    ----
    session_id:
        会话 ID，同时作为 LangGraph 的 ``thread_id``。
    title:
        会话标题；显式创建时可指定，否则首次 ``/chat`` 用问题前 50 字生成。
    last_question:
        最近一次请求的问题单行预览（最多 200 字符）。
    turn_count:
        该会话已接受的 ``/chat`` 请求次数。
    created_ts:
        创建时间（epoch 秒）。
    updated_ts:
        最近活跃时间（epoch 秒）；用于过期判断、列表排序与容量淘汰。

    说明
    ----
    记录设计为不可变对象，存储更新时通过 ``dataclasses.replace`` 生成新
    快照并替换字典中的引用，避免调用方通过返回值篡改内部状态。
    """

    session_id: str
    title: str
    last_question: str
    turn_count: int
    created_ts: float
    updated_ts: float

    def to_dict(self) -> dict[str, Any]:
        """转换为对外 JSON 字段（时间为 ISO-8601 UTC，thread_id 同 session_id）。"""
        return {
            "session_id": self.session_id,
            "thread_id": self.session_id,
            "title": self.title,
            "created_at": _format_timestamp(self.created_ts),
            "updated_at": _format_timestamp(self.updated_ts),
            "last_question": self.last_question,
            "turn_count": self.turn_count,
        }


class SessionStore:
    """进程内存中的会话注册表，支持 TTL 过期、容量淘汰与移除回调。

    参数
    ----
    ttl_seconds:
        会话空闲过期时间（秒），必须大于 0；超过该时长未被 ``/chat``
        刷新的会话会在后续访问时被惰性清理。
    max_sessions:
        最多保留的会话数量，必须是正整数；新建会话导致超限时按最久未
        活跃（``updated_ts`` 最小）淘汰。
    clock:
        返回当前 epoch 秒的时钟函数，默认 ``time.time``；测试可注入假时钟
        精确控制过期、排序与淘汰。
    on_remove:
        可选的移除回调，参数为被移除的会话 ID；显式删除、过期清理和
        容量淘汰都会触发。回调在释放内部锁后调用，异常只记 warning，
        不影响会话操作结果。

    说明
    ----
    - 所有公开方法线程安全（内部用 ``threading.RLock`` 保护字典读写）；
    - 过期判断采用 ``now - updated_ts >= ttl_seconds``（到达 TTL 边界即过期）；
    - ``on_remove`` 由应用层接成 ``delete_thread_state``，用于同步清理
      LangGraph checkpointer 中对应 thread 的状态，避免已删除会话的历史
      被同一 ID 复用；
    - 回调可能在一次操作中收到多个 ID（过期清理 + 容量淘汰），调用方需
      保证回调对重复或未知 ID 幂等。
    """

    def __init__(
        self,
        *,
        ttl_seconds: float = DEFAULT_SESSION_TTL_SECONDS,
        max_sessions: int = DEFAULT_MAX_SESSIONS,
        clock: Callable[[], float] = time.time,
        on_remove: Callable[[str], None] | None = None,
    ) -> None:
        if (
            isinstance(ttl_seconds, bool)
            or not isinstance(ttl_seconds, (int, float))
            or not math.isfinite(float(ttl_seconds))
            or ttl_seconds <= 0
        ):
            raise ValueError("ttl_seconds 必须是大于 0 的有限数")
        if (
            isinstance(max_sessions, bool)
            or not isinstance(max_sessions, int)
            or max_sessions <= 0
        ):
            raise ValueError("max_sessions 必须是正整数")
        self._ttl_seconds = float(ttl_seconds)
        self._max_sessions = max_sessions
        self._clock = clock
        self._on_remove = on_remove
        self._records: dict[str, SessionRecord] = {}
        self._lock = threading.RLock()

    # ------------------------------------------------------------------
    # 内部工具：调用方必须已持有 self._lock
    # ------------------------------------------------------------------

    def _now(self) -> float:
        """读取当前时间戳（epoch 秒），统一转换为 float。"""
        return float(self._clock())

    def _is_expired(self, record: SessionRecord, now: float) -> bool:
        """判断会话在 ``now`` 时刻是否已达到或超过空闲 TTL。"""
        return now - record.updated_ts >= self._ttl_seconds

    def _purge_expired_locked(self, now: float) -> list[str]:
        """移除所有已过期会话，返回被移除的会话 ID 列表（按插入顺序）。"""
        expired = [
            session_id
            for session_id, record in self._records.items()
            if self._is_expired(record, now)
        ]
        for session_id in expired:
            self._records.pop(session_id, None)
        return expired

    def _generate_unique_id_locked(self) -> str:
        """生成一个当前注册表中不存在的会话 ID（撞号时重试）。"""
        for _ in range(100):
            candidate = generate_thread_id()
            if candidate not in self._records:
                return candidate
        raise RuntimeError("无法生成唯一的会话 ID")

    def _make_room_locked(self) -> list[str]:
        """在写入新会话前腾出容量：淘汰最久未活跃的会话。

        返回
        ----
        list[str]
            被淘汰的会话 ID 列表；数量等于需要腾出的槽位数。
        """
        evicted: list[str] = []
        while len(self._records) >= self._max_sessions:
            oldest_id = min(
                self._records,
                key=lambda session_id: (
                    self._records[session_id].updated_ts,
                    self._records[session_id].created_ts,
                    session_id,
                ),
            )
            self._records.pop(oldest_id)
            evicted.append(oldest_id)
        return evicted

    def _notify_removed(self, session_ids: list[str]) -> None:
        """在锁外依次调用移除回调；重复 ID 去重，回调异常只记 warning。"""
        if self._on_remove is None or not session_ids:
            return
        for session_id in dict.fromkeys(session_ids):
            try:
                self._on_remove(session_id)
            except Exception as exc:  # noqa: BLE001 - 回调失败不影响会话管理
                logger.warning(
                    "会话移除回调执行失败（session_id=%s）：%s: %s",
                    session_id,
                    type(exc).__name__,
                    exc,
                )

    # ------------------------------------------------------------------
    # 公开接口
    # ------------------------------------------------------------------

    def create(
        self,
        *,
        title: str = "",
        session_id: str | None = None,
    ) -> SessionRecord:
        """显式创建一个空会话。

        参数
        ----
        title:
            可选标题；经过 ``validate_session_title`` 规范化与校验，空字符串
            表示无标题，后续首次 ``/chat`` 自动生成。
        session_id:
            可选指定会话 ID（测试或内部场景）；传 None 时生成新的
            ``chat-<12位十六进制>`` 并保证不撞号。

        返回
        ----
        SessionRecord
            新建的会话快照，``turn_count`` 为 0，创建与活跃时间相同。

        异常
        ----
        ValueError
            标题非法、指定 ``session_id`` 格式非法，或指定 ID 已存在且
            尚未过期。

        说明
        ----
        - 创建前先清理过期会话；容量已满时淘汰最久未活跃的会话；
        - 指定 ``session_id`` 恰好已过期时，先过期清理（触发回调清空旧
          checkpointer 状态）再以同一 ID 创建新会话；
        - 所有被清理 / 淘汰的会话都会在释放锁后触发 ``on_remove``。
        """
        normalized_title = validate_session_title(title)
        target_id: str | None = None
        if session_id is not None:
            validated = validate_thread_id_text(session_id)
            if validated is None:
                raise ValueError("session_id 不能为空")
            target_id = validated

        with self._lock:
            now = self._now()
            if target_id is not None:
                existing = self._records.get(target_id)
                if existing is not None and not self._is_expired(existing, now):
                    raise ValueError(f"会话已存在: {target_id}")
            removed = self._purge_expired_locked(now)
            if target_id is None:
                target_id = self._generate_unique_id_locked()
            removed.extend(self._make_room_locked())
            record = SessionRecord(
                session_id=target_id,
                title=normalized_title,
                last_question="",
                turn_count=0,
                created_ts=now,
                updated_ts=now,
            )
            self._records[target_id] = record

        self._notify_removed(removed)
        return record

    def ensure(
        self,
        session_id: str,
        *,
        question: str | None = None,
    ) -> tuple[SessionRecord, bool]:
        """确保会话存在并记录一次新的聊天请求（``/chat`` 入口使用）。

        参数
        ----
        session_id:
            会话 ID（即 ``thread_id``），必须符合 ``[A-Za-z0-9_-]{1,128}``。
        question:
            本次请求的用户问题；用于首次生成标题（前 50 字）与更新
            ``last_question`` 预览（前 200 字）。

        返回
        ----
        tuple[SessionRecord, bool]
            ``(会话快照, 是否本次新建)``：会话不存在或已过期时新建并返回
            ``True``；已存在时刷新活跃时间、轮次加一并返回 ``False``。

        异常
        ----
        ValueError
            ``session_id`` 为空或格式非法。

        说明
        ----
        - 已过期会话会先按过期移除（触发 ``on_remove`` 清理旧 checkpointer
          状态），随后以同一 ID 创建全新会话；
        - 已有标题不会被后续问题覆盖；标题为空时由本次问题生成；
        - 新建会话导致容量超限时，先淘汰最久未活跃的会话；
        - 无论新建还是续聊，``turn_count`` 都会加 1；``question`` 为空或
          仅空白时保留原 ``last_question``。
        """
        validated = validate_thread_id_text(session_id)
        if validated is None:
            raise ValueError("session_id 不能为空")

        title_preview = (
            derive_session_title(question)
            if isinstance(question, str)
            else ""
        )
        question_preview = (
            normalize_question_preview(question)
            if isinstance(question, str)
            else ""
        )

        with self._lock:
            now = self._now()
            removed = self._purge_expired_locked(now)
            existing = self._records.get(validated)
            if existing is not None:
                updated = replace(
                    existing,
                    title=existing.title or title_preview,
                    last_question=question_preview or existing.last_question,
                    turn_count=existing.turn_count + 1,
                    updated_ts=now,
                )
                self._records[validated] = updated
                record = updated
                created = False
            else:
                removed.extend(self._make_room_locked())
                record = SessionRecord(
                    session_id=validated,
                    title=title_preview,
                    last_question=question_preview,
                    turn_count=1,
                    created_ts=now,
                    updated_ts=now,
                )
                self._records[validated] = record
                created = True

        self._notify_removed(removed)
        return record, created

    def get(self, session_id: str) -> SessionRecord | None:
        """按会话 ID 查询会话快照。

        参数
        ----
        session_id:
            会话 ID；格式由路由层校验，存储层未命中统一视为不存在。

        返回
        ----
        SessionRecord | None
            未过期会话的快照；不存在或已过期（顺带清理并触发回调）返回 None。
        """
        with self._lock:
            now = self._now()
            removed = self._purge_expired_locked(now)
            record = self._records.get(session_id)
        self._notify_removed(removed)
        return record

    def list(
        self,
        *,
        limit: int = DEFAULT_SESSION_LIST_LIMIT,
        offset: int = 0,
    ) -> tuple[list[SessionRecord], int]:
        """分页查询会话列表，按最近活跃时间倒序。

        参数
        ----
        limit:
            每页数量，必须为正整数（路由层限制在 1~100）。
        offset:
            跳过的条数，必须是非负整数。

        返回
        ----
        tuple[list[SessionRecord], int]
            ``(当前页会话列表, 清理过期后的会话总数)``；排序规则为
            ``updated_ts`` 倒序、``created_ts`` 倒序、``session_id`` 升序，
            保证相同活跃时间下顺序稳定。

        异常
        ----
        ValueError
            ``limit`` 不是正整数或 ``offset`` 不是非负整数。
        """
        if (
            isinstance(limit, bool)
            or not isinstance(limit, int)
            or limit <= 0
        ):
            raise ValueError("limit 必须是正整数")
        if (
            isinstance(offset, bool)
            or not isinstance(offset, int)
            or offset < 0
        ):
            raise ValueError("offset 必须是非负整数")
        with self._lock:
            now = self._now()
            removed = self._purge_expired_locked(now)
            ordered = sorted(
                self._records.values(),
                key=lambda record: (
                    -record.updated_ts,
                    -record.created_ts,
                    record.session_id,
                ),
            )
            total = len(ordered)
            page = ordered[offset : offset + limit]
        self._notify_removed(removed)
        return page, total

    def delete(self, session_id: str) -> bool:
        """删除指定会话。

        参数
        ----
        session_id:
            要删除的会话 ID。

        返回
        ----
        bool
            删除成功返回 True；不存在或已过期返回 False。

        说明
        ----
        删除成功会触发 ``on_remove`` 清理 checkpointer 状态；顺带清理的
        过期会话同样触发回调，但不计入本次删除结果。
        """
        with self._lock:
            now = self._now()
            removed = self._purge_expired_locked(now)
            deleted = self._records.pop(session_id, None) is not None
            if deleted:
                removed.append(session_id)
        self._notify_removed(removed)
        return deleted

    def purge_expired(self) -> int:
        """主动清理全部过期会话，返回清理的会话数量。"""
        with self._lock:
            removed = self._purge_expired_locked(self._now())
        self._notify_removed(removed)
        return len(removed)

    def count(self) -> int:
        """返回当前有效会话数量（读取前先清理过期会话）。"""
        with self._lock:
            removed = self._purge_expired_locked(self._now())
            total = len(self._records)
        self._notify_removed(removed)
        return total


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
    """把消息内容规范化为纯文本字符串。

    参数
    ----
    value:
        消息的 ``content`` 字段；可以是字符串、内容块列表或字典。

    返回
    ----
    str
        字符串原样返回；列表 / 元组按顺序提取字符串元素与内容块中的
        ``text``（或 ``content``）文本并以换行拼接；其他类型转为字符串。
    """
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
        按时间顺序的消息列表，每项为 ``{"role": ..., "content": ...}``：
        ``HumanMessage`` → ``user``、``AIMessage`` → ``assistant``、
        ``SystemMessage`` → ``system``、``ToolMessage`` → ``tool``，其他类型
        → ``other``；消息内容中的文本块会拼接为纯文本。

    说明
    ----
    - 图对象缺少 ``get_state``、读取异常或状态中没有 ``messages`` 时返回
      空列表（异常记 warning），不影响会话详情接口返回元数据；
    - 消息内容为空时仍保留该条消息，``content`` 为空字符串。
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
    # 先判断 dict 形态的状态：dict 自带 values() 方法，直接 getattr 会误取方法。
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

    @field_validator("title")
    @classmethod
    def _validate_title(cls, value: str | None) -> str:
        """复用会话标题校验规则（去空白、长度、控制字符）。"""
        return validate_session_title(value)


class SessionMessage(BaseModel):
    """会话消息历史中的单条消息。

    属性
    ----
    role:
        消息角色：user / assistant / system / tool / other。
    content:
        消息纯文本内容。
    """

    role: str
    content: str


class SessionResponse(BaseModel):
    """会话元数据响应。

    属性
    ----
    session_id:
        会话 ID，同时作为 LangGraph ``thread_id``。
    thread_id:
        与 ``session_id`` 相同的线程 ID，便于调用方直接传给 ``/chat``。
    title:
        会话标题。
    created_at:
        创建时间（ISO-8601 UTC）。
    updated_at:
        最近活跃时间（ISO-8601 UTC）。
    last_question:
        最近一次问题预览（单行，最多 200 字符）。
    turn_count:
        已记录的聊天请求次数。
    """

    session_id: str
    thread_id: str
    title: str
    created_at: str
    updated_at: str
    last_question: str
    turn_count: int


class SessionDetailResponse(SessionResponse):
    """会话详情响应：元数据 + 消息历史。

    属性
    ----
    messages:
        按时间顺序排列的消息历史；由 checkpointer 状态读取，读取失败时为空。
    """

    messages: list[SessionMessage] = Field(default_factory=list)


class SessionListResponse(BaseModel):
    """``GET /sessions`` 分页响应。

    属性
    ----
    sessions:
        当前页的会话元数据列表。
    total:
        清理过期后的会话总数，用于前端判断是否还有下一页。
    """

    sessions: list[SessionResponse]
    total: int


class SessionDeleteResponse(BaseModel):
    """``DELETE /sessions/{session_id}`` 成功响应。

    属性
    ----
    status:
        固定为 ``deleted``。
    session_id:
        被删除的会话 ID。
    """

    status: str = "deleted"
    session_id: str


# ---------------------------------------------------------------------------
# 路由
# ---------------------------------------------------------------------------


router = APIRouter(tags=["sessions"])


def get_session_store(request: Request) -> SessionStore | None:
    """从 FastAPI 应用状态读取会话存储实例。

    参数
    ----
    request:
        当前请求对象。

    返回
    ----
    SessionStore | None
        ``install_sessions()`` 挂在 ``app.state.session_store`` 的实例；
        独立使用路由未安装存储时返回 None。
    """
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
) -> SessionResponse:
    """创建一个空会话并返回会话信息。

    参数
    ----
    request:
        FastAPI 请求对象，用于读取会话存储。
    payload:
        可选的请求体；``title`` 省略或为 null 表示无标题，后续首次
        ``/chat`` 会自动用问题前缀生成标题。

    返回
    ----
    SessionResponse
        201 状态码；包含 ``session_id / thread_id / title / created_at /
        updated_at / last_question / turn_count``。
    """
    store = _require_session_store(request)
    title = payload.title if payload is not None else ""
    record = store.create(title=title or "")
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
) -> SessionListResponse:
    """分页列出会话，按最近活跃时间倒序。

    参数
    ----
    request:
        FastAPI 请求对象，用于读取会话存储。
    limit:
        每页数量，默认 20，范围 1~100。
    offset:
        跳过的条数，默认 0。

    返回
    ----
    SessionListResponse
        ``{"sessions": [...], "total": N}``；过期会话已先被清理。
    """
    store = _require_session_store(request)
    records, total = store.list(limit=limit, offset=offset)
    return SessionListResponse(
        sessions=[
            SessionResponse(**record.to_dict()) for record in records
        ],
        total=total,
    )


@router.get("/sessions/{session_id}", response_model=SessionDetailResponse)
def get_session(
    request: Request,
    session_id: str = Path(
        ...,
        min_length=1,
        max_length=MAX_THREAD_ID_LENGTH,
        pattern=THREAD_ID_PATTERN.pattern,
    ),
) -> SessionDetailResponse:
    """查询单个会话的元数据与消息历史。

    参数
    ----
    request:
        FastAPI 请求对象，用于读取会话存储与图实例。
    session_id:
        会话 ID，只允许 ``[A-Za-z0-9_-]``，长度 1~128；格式非法返回 422。

    返回
    ----
    SessionDetailResponse
        会话元数据与 ``messages`` 消息历史。

    异常
    ----
    GuardError
        会话不存在或已过期时抛出 404（``code="session_not_found"``），
        由统一异常处理器转换为 JSON 错误响应。
    """
    store = _require_session_store(request)
    record = store.get(session_id)
    if record is None:
        raise GuardError(404, "session_not_found", "会话不存在或已过期")
    graph = getattr(request.app.state, "graph", None)
    messages = (
        extract_session_messages(graph, session_id)
        if graph is not None
        else []
    )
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
) -> SessionDeleteResponse:
    """删除会话并清理对应 checkpointer 状态。

    参数
    ----
    request:
        FastAPI 请求对象，用于读取会话存储。
    session_id:
        会话 ID，规则同查询接口；格式非法返回 422。

    返回
    ----
    SessionDeleteResponse
        ``{"status": "deleted", "session_id": "..."}``。

    异常
    ----
    GuardError
        会话不存在或已过期时抛出 404（``code="session_not_found"``）。
    """
    store = _require_session_store(request)
    if not store.delete(session_id):
        raise GuardError(404, "session_not_found", "会话不存在或已过期")
    return SessionDeleteResponse(status="deleted", session_id=session_id)


# ---------------------------------------------------------------------------
# 应用装配
# ---------------------------------------------------------------------------


def install_sessions(application: Any, config: Settings) -> SessionStore:
    """为 FastAPI 应用安装会话存储与 checkpointer 清理回调。

    参数
    ----
    application:
        FastAPI 应用实例；要求 ``application.state.graph`` 已设置
        （``create_app()`` 会先创建图，再调用本函数）。
    config:
        当前生效配置；读取 ``session_ttl_seconds`` / ``session_max_sessions``，
        属性缺失时退回模块默认值。

    返回
    ----
    SessionStore
        已挂到 ``application.state.session_store`` 的会话存储实例。

    说明
    ----
    - 移除回调绑定到 ``application.state.graph`` 的 checkpointer：
      显式删除、TTL 过期与容量淘汰时调用 ``delete_thread_state`` 清理
      LangGraph 中对应 thread 的状态；
    - 本函数只负责创建并挂载存储，路由注册由 ``create_app()`` 完成；
    - 重复调用会覆盖旧的会话存储（旧记录随对象回收丢失）。
    """
    graph = getattr(application.state, "graph", None)

    def remove_thread_state(session_id: str) -> None:
        """会话被移除时清理对应 checkpointer thread 状态。"""
        if graph is not None:
            delete_thread_state(graph, session_id)

    store = SessionStore(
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
