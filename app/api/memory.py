"""跨会话长期记忆管理接口：查看、新增/纠错、删除与清空当前用户的记忆。

接口清单（全部需要登录，按当前登录用户 ``user_id`` 隔离）：

- ``GET /memory``：列出当前用户未过期的偏好与历史分析摘要；
- ``POST /memory/preferences``：新增或更新一条偏好（同 key 覆盖为最新内容）；
- ``DELETE /memory/{memory_id}``：删除当前用户的一条记忆；
- ``DELETE /memory``：清空当前用户全部长期记忆。

安全与边界
----------
- 未登录由 ``get_current_user`` 统一返回 401；访问/删除其他用户的
  ``memory_id`` 统一返回 404，不泄露记录是否存在；
- 请求体使用 ``extra="forbid"``，字段长度与 key 格式不合法返回 422；
- ``MEMORY_ENABLED=false`` 时所有接口返回 503 ``memory_disabled``；
- 所有数据访问都走 ``SqliteMemoryStore``，不在路由中直接拼 SQL。
"""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends, Request
from pydantic import BaseModel, ConfigDict, Field

from app.agent.long_term_memory import classify_preference_key
from app.api.auth import UserResponse, get_current_user
from app.api.guard import GuardError
from app.config import Settings, settings
from app.storage.app_db import init_app_schema, resolve_app_db_path
from app.storage.memory_store import (
    MEMORY_KIND_ANALYSIS,
    MEMORY_KIND_PREFERENCE,
    SqliteMemoryStore,
)

__all__ = [
    "MemoryClearResponse",
    "MemoryDeleteResponse",
    "MemoryItemResponse",
    "MemoryListResponse",
    "PreferenceCreateRequest",
    "get_memory_store",
    "install_memory",
    "router",
]


# ---------------------------------------------------------------------------
# 请求 / 响应模型
# ---------------------------------------------------------------------------

class PreferenceCreateRequest(BaseModel):
    """新增或更新用户偏好请求体。

    属性
    ----
    content:
        偏好内容，去除首尾空白后不能为空，最长 300 字符。
    key:
        可选偏好分类 key；不传时按 ``classify_preference_key`` 规则自动归类。
    """

    content: str = Field(min_length=1, max_length=300)
    key: str | None = Field(default=None, max_length=64)
    model_config = ConfigDict(extra="forbid")


class MemoryItemResponse(BaseModel):
    """单条长期记忆的对外展示结构（不包含内部 user_id 等字段）。"""

    memory_id: str
    kind: str
    key: str
    content: str
    code: str | None = None
    company_name: str | None = None
    period: str | None = None
    question: str | None = None
    citations: list[dict[str, Any]] = Field(default_factory=list)
    trace_id: str | None = None
    session_id: str | None = None
    created_at: float
    updated_at: float
    expires_at: float | None = None


class MemoryListResponse(BaseModel):
    """当前用户长期记忆列表响应。"""

    preferences: list[MemoryItemResponse] = Field(default_factory=list)
    analysis: list[MemoryItemResponse] = Field(default_factory=list)
    total: int = 0


class MemoryDeleteResponse(BaseModel):
    """删除单条记忆响应。"""

    deleted: bool


class MemoryClearResponse(BaseModel):
    """清空当前用户记忆响应。"""

    deleted: int


# ---------------------------------------------------------------------------
# 依赖与安装
# ---------------------------------------------------------------------------

def _get_request_settings(request: Request) -> Settings:
    """读取应用当前生效配置（优先 app.state.settings，回退全局 settings）。"""
    current = getattr(request.app.state, "settings", None)
    return current if isinstance(current, Settings) else settings


def get_memory_store(request: Request) -> SqliteMemoryStore | None:
    """从 FastAPI 应用状态读取长期记忆存储实例；未安装时返回 None。"""
    return getattr(request.app.state, "memory_store", None)


def _require_memory_store(request: Request) -> SqliteMemoryStore:
    """获取可用的长期记忆存储；未启用/未初始化时返回统一 503 错误。"""
    current_settings = _get_request_settings(request)
    if not getattr(current_settings, "memory_enabled", True):
        raise GuardError(503, "memory_disabled", "长期记忆功能未启用")
    store = get_memory_store(request)
    if store is None:
        raise GuardError(
            503,
            "memory_store_unavailable",
            "长期记忆存储未初始化",
        )
    return store


def install_memory(application: Any, config: Settings) -> SqliteMemoryStore:
    """为 FastAPI 应用安装长期记忆存储与 ``/memory`` 路由。

    参数
    ----
    application:
        FastAPI 应用实例；要求已安装认证/会话存储（``app.state.app_db_path``
        可用）。
    config:
        当前生效配置；读取 ``app_db_path`` 以及记忆条数上限/TTL 配置。

    返回
    ----
    SqliteMemoryStore
        已挂到 ``application.state.memory_store`` 的长期记忆存储实例。
    """
    # 复用认证/会话的 SQLite 路径，启动时补齐表结构并把存储挂到 app.state。
    configured_path = getattr(application.state, "app_db_path", None)
    db_path = resolve_app_db_path(
        configured_path if configured_path else config.app_db_path
    )
    init_app_schema(db_path)
    store = SqliteMemoryStore(
        db_path,
        max_preferences=getattr(config, "memory_max_preferences", 20),
        max_analysis=getattr(config, "memory_max_analysis", 50),
        ttl_seconds=getattr(config, "memory_ttl_seconds", 7776000.0),
    )
    application.state.memory_store = store
    application.include_router(router)
    return store


def _to_item(record: dict[str, Any]) -> MemoryItemResponse:
    """把存储层记录转换为响应模型，忽略多余内部字段。"""
    return MemoryItemResponse(
        memory_id=record["memory_id"],
        kind=record["kind"],
        key=record["key"],
        content=record["content"],
        code=record.get("code"),
        company_name=record.get("company_name"),
        period=record.get("period"),
        question=record.get("question"),
        citations=list(record.get("citations") or []),
        trace_id=record.get("trace_id"),
        session_id=record.get("session_id"),
        created_at=record["created_at"],
        updated_at=record["updated_at"],
        expires_at=record.get("expires_at"),
    )


# ---------------------------------------------------------------------------
# 路由
# ---------------------------------------------------------------------------

router = APIRouter(tags=["memory"])


@router.get("/memory", response_model=MemoryListResponse)
def list_memories(
    request: Request,
    user: UserResponse = Depends(get_current_user),
) -> MemoryListResponse:
    """列出当前用户未过期的偏好与历史分析摘要。"""
    store = _require_memory_store(request)
    current_settings = _get_request_settings(request)
    pref_limit = max(
        100,
        int(getattr(current_settings, "memory_max_preferences", 20)),
    )
    analysis_limit = max(
        100,
        int(getattr(current_settings, "memory_max_analysis", 50)),
    )
    preferences = [
        _to_item(item)
        for item in store.list_memories(
            user.user_id,
            kind=MEMORY_KIND_PREFERENCE,
            limit=pref_limit,
        )
    ]
    analysis = [
        _to_item(item)
        for item in store.list_memories(
            user.user_id,
            kind=MEMORY_KIND_ANALYSIS,
            limit=analysis_limit,
        )
    ]
    return MemoryListResponse(
        preferences=preferences,
        analysis=analysis,
        total=len(preferences) + len(analysis),
    )


@router.post("/memory/preferences", response_model=MemoryItemResponse)
def upsert_preference(
    request: Request,
    payload: PreferenceCreateRequest,
    user: UserResponse = Depends(get_current_user),
) -> MemoryItemResponse:
    """新增或更新一条用户偏好；相同 key 以最新内容覆盖（纠错）。"""
    store = _require_memory_store(request)
    # 未显式提供 key 时按内容自动归类；同 key 再次写入会覆盖旧偏好。
    key = (
        payload.key
        if payload.key is not None
        else classify_preference_key(payload.content)
    )
    try:
        record = store.upsert_preference(
            user.user_id,
            key,
            payload.content,
        )
    except ValueError as exc:
        raise GuardError(422, "invalid_input", str(exc)) from exc
    return _to_item(record)


@router.delete("/memory/{memory_id}", response_model=MemoryDeleteResponse)
def delete_memory(
    request: Request,
    memory_id: str,
    user: UserResponse = Depends(get_current_user),
) -> MemoryDeleteResponse:
    """删除当前用户的一条记忆；不存在或属于其他用户返回 404。"""
    store = _require_memory_store(request)
    try:
        deleted = store.delete_memory(user.user_id, memory_id)
    except ValueError as exc:
        raise GuardError(422, "invalid_input", str(exc)) from exc
    if not deleted:
        raise GuardError(404, "memory_not_found", "记忆不存在")
    return MemoryDeleteResponse(deleted=True)


@router.delete("/memory", response_model=MemoryClearResponse)
def clear_memories(
    request: Request,
    user: UserResponse = Depends(get_current_user),
) -> MemoryClearResponse:
    """清空当前用户全部长期记忆并返回删除数量。"""
    store = _require_memory_store(request)
    deleted = store.clear_memories(user.user_id)
    return MemoryClearResponse(deleted=deleted)
