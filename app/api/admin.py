"""管理员用户管理接口：用户信息的增删改查（仅管理员可调用）。

本模块提供最小可用的后台用户管理能力：

1. ``GET /admin/users``：列出全部用户；
2. ``POST /admin/users``：新增用户（指定用户名与密码）；
3. ``PATCH /admin/users/{user_id}``：修改用户名或重置密码；
4. ``DELETE /admin/users/{user_id}``：删除用户（级联删除其令牌与会话，不能删除自己）。

权限规则：第一个注册的用户自动成为管理员（``users.is_admin=1``）；普通登录
用户调用这些接口返回 403 ``forbidden``，未登录返回 401。
"""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends, Request
from pydantic import BaseModel, ConfigDict, Field

from app.api.auth import UserResponse, get_app_db_path, get_current_user
from app.api.guard import GuardError
from app.storage.app_db import (
    UsernameExistsError,
    create_user,
    delete_user,
    list_users,
    update_user,
    validate_password,
    validate_username,
)

__all__ = [
    "AdminCreateUserRequest",
    "AdminUpdateUserRequest",
    "get_current_admin",
    "router",
]


class AdminCreateUserRequest(BaseModel):
    """管理员新增用户请求体。"""

    username: str = Field(min_length=1, max_length=64)
    password: str = Field(min_length=1, max_length=128)
    model_config = ConfigDict(extra="forbid")


class AdminUpdateUserRequest(BaseModel):
    """管理员修改用户请求体：username 与 password 至少提供一个。"""

    username: str | None = Field(default=None, max_length=64)
    password: str | None = Field(default=None, max_length=128)
    model_config = ConfigDict(extra="forbid")


def get_current_admin(
    request: Request,
    user: UserResponse = Depends(get_current_user),
) -> UserResponse:
    """FastAPI 依赖：要求当前登录用户是管理员，否则返回 403。"""
    # 所有 /admin 路由共用此依赖，未登录先由 get_current_user 返回 401。
    if not user.is_admin:
        raise GuardError(403, "forbidden", "需要管理员权限")
    return user


router = APIRouter(prefix="/admin", tags=["admin"])


@router.get("/users", response_model=list[UserResponse])
def list_all_users(
    request: Request,
    _admin: UserResponse = Depends(get_current_admin),
) -> list[UserResponse]:
    """列出全部用户（不含密码哈希）。"""
    users = list_users(get_app_db_path(request))
    return [UserResponse(**user) for user in users]


@router.post("/users", status_code=201, response_model=UserResponse)
def add_user(
    request: Request,
    payload: AdminCreateUserRequest,
    _admin: UserResponse = Depends(get_current_admin),
) -> UserResponse:
    """新增用户；用户名重复返回 409，格式不合法返回 422。"""
    db_path = get_app_db_path(request)
    # 先按统一规则校验用户名/密码格式，再写库；错误分别映射到 422/409。
    try:
        username = validate_username(payload.username)
        password = validate_password(payload.password)
    except ValueError as exc:
        raise GuardError(422, "invalid_input", str(exc)) from exc
    try:
        user = create_user(db_path, username, password)
    except UsernameExistsError as exc:
        raise GuardError(409, "username_exists", "用户名已存在") from exc
    return UserResponse(**user)


@router.patch("/users/{user_id}", response_model=UserResponse)
def edit_user(
    request: Request,
    user_id: str,
    payload: AdminUpdateUserRequest,
    _admin: UserResponse = Depends(get_current_admin),
) -> UserResponse:
    """修改用户名或重置密码；用户不存在返回 404。"""
    # PATCH 语义要求至少改一个字段，空请求直接拒绝。
    if payload.username is None and payload.password is None:
        raise GuardError(422, "invalid_input", "至少提供 username 或 password")
    db_path = get_app_db_path(request)
    try:
        username = (
            validate_username(payload.username)
            if payload.username is not None
            else None
        )
        password = (
            validate_password(payload.password)
            if payload.password is not None
            else None
        )
    except ValueError as exc:
        raise GuardError(422, "invalid_input", str(exc)) from exc
    try:
        user: dict[str, Any] | None = update_user(
            db_path,
            user_id,
            username=username,
            password=password,
        )
    except UsernameExistsError as exc:
        raise GuardError(409, "username_exists", "用户名已存在") from exc
    if user is None:
        raise GuardError(404, "user_not_found", "用户不存在")
    return UserResponse(**user)


@router.delete("/users/{user_id}")
def remove_user(
    request: Request,
    user_id: str,
    admin: UserResponse = Depends(get_current_admin),
) -> dict[str, str]:
    """删除用户及其令牌、会话；不能删除当前登录的自己。"""
    # 禁止删除自己，避免管理员误操作后失去唯一管理员账号。
    if user_id == admin.user_id:
        raise GuardError(400, "cannot_delete_self", "不能删除当前登录账号")
    if not delete_user(get_app_db_path(request), user_id):
        raise GuardError(404, "user_not_found", "用户不存在")
    return {"status": "ok"}
