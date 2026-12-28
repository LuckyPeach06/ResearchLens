"""简单用户认证接口：账号密码注册 / 登录 / 退出 / 当前用户。

本模块提供最小可用的本地用户体系（SQLite 存储，无第三方依赖）：

1. ``POST /auth/register``：注册新账号（开放注册），成功后自动登录写 Cookie；
2. ``POST /auth/login``：账号密码登录，失败统一返回 401 不区分用户是否存在；
3. ``POST /auth/logout``：删除数据库令牌并清除 Cookie；
4. ``GET /auth/me``：返回当前登录用户，未登录返回 401。

鉴权方式
--------
登录成功后把随机令牌写入 HttpOnly Cookie ``rl_session``（SameSite=Lax），
数据库只保存令牌的 SHA-256 哈希；业务接口通过 ``get_current_user`` 依赖
读取 Cookie 并校验令牌有效期，统一使用 guard 的 JSON 错误格式：

- 401 ``unauthorized``：未登录或令牌过期；
- 401 ``invalid_credentials``：用户名或密码错误；
- 409 ``username_exists``：注册时用户名已存在；
- 422：用户名 / 密码格式不符合规则（Pydantic 校验）。

安全说明
--------
- 密码使用 PBKDF2-HMAC-SHA256 + 随机盐哈希存储，校验采用常量时间比较；
- 本实现面向本地单机演示：不提供邮箱验证、找回密码、OAuth；管理员用户管理
  接口见 ``app.api.admin``，第一个注册的用户自动成为管理员。
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from fastapi import APIRouter, Depends, Request, Response
from pydantic import BaseModel, ConfigDict, Field, field_validator

from app.api.guard import GuardError
from app.storage.app_db import (
    UsernameExistsError,
    authenticate,
    create_auth_token,
    create_user,
    delete_auth_token,
    get_user_by_token,
    init_app_schema,
    resolve_app_db_path,
    validate_password,
    validate_username,
)
from app.config import Settings

# 登录 Cookie 名称；前端通过同源请求自动携带，无需读取其值。
COOKIE_NAME = "rl_session"

__all__ = [
    "COOKIE_NAME",
    "LoginRequest",
    "RegisterRequest",
    "UserResponse",
    "get_app_db_path",
    "get_current_user",
    "install_auth",
    "router",
]


class RegisterRequest(BaseModel):
    """注册请求体（格式校验在接口内执行，返回统一的 GuardError JSON）。

    属性
    ----
    username:
        3~32 位字母、数字、下划线或连字符；去除首尾空白。
    password:
        长度 6~128 位，不能全为空白。
    """

    username: str = Field(min_length=1, max_length=64)
    password: str = Field(min_length=1, max_length=128)
    model_config = ConfigDict(extra="forbid")


class LoginRequest(BaseModel):
    """登录请求体：只做基础长度校验，错误凭证统一由认证逻辑返回 401。"""

    username: str = Field(min_length=1, max_length=64)
    password: str = Field(min_length=1, max_length=128)
    model_config = ConfigDict(extra="forbid")

    @field_validator("username")
    @classmethod
    def _strip_username(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("用户名不能为空")
        return stripped


class UserResponse(BaseModel):
    """公开用户信息（不包含密码哈希）。"""

    user_id: str
    username: str
    created_at: str
    is_admin: bool = False


def get_app_db_path(request: Request) -> Path:
    """获取当前应用使用的 SQLite 状态库路径。

    参数
    ----
    request:
        当前请求；路径由 ``install_auth`` / ``install_sessions`` 挂在
        ``app.state.app_db_path``。

    返回
    ----
    Path
        解析后的 SQLite 文件绝对路径。
    """
    configured = getattr(request.app.state, "app_db_path", None)
    if configured:
        return Path(configured)
    current_settings = getattr(request.app.state, "settings", None)
    raw = getattr(current_settings, "app_db_path", None)
    return resolve_app_db_path(raw)


def _get_auth_settings(request: Request) -> Settings:
    """读取当前应用配置（优先 app.state.settings，回退全局 settings）。"""
    current = getattr(request.app.state, "settings", None)
    if current is not None:
        return current
    from app.config import settings as global_settings

    return global_settings


def _set_auth_cookie(
    request: Request,
    response: Response,
    token: str,
    ttl_seconds: float,
) -> None:
    """把登录令牌写入 HttpOnly SameSite=Lax Cookie。"""
    max_age = max(1, int(ttl_seconds))
    # 本地 HTTP 不强制 secure；HTTPS 部署时浏览器只通过加密连接回传 Cookie。
    secure = request.url.scheme == "https"
    response.set_cookie(
        key=COOKIE_NAME,
        value=token,
        max_age=max_age,
        httponly=True,
        samesite="lax",
        path="/",
        secure=secure,
    )


def get_current_user(request: Request) -> UserResponse:
    """FastAPI 依赖：从 Cookie 读取并校验登录令牌，返回当前用户。

    异常
    ----
    GuardError
        未登录、令牌缺失/过期/无效时抛出 401 ``unauthorized``，由统一异常
        处理器转换为 JSON 错误响应。
    """
    token = request.cookies.get(COOKIE_NAME)
    # 只查哈希与有效期，令牌无效/过期统一按未登录处理，不泄露具体原因。
    user = get_user_by_token(get_app_db_path(request), token) if token else None
    if user is None:
        raise GuardError(401, "unauthorized", "请先登录")
    return UserResponse(**user)


router = APIRouter(tags=["auth"])


@router.post("/auth/register", status_code=201, response_model=UserResponse)
def register(
    request: Request,
    payload: RegisterRequest,
    response: Response,
) -> UserResponse:
    """注册新账号并自动登录（写入 Cookie）。"""
    db_path = get_app_db_path(request)
    try:
        username = validate_username(payload.username)
        password = validate_password(payload.password)
    except ValueError as exc:
        raise GuardError(422, "invalid_input", str(exc)) from exc
    try:
        user = create_user(db_path, username, password)
    except UsernameExistsError as exc:
        raise GuardError(409, "username_exists", "用户名已存在") from exc

    current_settings = _get_auth_settings(request)
    ttl_seconds = float(getattr(current_settings, "auth_token_ttl_seconds", 604800.0))
    # 注册成功后直接签发登录令牌并写 Cookie，用户无需再登录一次。
    token = create_auth_token(db_path, user["user_id"], ttl_seconds)
    _set_auth_cookie(request, response, token, ttl_seconds)
    return UserResponse(**user)


@router.post("/auth/login", response_model=UserResponse)
def login(
    request: Request,
    payload: LoginRequest,
    response: Response,
) -> UserResponse:
    """使用用户名与密码登录；失败统一返回 401，不区分用户是否存在。"""
    db_path = get_app_db_path(request)
    user = authenticate(db_path, payload.username, payload.password)
    # 不区分“用户不存在”和“密码错误”，避免账号枚举。
    if user is None:
        raise GuardError(401, "invalid_credentials", "用户名或密码错误")

    current_settings = _get_auth_settings(request)
    ttl_seconds = float(getattr(current_settings, "auth_token_ttl_seconds", 604800.0))
    token = create_auth_token(db_path, user["user_id"], ttl_seconds)
    _set_auth_cookie(request, response, token, ttl_seconds)
    return UserResponse(**user)


@router.post("/auth/logout")
def logout(request: Request, response: Response) -> dict[str, str]:
    """退出登录：删除数据库令牌并清除 Cookie（未登录时也安全返回）。"""
    token = request.cookies.get(COOKIE_NAME)
    if token:
        # 先删除数据库令牌使旧 Cookie 立即失效，再让浏览器清除 Cookie。
        delete_auth_token(get_app_db_path(request), token)
    response.delete_cookie(COOKIE_NAME, path="/")
    return {"status": "ok"}


@router.get("/auth/me", response_model=UserResponse)
def me(user: UserResponse = Depends(get_current_user)) -> UserResponse:
    """返回当前登录用户信息；未登录返回 401。"""
    return user


def install_auth(application: Any, config: Settings) -> Path:
    """初始化应用状态库并挂载认证路由。

    参数
    ----
    application:
        FastAPI 应用实例。
    config:
        当前生效配置；读取 ``app_db_path``。

    返回
    ----
    Path
        解析后的 SQLite 状态库路径（同时挂到 ``application.state.app_db_path``）。
    """
    # 启动时创建/校验 SQLite 表结构，把路径挂到 app.state 供依赖读取。
    db_path = resolve_app_db_path(config.app_db_path)
    init_app_schema(db_path)
    application.state.app_db_path = db_path
    application.include_router(router)
    return db_path
