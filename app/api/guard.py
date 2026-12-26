"""API 请求守卫：参数校验、限流、超时预算与流式失败重试策略。

本模块为服务化接口提供与业务无关的横切守卫能力，当前接入 `POST /chat`：

1. **请求校验**：
   - 传输层（``ChatGuardMiddleware``）：只拦截 ``POST /chat``，校验
     ``Content-Type`` 必须为 JSON、``Content-Length`` 不超过上限；不缓冲响应体，
     不影响 SSE 流式输出；
   - 语义层（``validate_question_text`` / ``validate_thread_id_text``）：
     由 ``ChatRequest`` 在 Pydantic 校验阶段调用，非法输入返回 422；
2. **限流**：``RateLimiter`` 按客户端 IP 维护内存滑动窗口（默认 30 次 /
   60 秒，可用环境变量配置）；超限返回 429、JSON 错误体与 ``Retry-After``
   响应头。当前为单进程内存实现，进程重启清零、多 worker 不共享；
3. **超时**：``Deadline`` 提供可注入时钟的超时预算对象，``/chat`` 异步生成器
   用它判断剩余时间，超时发送 SSE ``error``（``code="timeout"``）并关闭流；
4. **重试**：``RetryPolicy`` 描述流式失败重试规则；仅当尚未输出任何节点
   ``progress`` 事件时才允许自动重试，已有进度后失败直接返回
   ``error(stream_error)``，避免重复进度、重复 LLM 调用和状态混乱。

错误响应统一为::

    {"status": "error", "code": "<错误码>", "message": "<可读说明>"}

常见状态码：415 非 JSON 请求、413 请求体过大、429 触发限流；语义校验失败由
FastAPI/Pydantic 返回 422。
"""

from __future__ import annotations

import math
import re
import threading
import time
import unicodedata
from collections import deque
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

from starlette.datastructures import Headers
from starlette.requests import Request
from starlette.responses import JSONResponse
from starlette.types import ASGIApp, Receive, Scope, Send

from app.config import Settings

# 问题与 thread_id 的基础校验规则；更严格的输入白名单与密钥检查由后续安全任务负责。
MAX_QUESTION_LENGTH = 2000
MAX_THREAD_ID_LENGTH = 128

# thread_id 只允许字母、数字、下划线和连字符，避免把任意字符串直接写入会话标识。
THREAD_ID_PATTERN = re.compile(r"^[A-Za-z0-9_-]{1,128}$")

# 允许出现在问题里的空白控制字符；NUL 与其他 C0 控制字符会被拒绝。
_ALLOWED_CONTROL_CHARS = frozenset({"\t", "\n", "\r"})

# 禁止出现在用户问题里的不可见 Unicode 字符类别：
# - Cf：格式字符（零宽空格、BOM、双向覆盖控制符等，可能用于隐藏注入内容）；
# - Cs：代理项；Co：私用区字符。这些字符对正常投研问题没有意义。
FORBIDDEN_UNICODE_CATEGORIES = frozenset({"Cf", "Cs", "Co"})

# 错误信息/日志脱敏使用的密钥形态正则；只保留高置信度模式，
# 避免误伤普通错误文本。替换时统一用 *** 掩盖，不保留完整密钥。
_REDACT_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "private_key",
        re.compile(
            r"-----BEGIN [A-Z ]*PRIVATE KEY-----.*?"
            r"-----END [A-Z ]*PRIVATE KEY-----",
            re.DOTALL,
        ),
    ),
    (
        "bearer",
        re.compile(
            r"(?i)\bBearer\s+[A-Za-z0-9._~+/=-]{8,}"
        ),
    ),
    (
        "sk_key",
        re.compile(r"(?<![A-Za-z0-9])sk-[A-Za-z0-9_-]{8,}"),
    ),
    (
        "jwt",
        re.compile(
            r"(?<![A-Za-z0-9_-])eyJ[A-Za-z0-9_-]{8,}"
            r"\.[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}"
        ),
    ),
    (
        "aws_key",
        re.compile(r"(?<![A-Z0-9])AKIA[0-9A-Z]{16}(?![A-Z0-9])"),
    ),
    (
        "github_token",
        re.compile(r"(?<![A-Za-z0-9])ghp_[A-Za-z0-9]{20,}"),
    ),
    (
        "key_value",
        re.compile(
            r"(?i)\b(api[_-]?key|token|secret|password|passwd)"
            r"\s*[:=]\s*[\"']?"
            r"([A-Za-z0-9._~+/=-]{6,})"
            r"[\"']?"
        ),
    ),
)

# 限流按 key 维护滑动窗口；每处理这么多次检查才顺带清理一次空 key，降低开销。
_CLEANUP_INTERVAL = 256

__all__ = [
    "ChatGuardMiddleware",
    "Deadline",
    "FORBIDDEN_UNICODE_CATEGORIES",
    "GuardError",
    "MAX_QUESTION_LENGTH",
    "MAX_THREAD_ID_LENGTH",
    "RateLimitDecision",
    "RateLimiter",
    "RetryPolicy",
    "THREAD_ID_PATTERN",
    "guard_error_response",
    "guard_exception_handler",
    "install_guard",
    "redact_sensitive_text",
    "validate_question_text",
    "validate_thread_id_text",
]


# ---------------------------------------------------------------------------
# 语义校验
# ---------------------------------------------------------------------------


def validate_question_text(value: object) -> str:
    """校验并规范化用户问题文本。

    参数
    ----
    value:
        请求中的 question 字段，必须是字符串。

    返回
    ----
    str
        去除首尾空白后的非空问题文本。

    异常
    ----
    ValueError
        不是字符串、去除空白后为空、超过 ``MAX_QUESTION_LENGTH`` 字符，
        包含非法控制字符（允许 ``\\t``、``\\n``、``\\r``），或包含零宽空格、
        双向控制符等不可见 Unicode 格式字符时抛出。
    """
    if not isinstance(value, str):
        raise ValueError("question 必须是字符串")
    stripped = value.strip()
    if not stripped:
        raise ValueError("question 不能为空")
    if len(stripped) > MAX_QUESTION_LENGTH:
        raise ValueError(
            f"question 长度不能超过 {MAX_QUESTION_LENGTH} 字符"
        )
    for char in stripped:
        if char in _ALLOWED_CONTROL_CHARS:
            continue
        category = unicodedata.category(char)
        if category == "Cc":
            raise ValueError("question 包含非法控制字符")
        if category in FORBIDDEN_UNICODE_CATEGORIES:
            raise ValueError("question 包含非法不可见字符")
    return stripped


def validate_thread_id_text(value: object) -> str | None:
    """校验并规范化可选的 thread_id。

    参数
    ----
    value:
        请求中的 thread_id 字段；允许 None、字符串。

    返回
    ----
    str | None
        None 保持 None；字符串返回去除首尾空白后的值。

    异常
    ----
    ValueError
        不是字符串 / None、去除空白后为空、超过 ``MAX_THREAD_ID_LENGTH``
        或不符合 ``[A-Za-z0-9_-]`` 白名单时抛出。
    """
    if value is None:
        return None
    if not isinstance(value, str):
        raise ValueError("thread_id 必须是字符串或 null")
    stripped = value.strip()
    if not stripped:
        raise ValueError("thread_id 不能为空字符串")
    if len(stripped) > MAX_THREAD_ID_LENGTH:
        raise ValueError(
            f"thread_id 长度不能超过 {MAX_THREAD_ID_LENGTH} 字符"
        )
    if not THREAD_ID_PATTERN.fullmatch(stripped):
        raise ValueError("thread_id 只能包含字母、数字、下划线和连字符")
    return stripped


def redact_sensitive_text(text: str) -> str:
    """脱敏文本中的疑似密钥/令牌，避免出现在日志或错误响应中。

    参数
    ----
    text:
        任意文本；非字符串时返回空字符串。

    返回
    ----
    str
        将常见密钥形态替换为 ``***`` 后的文本；普通文本保持不变。

    说明
    ----
    覆盖 PEM 私钥块、Bearer token、``sk-...``、JWT、AWS Access Key、
    GitHub token 以及 ``api_key=...`` / ``token=...`` / ``password=...``
    这类键值赋值。该函数是防御性兜底，不依赖已知配置密钥，也不回显
    原始密钥内容。
    """
    if not isinstance(text, str) or not text:
        return text if isinstance(text, str) else ""

    redacted = text
    for kind, pattern in _REDACT_PATTERNS:
        if kind == "key_value":
            redacted = pattern.sub(
                lambda match: f"{match.group(1)}=***",
                redacted,
            )
        else:
            redacted = pattern.sub("***", redacted)
    return redacted


# ---------------------------------------------------------------------------
# 守卫错误与响应
# ---------------------------------------------------------------------------


class GuardError(Exception):
    """守卫层主动拒绝请求时抛出的异常。

    参数
    ----
    status_code:
        HTTP 状态码（如 415 / 413 / 429）。
    code:
        机器可读错误码（如 ``unsupported_media_type`` / ``rate_limited``）。
    message:
        面向调用方的可读错误说明。
    headers:
        可选的响应头（例如 429 的 ``Retry-After``）。

    说明
    ----
    由 ``create_app()`` 注册的 ``guard_exception_handler`` 转换为统一 JSON
    错误响应；纯 ASGI 中间件路径直接调用 ``guard_error_response`` 返回。
    """

    def __init__(
        self,
        status_code: int,
        code: str,
        message: str,
        *,
        headers: Mapping[str, str] | None = None,
    ) -> None:
        self.status_code = status_code
        self.code = code
        self.message = message
        self.headers = dict(headers) if headers else {}
        super().__init__(message)


def guard_error_response(exc: GuardError) -> JSONResponse:
    """把 ``GuardError`` 转换为统一结构的 JSON 响应。

    参数
    ----
    exc:
        守卫异常对象。

    返回
    ----
    JSONResponse
        状态码为 ``exc.status_code``，body 为
        ``{"status": "error", "code": exc.code, "message": exc.message}``，
        响应头包含 ``exc.headers``。
    """
    return JSONResponse(
        status_code=exc.status_code,
        content={
            "status": "error",
            "code": exc.code,
            "message": exc.message,
        },
        headers=exc.headers or None,
    )


async def guard_exception_handler(
    request: Request,
    exc: GuardError,
) -> JSONResponse:
    """FastAPI 异常处理器：把路由/依赖抛出的 ``GuardError`` 转为 JSON 响应。"""
    return guard_error_response(exc)


# ---------------------------------------------------------------------------
# 限流：按客户端 IP 的内存滑动窗口
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class RateLimitDecision:
    """一次限流检查的结果。

    属性
    ----
    allowed:
        是否允许本次请求。
    limit:
        当前限流配置的窗口内最大请求数。
    remaining:
        本次检查后窗口内剩余可用次数；被拒绝时为 0。
    retry_after_seconds:
        被拒绝时建议客户端等待的秒数；允许时为 0.0。
    """

    allowed: bool
    limit: int
    remaining: int
    retry_after_seconds: float


def _validate_positive_number(value: object, field_name: str) -> float:
    """校验数值为大于 0 的有限数并返回 float。"""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{field_name} 必须是大于 0 的有限数值")
    normalized = float(value)
    if not math.isfinite(normalized) or normalized <= 0:
        raise ValueError(f"{field_name} 必须是大于 0 的有限数值")
    return normalized


def _validate_positive_int(value: object, field_name: str) -> int:
    """校验整数为正整数（拒绝 bool）并返回 int。"""
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{field_name} 必须是正整数")
    return value


class RateLimiter:
    """按 key（通常是客户端 IP）的内存滑动窗口限流器。

    参数
    ----
    limit:
        单个窗口内允许的最大请求数，必须是正整数。
    window_seconds:
        滑动窗口长度（秒），必须是大于 0 的有限数值。
    clock:
        可注入的单调时钟函数，默认 ``time.monotonic``；测试可传入假时钟
        精确验证窗口滑动，不依赖真实 sleep。

    说明
    ----
    - 每个 key 维护一个时间戳队列；每次 ``check()`` 先移除早于
      ``now - window_seconds`` 的记录，再判断是否达到上限；
    - 通过 ``threading.Lock`` 保证多线程（FastAPI 线程池）调用安全；
    - 每 ``_CLEANUP_INTERVAL`` 次检查顺带清理一次空 key，避免长期运行后
      key 数量无限增长；
    - 当前为单进程内存实现：进程重启会清空计数，多 worker 之间不共享；
      后续需要分布式限流时可替换为 Redis 等共享存储实现。
    """

    def __init__(
        self,
        limit: int,
        window_seconds: float,
        *,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.limit = _validate_positive_int(limit, "limit")
        self.window_seconds = _validate_positive_number(
            window_seconds,
            "window_seconds",
        )
        self._clock = clock
        self._events: dict[str, deque[float]] = {}
        self._lock = threading.Lock()
        self._check_count = 0

    def check(self, key: str) -> RateLimitDecision:
        """检查一次请求是否放行。

        参数
        ----
        key:
            限流维度（如客户端 IP）；为空或非字符串时按 ``"unknown"`` 处理。

        返回
        ----
        RateLimitDecision
            放行时记录本次请求时间戳并返回剩余额度；超限时不写入时间戳，
            返回 ``allowed=False`` 与建议等待的 ``retry_after_seconds``。
        """
        normalized_key = (
            key if isinstance(key, str) and key else "unknown"
        )
        now = self._clock()
        with self._lock:
            self._check_count += 1
            if self._check_count % _CLEANUP_INTERVAL == 0:
                self._prune_empty_keys(now)

            events = self._events.get(normalized_key)
            if events is None:
                events = deque()
                self._events[normalized_key] = events

            cutoff = now - self.window_seconds
            while events and events[0] <= cutoff:
                events.popleft()

            if len(events) >= self.limit:
                oldest = events[0]
                retry_after = max(
                    oldest + self.window_seconds - now,
                    0.0,
                )
                return RateLimitDecision(
                    allowed=False,
                    limit=self.limit,
                    remaining=0,
                    retry_after_seconds=retry_after,
                )

            events.append(now)
            return RateLimitDecision(
                allowed=True,
                limit=self.limit,
                remaining=self.limit - len(events),
                retry_after_seconds=0.0,
            )

    def _prune_empty_keys(self, now: float) -> None:
        """清理窗口内已无记录的 key（调用方需持有锁）。"""
        cutoff = now - self.window_seconds
        for key in list(self._events.keys()):
            events = self._events[key]
            while events and events[0] <= cutoff:
                events.popleft()
            if not events:
                del self._events[key]

    def reset(self) -> None:
        """清空全部限流记录（主要用于测试或运维重置）。"""
        with self._lock:
            self._events.clear()
            self._check_count = 0


# ---------------------------------------------------------------------------
# 纯 ASGI 请求守卫中间件
# ---------------------------------------------------------------------------


def _is_json_content_type(value: str) -> bool:
    """判断 Content-Type 是否为 application/json（允许带 charset 参数）。"""
    if not isinstance(value, str):
        return False
    media_type = value.split(";", 1)[0].strip().lower()
    return media_type == "application/json"


def _client_key(scope: Scope) -> str:
    """从 ASGI scope 提取客户端 IP；缺失时返回 ``"unknown"``。"""
    client = scope.get("client")
    if (
        isinstance(client, (list, tuple))
        and client
        and isinstance(client[0], str)
        and client[0]
    ):
        return client[0]
    return "unknown"


async def _send_guard_error(
    scope: Scope,
    receive: Receive,
    send: Send,
    *,
    status_code: int,
    code: str,
    message: str,
    headers: Mapping[str, str] | None = None,
) -> None:
    """在中间件中直接发送统一 JSON 错误响应。"""
    response = JSONResponse(
        status_code=status_code,
        content={
            "status": "error",
            "code": code,
            "message": message,
        },
        headers=dict(headers) if headers else None,
    )
    await response(scope, receive, send)


class ChatGuardMiddleware:
    """`/chat` 请求守卫中间件（纯 ASGI 实现）。

    只拦截 ``POST /chat``，依次检查：

    1. ``Content-Type`` 必须为 ``application/json`` → 否则 415；
    2. ``Content-Length`` 不超过 ``settings.api_max_request_bytes`` → 否则 413；
    3. 若 ``app.state.rate_limiter`` 存在，则按客户端 IP 限流 → 超限 429 +
       ``Retry-After`` / ``X-RateLimit-Limit`` 响应头。

    其他路径（如 ``/health``、``/``）与方法直接放行。

    说明
    ----
    - 不使用 ``BaseHTTPMiddleware``，直接 ``await self.app(...)`` 透传，
      不读取/缓冲请求体或响应体，避免破坏 SSE 流式输出；
    - 当前生效配置与限流器从 ``scope["app"].state`` 读取，便于测试替换
      ``app.state.rate_limiter``（例如注入假时钟）而不重建中间件；
    - 守卫拒绝发生在进入 FastAPI 路由与 Pydantic 校验之前，非法请求不会
      触发图执行。
    """

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(
        self,
        scope: Scope,
        receive: Receive,
        send: Send,
    ) -> None:
        """ASGI 入口：对 POST /chat 执行守卫检查，其余请求透传。"""
        if (
            scope.get("type") != "http"
            or scope.get("method") != "POST"
            or scope.get("path") != "/chat"
        ):
            await self.app(scope, receive, send)
            return

        application = scope.get("app")
        state = getattr(application, "state", None)
        config = getattr(state, "settings", None)

        headers = Headers(scope=scope)
        if not _is_json_content_type(headers.get("content-type", "")):
            await _send_guard_error(
                scope,
                receive,
                send,
                status_code=415,
                code="unsupported_media_type",
                message="Content-Type 必须为 application/json",
            )
            return

        max_bytes = getattr(config, "api_max_request_bytes", 16384)
        raw_length = headers.get("content-length")
        if raw_length is not None:
            try:
                content_length = int(raw_length)
            except (TypeError, ValueError):
                content_length = None
            if content_length is not None and content_length > max_bytes:
                await _send_guard_error(
                    scope,
                    receive,
                    send,
                    status_code=413,
                    code="request_too_large",
                    message=f"请求体过大（上限 {max_bytes} 字节）",
                )
                return

        limiter = getattr(state, "rate_limiter", None)
        if limiter is not None:
            decision = limiter.check(_client_key(scope))
            if not decision.allowed:
                retry_after = max(
                    1,
                    math.ceil(decision.retry_after_seconds),
                )
                await _send_guard_error(
                    scope,
                    receive,
                    send,
                    status_code=429,
                    code="rate_limited",
                    message="请求过于频繁，请稍后重试",
                    headers={
                        "Retry-After": str(retry_after),
                        "X-RateLimit-Limit": str(decision.limit),
                    },
                )
                return

        await self.app(scope, receive, send)


# ---------------------------------------------------------------------------
# 超时预算与重试策略
# ---------------------------------------------------------------------------


class Deadline:
    """基于单调时钟的超时预算对象。

    参数
    ----
    timeout_seconds:
        预算总时长（秒），必须是大于 0 的有限数值；bool 会被拒绝。
    clock:
        可注入的时钟函数，默认 ``time.monotonic``；测试可传假时钟。

    说明
    ----
    - 对象创建时记录起始时间与截止时间；
    - ``remaining()`` 返回剩余秒数（已过期时返回 0.0）；
    - ``expired()`` 判断当前时间是否已达到或超过截止时间；
    - 用于 ``/chat`` 流式总超时控制，不依赖真实 sleep 即可做单元测试。
    """

    def __init__(
        self,
        timeout_seconds: float,
        *,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        normalized = _validate_positive_number(
            timeout_seconds,
            "timeout_seconds",
        )
        self.timeout_seconds = normalized
        self._clock = clock
        self._started_at = clock()
        self._deadline = self._started_at + normalized

    def remaining(self) -> float:
        """返回距离截止时间的剩余秒数；已过期时返回 0.0。"""
        return max(self._deadline - self._clock(), 0.0)

    def expired(self) -> bool:
        """判断预算是否已到期。"""
        return self._clock() >= self._deadline


@dataclass(frozen=True)
class RetryPolicy:
    """流式失败重试策略。

    属性
    ----
    max_retries:
        最大重试次数（不含首次执行），必须是非负整数；默认 0 表示不重试。
    backoff_seconds:
        每次重试前的固定等待秒数，必须是非负有限数值。

    说明
    ----
    - 只有 ``emitted_output=False``（尚未收到任何节点进度）时才允许重试；
    - ``failed_attempt`` 是已失败的尝试序号（首次执行失败为 1），
      当 ``failed_attempt <= max_retries`` 时还可以继续重试；
    - 一旦已经输出过 progress 事件或重试耗尽，应直接返回 error，
      避免重复进度、重复 LLM 调用和 checkpointer 状态混乱。
    """

    max_retries: int = 0
    backoff_seconds: float = 0.0

    def __post_init__(self) -> None:
        if (
            isinstance(self.max_retries, bool)
            or not isinstance(self.max_retries, int)
            or self.max_retries < 0
        ):
            raise ValueError("max_retries 必须是非负整数")
        if (
            isinstance(self.backoff_seconds, bool)
            or not isinstance(self.backoff_seconds, (int, float))
            or not math.isfinite(float(self.backoff_seconds))
            or float(self.backoff_seconds) < 0
        ):
            raise ValueError("backoff_seconds 必须是非负有限数值")

    def should_retry(
        self,
        *,
        failed_attempt: int,
        emitted_output: bool,
    ) -> bool:
        """判断一次失败后是否应继续重试。

        参数
        ----
        failed_attempt:
            已失败的尝试序号（从 1 开始），必须是正整数。
        emitted_output:
            本次请求是否已经输出过任何 progress 事件。

        返回
        ----
        bool
            仅当未输出过进度且失败次数未超过 ``max_retries`` 时返回 True。

        异常
        ----
        ValueError
            ``failed_attempt`` 不是正整数（含 bool）时抛出。
        """
        if (
            isinstance(failed_attempt, bool)
            or not isinstance(failed_attempt, int)
            or failed_attempt <= 0
        ):
            raise ValueError("failed_attempt 必须是正整数")
        return (not emitted_output) and failed_attempt <= self.max_retries

    @property
    def delay_seconds(self) -> float:
        """本次重试前的固定等待秒数。"""
        return float(self.backoff_seconds)


# ---------------------------------------------------------------------------
# 安装
# ---------------------------------------------------------------------------


def install_guard(application: Any, config: Settings) -> None:
    """为 FastAPI 应用安装请求守卫中间件、限流器与异常处理器。

    参数
    ----
    application:
        FastAPI 应用实例（由 ``create_app()`` 创建）。
    config:
        当前生效的 ``Settings`` 配置；用于读取限流开关、请求体上限等。

    说明
    ----
    - 根据 ``api_rate_limit_enabled`` 创建 ``RateLimiter`` 并挂到
      ``application.state.rate_limiter``；关闭时为 None，中间件跳过限流；
    - 中间件只拦截 ``POST /chat``，不影响 ``/health``、``/`` 等路由；
    - 注册 ``GuardError`` 异常处理器；中间件拒绝直接返回统一 JSON 响应。
    """
    if getattr(config, "api_rate_limit_enabled", True):
        limiter: RateLimiter | None = RateLimiter(
            limit=config.api_rate_limit_requests,
            window_seconds=config.api_rate_limit_window_seconds,
        )
    else:
        limiter = None

    application.state.rate_limiter = limiter
    application.add_middleware(ChatGuardMiddleware)
    application.add_exception_handler(GuardError, guard_exception_handler)
