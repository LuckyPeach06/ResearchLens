"""API 请求守卫测试（校验 / 限流 / 超时 / 重试）。

测试目标：
1. 语义校验：question / thread_id 规则与 API 422 拒绝；
2. RateLimiter：滑动窗口、剩余额度、Retry-After、窗口恢复、key 隔离、
   并发安全与参数校验；
3. 中间件：Content-Type 415、请求体大小 413、按 IP 限流 429 + Retry-After、
   关闭限流、替换限流器注入假时钟验证窗口恢复；
4. Deadline / RetryPolicy：假时钟超时预算与重试判定规则；
5. 流式重试集成：仅首个 progress 前重试、已有进度后不重试、关闭重试；
6. 超时兜底仍有效；新配置字段边界校验。

全部使用假图与 TestClient，不访问真实 LLM / Qdrant / DuckDB。
"""

from __future__ import annotations

import asyncio
import json
import os
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from pydantic import ValidationError

from app.api.admin import AdminCreateUserRequest, AdminUpdateUserRequest
from app.api.auth import LoginRequest, RegisterRequest
from app.api.chat import (
    ChatRequest,
    _format_payload_exception,
    build_error_payload,
)
from app.api.guard import (
    Deadline,
    GuardError,
    MAX_QUESTION_LENGTH,
    MAX_THREAD_ID_LENGTH,
    RateLimiter,
    RetryPolicy,
    guard_error_response,
    install_guard,
    redact_sensitive_text,
    validate_question_text,
    validate_thread_id_text,
)
from app.api.sessions import SessionCreateRequest
from app.config import Settings
from app.main import create_app


# ---------------------------------------------------------------------------
# 测试辅助
# ---------------------------------------------------------------------------


class _FakeSnapshot:
    """模拟 LangGraph StateSnapshot（只提供 values 属性）。"""

    def __init__(self, values: dict[str, Any]) -> None:
        self.values = values


class _SuccessGraph:
    """最小成功假图：stream 按序产出 updates，get_state 返回最终状态。"""

    def __init__(
        self,
        *,
        updates: list[dict[str, Any]] | None = None,
        final_state: dict[str, Any] | None = None,
        delay: float = 0.0,
    ) -> None:
        self.updates = (
            list(updates)
            if updates is not None
            else [
                {"router": {"intent": "fact"}},
                {"answer": {"answer": "ok"}},
                {
                    "verify": {
                        "verify_passed": True,
                        "verify_errors": [],
                        "retry_target": "",
                    }
                },
            ]
        )
        self.final_state = (
            dict(final_state)
            if final_state is not None
            else {
                "answer": "ok",
                "citations": [],
                "notices": [],
                "verify_passed": True,
                "retry_count": 0,
                "intent": "fact",
            }
        )
        self.delay = delay
        self.stream_calls: list[dict[str, Any]] = []
        self.state_calls: list[dict[str, Any]] = []

    def _iter_updates(self):
        for item in self.updates:
            if self.delay > 0:
                time.sleep(self.delay)
            yield item

    def stream(
        self,
        payload: dict[str, Any],
        config: dict[str, Any] | None = None,
        *,
        stream_mode: str | None = None,
    ):
        self.stream_calls.append(
            {
                "payload": payload,
                "config": config,
                "stream_mode": stream_mode,
            }
        )
        return self._iter_updates()

    def get_state(self, config: dict[str, Any] | None = None) -> _FakeSnapshot:
        self.state_calls.append({"config": config})
        return _FakeSnapshot(self.final_state)


class _FailOnceGraph(_SuccessGraph):
    """第一次 stream 调用立即抛错，第二次开始成功。"""

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.attempts = 0

    def stream(
        self,
        payload: dict[str, Any],
        config: dict[str, Any] | None = None,
        *,
        stream_mode: str | None = None,
    ):
        self.stream_calls.append(
            {
                "payload": payload,
                "config": config,
                "stream_mode": stream_mode,
            }
        )
        self.attempts += 1
        if self.attempts == 1:
            raise RuntimeError("首次启动失败")
        return self._iter_updates()


class _ProgressThenErrorGraph(_SuccessGraph):
    """先产出一个 progress，再抛错。"""

    def stream(
        self,
        payload: dict[str, Any],
        config: dict[str, Any] | None = None,
        *,
        stream_mode: str | None = None,
    ):
        self.stream_calls.append(
            {
                "payload": payload,
                "config": config,
                "stream_mode": stream_mode,
            }
        )

        def _iter():
            yield {"router": {"intent": "fact"}}
            raise RuntimeError("中途失败")

        return _iter()


def _make_client(
    graph: Any,
    **settings_overrides: Any,
) -> tuple[TestClient, Any, Settings]:
    """用假图与自定义 Settings 创建 TestClient、应用实例与配置。"""
    values: dict[str, Any] = {
        "app_name": "ResearchLens-Test",
        "app_version": "0.1.0",
        "chat_timeout_seconds": 5.0,
        "chat_heartbeat_seconds": 1.0,
    }
    values.update(settings_overrides)
    values.setdefault(
        "app_db_path",
        os.path.join(tempfile.mkdtemp(prefix="rl-guard-"), "app_state.db"),
    )
    config = Settings(_env_file=None, **values)
    application = create_app(config, graph_factory=lambda: graph)
    client = TestClient(application)
    registered = client.post(
        "/auth/register",
        json={"username": "tester", "password": "secret1"},
    )
    assert registered.status_code in (201, 409)
    return client, application, config


def _parse_sse(text: str) -> list[dict[str, Any]]:
    """把 SSE 响应文本解析为事件列表（忽略心跳注释）。"""
    events: list[dict[str, Any]] = []
    for block in text.replace("\r\n", "\n").split("\n\n"):
        if not block.strip() or block.startswith(":"):
            continue
        event_name = "message"
        data_lines: list[str] = []
        for line in block.splitlines():
            if line.startswith("event:"):
                event_name = line.split(":", 1)[1].strip()
            elif line.startswith("data:"):
                data_lines.append(line.split(":", 1)[1].strip())
        raw_data = "\n".join(data_lines)
        events.append(
            {
                "event": event_name,
                "data": json.loads(raw_data) if raw_data else None,
            }
        )
    return events


# ---------------------------------------------------------------------------
# 语义校验
# ---------------------------------------------------------------------------


def test_validate_question_text_rules():
    """question 去空白、拒绝空/超长/非法控制字符，允许常见空白。"""
    assert validate_question_text("  贵州茅台 2024 ROE  ") == "贵州茅台 2024 ROE"
    assert validate_question_text("第一行\n第二行\t列\r结束") == (
        "第一行\n第二行\t列\r结束"
    )
    assert validate_question_text("营收 📈 分析") == "营收 📈 分析"
    assert validate_question_text("问" * MAX_QUESTION_LENGTH) == (
        "问" * MAX_QUESTION_LENGTH
    )

    for bad in [
        "",
        "   ",
        None,
        123,
        "问" * (MAX_QUESTION_LENGTH + 1),
        "含\x00空字节",
        "含\x01控制符",
        "含\x7f DEL",
        "含\u200b零宽空格",
        "含\u202e双向覆盖",
        "含\ufeffBOM",
        "含\ue000私用区字符",
        "含\u0085C1 控制符",
    ]:
        with pytest.raises(ValueError):
            validate_question_text(bad)


def test_request_models_reject_unknown_fields():
    """所有请求模型走字段白名单：未知字段在 Pydantic 校验阶段被拒绝。"""
    with pytest.raises(ValidationError):
        ChatRequest(question="问题", unexpected="x")
    with pytest.raises(ValidationError):
        SessionCreateRequest(title="会话", owner="admin")
    with pytest.raises(ValidationError):
        RegisterRequest(username="alice", password="secret1", is_admin=True)
    with pytest.raises(ValidationError):
        LoginRequest(username="alice", password="secret1", remember=True)
    with pytest.raises(ValidationError):
        AdminCreateUserRequest(
            username="bob", password="secret1", role="superuser"
        )
    with pytest.raises(ValidationError):
        AdminUpdateUserRequest(username="bob", is_admin=True)


def test_redact_sensitive_text_masks_common_secret_forms():
    """错误文本中的 sk 密钥、Bearer、api_key 赋值、JWT 等被脱敏。"""
    fake_sk = "sk-" + "A1b2C3d4E5f6G7h8I9j0K1l2"
    fake_jwt = (
        "eyJhbGciOiJIUzI1NiJ9."
        + "eyJzdWIiOiIxMjM0NTY3ODkwIn0."
        + "SflKxwRJSMeKKF2QT4fwpMeJf36POk6yJV_adQssw5c"
    )
    raw = (
        f"上游失败：key={fake_sk}，Authorization: Bearer {fake_sk}，"
        f"jwt={fake_jwt}，api_key={fake_sk}"
    )

    redacted = redact_sensitive_text(raw)

    assert fake_sk not in redacted
    assert fake_jwt not in redacted
    assert "***" in redacted
    assert redact_sensitive_text("正常错误：超时 10 秒") == "正常错误：超时 10 秒"
    assert redact_sensitive_text(None) == ""  # type: ignore[arg-type]


def test_error_payload_and_log_text_redact_secrets():
    """SSE error payload 与日志错误格式化都不输出疑似密钥。"""
    fake_sk = "sk-" + "Z9y8X7w6V5u4T3s2R1q0P9o8"
    error = RuntimeError(f"LLM 调用失败 api_key={fake_sk}")

    payload = build_error_payload("stream_error", error=error)
    formatted = _format_payload_exception(error)

    assert fake_sk not in payload["message"]
    assert fake_sk not in formatted
    assert "***" in payload["message"]
    assert "***" in formatted


def test_validate_thread_id_text_rules():
    """thread_id 允许字母数字下划线连字符；拒绝空白/斜杠/中文/超长/非字符串。"""
    assert validate_thread_id_text(None) is None
    assert validate_thread_id_text("  abc-123_X  ") == "abc-123_X"
    assert validate_thread_id_text("a" * MAX_THREAD_ID_LENGTH) == (
        "a" * MAX_THREAD_ID_LENGTH
    )

    for bad in [
        "",
        "   ",
        123,
        "bad id",
        "a/b",
        "../etc",
        "中文线程",
        "a" * (MAX_THREAD_ID_LENGTH + 1),
    ]:
        with pytest.raises(ValueError):
            validate_thread_id_text(bad)


def test_chat_request_uses_guard_validation_rules():
    """ChatRequest 复用 guard 规则：合法值通过，非法 thread_id / 控制字符 422。"""
    request = ChatRequest(question="  问题  ", thread_id="  th-1  ")
    assert request.question == "问题"
    assert request.thread_id == "th-1"

    with pytest.raises(ValidationError):
        ChatRequest(question="问题", thread_id="bad id")
    with pytest.raises(ValidationError):
        ChatRequest(question="含\x00空字节")


def test_chat_api_rejects_invalid_semantic_payload():
    """语义非法 thread_id / 控制字符经 API 返回 422，且不会调用图。"""
    graph = _SuccessGraph()
    client, _, _ = _make_client(
        graph,
        api_rate_limit_requests=100,
    )

    response_thread = client.post(
        "/chat",
        json={"question": "合法问题", "thread_id": "bad id!"},
    )
    assert response_thread.status_code == 422

    response_control = client.post(
        "/chat",
        json={"question": "含\x00空字节", "thread_id": "th-1"},
    )
    assert response_control.status_code == 422

    response_invisible = client.post(
        "/chat",
        json={"question": "含\u200b零宽空格", "thread_id": "th-1"},
    )
    assert response_invisible.status_code == 422

    response_extra = client.post(
        "/chat",
        json={"question": "合法问题", "thread_id": "th-1", "is_admin": True},
    )
    assert response_extra.status_code == 422
    assert graph.stream_calls == []


# ---------------------------------------------------------------------------
# 限流器
# ---------------------------------------------------------------------------


def test_rate_limiter_sliding_window_and_retry_after():
    """滑动窗口：额度递减、超限 retry_after 精确、窗口滑过后恢复。"""
    now = {"value": 100.0}
    limiter = RateLimiter(2, 10.0, clock=lambda: now["value"])

    first = limiter.check("ip-1")
    assert first.allowed is True
    assert first.limit == 2
    assert first.remaining == 1
    assert first.retry_after_seconds == 0.0

    second = limiter.check("ip-1")
    assert second.allowed is True
    assert second.remaining == 0

    third = limiter.check("ip-1")
    assert third.allowed is False
    assert third.remaining == 0
    assert third.retry_after_seconds == pytest.approx(10.0)

    now["value"] = 105.0
    fourth = limiter.check("ip-1")
    assert fourth.allowed is False
    assert fourth.retry_after_seconds == pytest.approx(5.0)

    # 100.0 的两个记录在 cutoff=101.0 时过期，窗口恢复
    now["value"] = 111.0
    fifth = limiter.check("ip-1")
    assert fifth.allowed is True
    assert fifth.remaining == 1
    assert fifth.retry_after_seconds == 0.0


def test_rate_limiter_keys_isolated_and_reset():
    """不同 key 互不影响；reset 清空记录。"""
    limiter = RateLimiter(1, 5.0, clock=lambda: 100.0)

    assert limiter.check("ip-1").allowed is True
    assert limiter.check("ip-1").allowed is False
    assert limiter.check("ip-2").allowed is True

    limiter.reset()
    assert limiter.check("ip-1").allowed is True


def test_rate_limiter_empty_key_uses_unknown_bucket():
    """空字符串 / 非字符串 key 归入 unknown 桶。"""
    limiter = RateLimiter(1, 5.0, clock=lambda: 100.0)
    assert limiter.check("").allowed is True
    assert limiter.check("").allowed is False


def test_rate_limiter_thread_safety():
    """多线程并发 check 时允许次数不超过 limit。"""
    limiter = RateLimiter(5, 60.0)

    with ThreadPoolExecutor(max_workers=20) as executor:
        decisions = list(executor.map(lambda _: limiter.check("ip"), range(20)))

    assert sum(1 for item in decisions if item.allowed) == 5
    assert sum(1 for item in decisions if not item.allowed) == 15


@pytest.mark.parametrize(
    "limit,window",
    [
        (0, 10.0),
        (-1, 10.0),
        (True, 10.0),
        (1.5, 10.0),
        (1, 0),
        (1, -1.0),
        (1, True),
        (1, float("nan")),
        (1, float("inf")),
    ],
)
def test_rate_limiter_rejects_invalid_config(limit, window):
    """limit 非正整数或 window 非正有限数时抛 ValueError。"""
    with pytest.raises(ValueError):
        RateLimiter(limit, window)


# ---------------------------------------------------------------------------
# Deadline / RetryPolicy
# ---------------------------------------------------------------------------


def test_deadline_with_fake_clock():
    """Deadline 使用可注入时钟计算剩余预算与过期判断。"""
    now = {"value": 100.0}
    deadline = Deadline(10.0, clock=lambda: now["value"])

    assert deadline.remaining() == pytest.approx(10.0)
    assert deadline.expired() is False

    now["value"] = 104.0
    assert deadline.remaining() == pytest.approx(6.0)
    assert deadline.expired() is False

    now["value"] = 110.0
    assert deadline.expired() is True
    assert deadline.remaining() == 0.0

    now["value"] = 120.0
    assert deadline.remaining() == 0.0


@pytest.mark.parametrize("bad", [0, -1, True, float("nan"), float("inf"), "1"])
def test_deadline_rejects_invalid_timeout(bad):
    """timeout_seconds 非正有限数值 / bool 时抛 ValueError。"""
    with pytest.raises(ValueError):
        Deadline(bad)


def test_retry_policy_rules():
    """仅未输出进度且失败次数未超上限时重试；固定退避。"""
    policy = RetryPolicy(max_retries=1, backoff_seconds=0.5)
    assert policy.delay_seconds == 0.5
    assert policy.should_retry(failed_attempt=1, emitted_output=False) is True
    assert policy.should_retry(failed_attempt=2, emitted_output=False) is False
    assert policy.should_retry(failed_attempt=1, emitted_output=True) is False

    no_retry = RetryPolicy()
    assert no_retry.max_retries == 0
    assert no_retry.should_retry(failed_attempt=1, emitted_output=False) is False


@pytest.mark.parametrize(
    "kwargs",
    [
        {"max_retries": -1},
        {"max_retries": True},
        {"max_retries": 1.5},
        {"backoff_seconds": -1.0},
        {"backoff_seconds": True},
        {"backoff_seconds": float("nan")},
        {"backoff_seconds": float("inf")},
    ],
)
def test_retry_policy_rejects_invalid_config(kwargs):
    """RetryPolicy 非法参数在构造阶段抛出 ValueError。"""
    with pytest.raises(ValueError):
        RetryPolicy(**kwargs)


@pytest.mark.parametrize("bad_attempt", [0, -1, True, 1.5])
def test_retry_policy_rejects_invalid_failed_attempt(bad_attempt):
    """failed_attempt 必须是正整数。"""
    policy = RetryPolicy(max_retries=1)
    with pytest.raises(ValueError):
        policy.should_retry(
            failed_attempt=bad_attempt,
            emitted_output=False,
        )


# ---------------------------------------------------------------------------
# GuardError / 中间件 / 接口集成
# ---------------------------------------------------------------------------


def test_guard_error_response_and_handler():
    """GuardError 响应结构统一，异常处理器可被 FastAPI 使用。"""
    response = guard_error_response(
        GuardError(
            429,
            "rate_limited",
            "请求过于频繁",
            headers={"Retry-After": "3"},
        )
    )
    assert response.status_code == 429
    assert response.headers["retry-after"] == "3"
    assert json.loads(response.body) == {
        "status": "error",
        "code": "rate_limited",
        "message": "请求过于频繁",
    }

    application = FastAPI()
    install_guard(application, Settings(_env_file=None))

    @application.get("/boom")
    def boom() -> None:
        raise GuardError(418, "teapot", "测试守卫错误")

    client = TestClient(application)
    response = client.get("/boom")
    assert response.status_code == 418
    assert response.json() == {
        "status": "error",
        "code": "teapot",
        "message": "测试守卫错误",
    }


def test_guard_rejects_non_json_content_type():
    """Content-Type 非 application/json 返回 415，图不会被调用；/health 不受影响。"""
    graph = _SuccessGraph()
    client, _, _ = _make_client(graph)

    response = client.post(
        "/chat",
        content='{"question": "问题"}',
        headers={"Content-Type": "text/plain"},
    )
    assert response.status_code == 415
    assert response.json() == {
        "status": "error",
        "code": "unsupported_media_type",
        "message": "Content-Type 必须为 application/json",
    }
    assert graph.stream_calls == []

    # 没有 Content-Type 也拒绝
    response_missing = client.post(
        "/chat",
        content='{"question": "问题"}',
    )
    assert response_missing.status_code == 415

    # 其他路由不受守卫影响
    assert client.get("/health").status_code == 200


def test_guard_accepts_json_content_type_with_charset():
    """application/json; charset=utf-8 正常放行。"""
    graph = _SuccessGraph()
    client, _, _ = _make_client(graph)

    response = client.post(
        "/chat",
        content='{"question": "问题"}'.encode("utf-8"),
        headers={"Content-Type": "application/json; charset=utf-8"},
    )
    assert response.status_code == 200
    assert len(graph.stream_calls) == 1


def test_guard_rejects_oversized_request_body():
    """Content-Length 超过 api_max_request_bytes 返回 413，图不会被调用。"""
    graph = _SuccessGraph()
    client, _, _ = _make_client(graph, api_max_request_bytes=64)

    response = client.post(
        "/chat",
        json={"question": "问" * 100},
    )
    assert response.status_code == 413
    body = response.json()
    assert body["status"] == "error"
    assert body["code"] == "request_too_large"
    assert "64" in body["message"]
    assert graph.stream_calls == []


def test_guard_rate_limit_returns_429_with_retry_after():
    """按客户端 IP 滑动窗口限流：超限返回 429 + Retry-After，图不再被调用。"""
    graph = _SuccessGraph()
    client, _, _ = _make_client(
        graph,
        api_rate_limit_requests=2,
        api_rate_limit_window_seconds=60.0,
    )

    assert client.post("/chat", json={"question": "问题一"}).status_code == 200
    assert client.post("/chat", json={"question": "问题二"}).status_code == 200

    limited = client.post("/chat", json={"question": "问题三"})
    assert limited.status_code == 429
    assert limited.json() == {
        "status": "error",
        "code": "rate_limited",
        "message": "请求过于频繁，请稍后重试",
    }
    retry_after = int(limited.headers["retry-after"])
    assert retry_after >= 1
    assert limited.headers["x-ratelimit-limit"] == "2"
    assert len(graph.stream_calls) == 2


def test_guard_rate_limit_can_be_disabled():
    """关闭限流后超过数量仍可成功。"""
    graph = _SuccessGraph()
    client, _, _ = _make_client(
        graph,
        api_rate_limit_enabled=False,
        api_rate_limit_requests=1,
    )

    assert client.post("/chat", json={"question": "一"}).status_code == 200
    assert client.post("/chat", json={"question": "二"}).status_code == 200
    assert len(graph.stream_calls) == 2


def test_guard_rate_limit_window_recovers_with_injected_clock():
    """替换 app.state.rate_limiter（假时钟）可验证窗口滑过后恢复放行。"""
    graph = _SuccessGraph()
    client, application, _ = _make_client(
        graph,
        api_rate_limit_requests=1,
        api_rate_limit_window_seconds=10.0,
    )
    now = {"value": 100.0}
    application.state.rate_limiter = RateLimiter(
        1,
        10.0,
        clock=lambda: now["value"],
    )

    assert client.post("/chat", json={"question": "一"}).status_code == 200
    limited = client.post("/chat", json={"question": "二"})
    assert limited.status_code == 429
    assert int(limited.headers["retry-after"]) == 10

    now["value"] = 111.0
    assert client.post("/chat", json={"question": "三"}).status_code == 200
    assert len(graph.stream_calls) == 2


# ---------------------------------------------------------------------------
# 流式重试与超时
# ---------------------------------------------------------------------------


def test_chat_stream_retries_before_first_progress():
    """首次 progress 前失败会自动重试并成功，start/answer/done 仍只发一次。"""
    graph = _FailOnceGraph()
    client, _, _ = _make_client(
        graph,
        api_max_retries=1,
        api_retry_backoff_seconds=0.01,
    )

    response = client.post("/chat", json={"question": "重试问题"})

    assert response.status_code == 200
    events = _parse_sse(response.text)
    event_names = [item["event"] for item in events]
    assert "error" not in event_names
    assert event_names.count("start") == 1
    assert event_names.count("answer") == 1
    assert event_names.count("done") == 1
    assert event_names[-2:] == ["answer", "done"]
    # 两个 stream 调用：第一次同步抛错、第二次成功
    assert len(graph.stream_calls) == 2
    assert graph.attempts == 2
    progress_nodes = [
        item["data"]["node"]
        for item in events
        if item["event"] == "progress"
    ]
    assert progress_nodes == ["router", "answer", "verify"]


def test_chat_stream_does_not_retry_after_progress_emitted():
    """已经输出 progress 后失败不再自动重跑，直接返回 stream_error。"""
    graph = _ProgressThenErrorGraph()
    client, _, _ = _make_client(
        graph,
        api_max_retries=2,
        api_retry_backoff_seconds=0.01,
    )

    response = client.post("/chat", json={"question": "中途失败"})

    assert response.status_code == 200
    events = _parse_sse(response.text)
    event_names = [item["event"] for item in events]
    assert event_names[0] == "start"
    assert "progress" in event_names
    assert event_names[-1] == "error"
    assert "answer" not in event_names
    assert "done" not in event_names
    error_data = events[-1]["data"]
    assert error_data["code"] == "stream_error"
    assert error_data["message"] == "中途失败"
    assert len(graph.stream_calls) == 1


def test_chat_stream_does_not_retry_when_max_retries_zero():
    """api_max_retries=0 时首次失败直接返回 error。"""
    graph = _FailOnceGraph()
    client, _, _ = _make_client(
        graph,
        api_max_retries=0,
        api_retry_backoff_seconds=0.0,
    )

    response = client.post("/chat", json={"question": "不重试"})

    events = _parse_sse(response.text)
    assert events[0]["event"] == "start"
    assert events[-1]["event"] == "error"
    assert events[-1]["data"]["code"] == "stream_error"
    assert len(graph.stream_calls) == 1


def test_chat_timeout_fallback_still_works_with_guard():
    """守卫接入后 /chat 超时仍返回 error(timeout) 并快速结束响应。"""
    graph = _SuccessGraph(delay=0.3)
    client, _, _ = _make_client(
        graph,
        chat_timeout_seconds=0.05,
        chat_heartbeat_seconds=0.01,
        api_max_retries=0,
    )

    started = time.monotonic()
    response = client.post("/chat", json={"question": "超时"})
    elapsed = time.monotonic() - started

    assert elapsed < 2.0
    assert response.status_code == 200
    events = _parse_sse(response.text)
    event_names = [item["event"] for item in events]
    assert event_names[0] == "start"
    assert event_names[-1] == "error"
    error_data = events[-1]["data"]
    assert error_data["code"] == "timeout"
    assert "超时" in error_data["message"]


# ---------------------------------------------------------------------------
# 配置校验
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "field,value",
    [
        ("api_rate_limit_requests", 0),
        ("api_rate_limit_window_seconds", 0),
        ("api_rate_limit_window_seconds", -1.0),
        ("api_max_request_bytes", 0),
        ("api_max_retries", -1),
        ("api_max_retries", 6),
        ("api_retry_backoff_seconds", -0.1),
    ],
)
def test_guard_settings_validation(field, value):
    """新增守卫配置字段的边界校验。"""
    with pytest.raises(ValidationError):
        Settings(_env_file=None, **{field: value})


def test_guard_settings_defaults():
    """守卫默认配置：限流开启、30 次/60 秒、16KB、1 次重试/0.5s 退避。"""
    parsed = Settings(_env_file=None)
    assert parsed.api_rate_limit_enabled is True
    assert parsed.api_rate_limit_requests == 30
    assert parsed.api_rate_limit_window_seconds == 60.0
    assert parsed.api_max_request_bytes == 16384
    assert parsed.api_max_retries == 1
    assert parsed.api_retry_backoff_seconds == 0.5
