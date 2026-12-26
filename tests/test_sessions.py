"""会话 / thread 管理测试。

测试目标：
1. 会话文本工具：ID 生成、标题校验、自动标题与最近问题预览；
2. SessionStore：创建、续聊、查询、分页、删除、TTL 过期、容量淘汰、
   移除回调与参数校验；
3. checkpointer 清理与消息历史读取；
4. REST 接口：/sessions 创建 / 列表 / 详情 / 删除、统一错误响应、
   过期与容量淘汰联动 checkpointer 清理；
5. /chat 与会话联动：自动注册、续聊刷新、删除后重建；
6. 真实 build_graph 多轮连续、会话隔离与删除后清空历史（假节点，
   不访问外部服务）；
7. 会话配置字段默认值、环境变量读取与边界校验。

全部使用假图与 TestClient，不访问真实 LLM / Qdrant / DuckDB。
"""

from __future__ import annotations

import json
import os
import re
import tempfile
from datetime import datetime
from typing import Any

import pytest
from fastapi.testclient import TestClient
from langchain_core.messages import (
    AIMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)
from pydantic import ValidationError

from app.api.sessions import (
    AUTO_TITLE_LENGTH,
    MAX_LAST_QUESTION_LENGTH,
    MAX_SESSION_TITLE_LENGTH,
    SessionStore,
    delete_thread_state,
    derive_session_title,
    extract_session_messages,
    generate_thread_id,
    normalize_question_preview,
    validate_session_title,
)
from app.config import Settings
from app.main import create_app
from app.storage.app_db import (
    SessionOwnershipError,
    deserialize_graph_state,
    open_app_db,
    serialize_graph_state,
)

THREAD_ID_PATTERN = re.compile(r"^chat-[0-9a-f]{12}$")


# ---------------------------------------------------------------------------
# 测试辅助
# ---------------------------------------------------------------------------


class _FakeClock:
    """可手动推进的假时钟（epoch 秒）。"""

    def __init__(self, start: float = 1_700_000_000.0) -> None:
        self.now = start

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


class _FakeSnapshot:
    """模拟 LangGraph 的 StateSnapshot（只提供 values 属性）。"""

    def __init__(self, values: dict[str, Any]) -> None:
        self.values = values


class _FakeCheckpointer:
    """模拟支持 delete_thread 的 checkpointer。"""

    def __init__(self) -> None:
        self.deleted: list[str] = []

    def delete_thread(self, thread_id: str) -> None:
        self.deleted.append(thread_id)


class _FakeGraph:
    """模拟带 stream / get_state / checkpointer 的图对象。"""

    def __init__(
        self,
        *,
        messages: list[Any] | None = None,
        final_answer: str = "最终答案",
    ) -> None:
        self.checkpointer = _FakeCheckpointer()
        self.messages = list(messages) if messages is not None else []
        self.final_answer = final_answer
        self.stream_calls: list[dict[str, Any]] = []
        self.state_calls: list[dict[str, Any]] = []

    def stream(
        self,
        payload: dict[str, Any],
        config: dict[str, Any] | None = None,
        *,
        stream_mode: str | None = None,
    ):
        """产出一组最小节点更新，保证 /chat 正常结束。"""
        self.stream_calls.append(
            {
                "payload": payload,
                "config": config,
                "stream_mode": stream_mode,
            }
        )
        yield {"router": {"intent": "fact"}}
        yield {"answer": {"answer": self.final_answer}}

    def get_state(
        self,
        config: dict[str, Any] | None = None,
    ) -> _FakeSnapshot:
        """返回包含消息历史与答案字段的最终状态快照。"""
        self.state_calls.append(config)
        return _FakeSnapshot(
            {
                "messages": list(self.messages),
                "answer": self.final_answer,
                "citations": [],
                "notices": [],
                "verify_passed": True,
                "retry_count": 0,
                "intent": "fact",
            }
        )


USER_ID = "u-test"
OTHER_USER_ID = "u-other"


def _seed_test_users(db_path: str) -> None:
    """在 SQLite 中直接写入测试用户（满足 sessions.user_id 外键）。"""
    with open_app_db(db_path) as conn:
        for user_id, username in (
            (USER_ID, "tester"),
            (OTHER_USER_ID, "other"),
        ):
            conn.execute(
                "INSERT OR IGNORE INTO users "
                "(user_id, username, password_hash, created_at) "
                "VALUES (?, ?, ?, ?)",
                (user_id, username, "test-hash", "2023-11-14T22:13:20+00:00"),
            )


def _new_store(**kwargs: Any) -> SessionStore:
    """构造使用独立临时 SQLite 文件的会话存储，并写入测试用户。"""
    db_path = os.path.join(
        tempfile.mkdtemp(prefix="rl-session-store-"),
        "app_state.db",
    )
    store = SessionStore(db_path, **kwargs)
    _seed_test_users(db_path)
    return store


def _register_user(
    client: TestClient,
    username: str = "tester",
    password: str = "secret1",
) -> dict[str, Any]:
    """注册并自动登录测试用户，返回用户信息。"""
    response = client.post(
        "/auth/register",
        json={"username": username, "password": password},
    )
    assert response.status_code == 201
    return response.json()


def _make_client(
    graph: _FakeGraph,
    **settings_overrides: Any,
) -> tuple[TestClient, Any]:
    """用假图与自定义 Settings 创建已登录的 TestClient 与应用实例。"""
    values: dict[str, Any] = {
        "app_name": "ResearchLens-Test",
        "app_version": "0.1.0",
        "chat_timeout_seconds": 5.0,
        "chat_heartbeat_seconds": 1.0,
    }
    values.update(settings_overrides)
    values.setdefault(
        "app_db_path",
        os.path.join(
            tempfile.mkdtemp(prefix="rl-sessions-api-"),
            "app_state.db",
        ),
    )
    config = Settings(_env_file=None, **values)
    application = create_app(config, graph_factory=lambda: graph)
    client = TestClient(application)
    _register_user(client)
    return client, application


def _install_fake_store(
    application: Any,
    graph: _FakeGraph,
    clock: _FakeClock,
    **store_overrides: Any,
) -> SessionStore:
    """替换应用的会话存储为可注入假时钟的 SQLite 实例（同库，保留当前用户）。"""
    store = SessionStore(
        application.state.app_db_path,
        clock=clock,
        on_remove=lambda session_id: delete_thread_state(graph, session_id),
        **store_overrides,
    )
    application.state.session_store = store
    return store


def _parse_sse(text: str) -> list[dict[str, Any]]:
    """把 SSE 响应文本解析为事件字典列表（含 comment 心跳）。"""
    events: list[dict[str, Any]] = []
    normalized = text.replace("\r\n", "\n")
    for block in normalized.split("\n\n"):
        if not block.strip():
            continue
        if block.startswith(":"):
            events.append({"event": "comment", "data": block, "raw": block})
            continue
        event_name = "message"
        data_lines: list[str] = []
        for line in block.splitlines():
            if line.startswith("event:"):
                event_name = line.split(":", 1)[1].strip()
            elif line.startswith("data:"):
                data_lines.append(line.split(":", 1)[1].strip())
        raw_data = "\n".join(data_lines)
        parsed = json.loads(raw_data) if raw_data else None
        events.append({"event": event_name, "data": parsed})
    return events


def _run_chat(
    client: TestClient,
    question: str,
    *,
    thread_id: str | None = None,
) -> tuple[list[dict[str, Any]], str]:
    """发送 /chat 请求并返回（非心跳事件列表, start 事件中的 thread_id）。"""
    payload: dict[str, Any] = {"question": question}
    if thread_id is not None:
        payload["thread_id"] = thread_id
    response = client.post("/chat", json=payload)
    assert response.status_code == 200
    events = [
        item for item in _parse_sse(response.text) if item["event"] != "comment"
    ]
    start = next(item for item in events if item["event"] == "start")
    return events, start["data"]["thread_id"]


# ---------------------------------------------------------------------------
# 会话文本工具
# ---------------------------------------------------------------------------


def test_generate_thread_id_format_and_uniqueness():
    """生成的会话 ID 为 chat- 加 12 位十六进制且短时间不重复。"""
    ids = {generate_thread_id() for _ in range(30)}
    assert len(ids) == 30
    assert all(THREAD_ID_PATTERN.fullmatch(item) for item in ids)


def test_validate_session_title_rules():
    """标题允许 None/空白，去首尾空白并限制长度与控制字符。"""
    assert validate_session_title(None) == ""
    assert validate_session_title("   ") == ""
    assert validate_session_title("  茅台跟踪  ") == "茅台跟踪"
    assert validate_session_title("a\tb\nc") == "a\tb\nc"

    with pytest.raises(ValueError):
        validate_session_title("题" * (MAX_SESSION_TITLE_LENGTH + 1))
    with pytest.raises(ValueError):
        validate_session_title(123)
    with pytest.raises(ValueError):
        validate_session_title("含\x00控制符")
    with pytest.raises(ValueError):
        validate_session_title("含\x07铃铛")


def test_derive_session_title_and_question_preview():
    """自动标题与最近问题预览会折叠空白并按上限截断。"""
    assert derive_session_title("  贵州茅台\n2024   年 ROE  ") == (
        "贵州茅台 2024 年 ROE"
    )
    assert derive_session_title("") == ""
    assert derive_session_title(None) == ""  # type: ignore[arg-type]

    long_question = "问" * (AUTO_TITLE_LENGTH + 10)
    title = derive_session_title(long_question)
    assert len(title) == AUTO_TITLE_LENGTH
    assert title.endswith("...")
    assert title == "问" * (AUTO_TITLE_LENGTH - 3) + "..."
    assert derive_session_title("abcdef", limit=3) == "abc"
    assert derive_session_title("abcdef", limit=0) == ""

    preview_source = "第 一 行\n" + "问" * (MAX_LAST_QUESTION_LENGTH + 20)
    preview = normalize_question_preview(preview_source)
    assert len(preview) == MAX_LAST_QUESTION_LENGTH
    assert preview.endswith("...")
    assert "\n" not in preview
    assert normalize_question_preview("") == ""
    assert normalize_question_preview(None) == ""  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# SessionStore 单元测试（SQLite 持久化 + 用户隔离）
# ---------------------------------------------------------------------------


def test_session_store_create_default_record_and_to_dict():
    """默认创建生成合法 ID、空标题、轮次 0，to_dict 输出 ISO UTC 时间。"""
    clock = _FakeClock(1_700_000_000.0)
    removed: list[str] = []
    store = _new_store(clock=clock, on_remove=removed.append)

    record = store.create(USER_ID)

    assert THREAD_ID_PATTERN.fullmatch(record.session_id)
    assert record.title == ""
    assert record.last_question == ""
    assert record.turn_count == 0
    assert record.created_ts == record.updated_ts == 1_700_000_000.0
    assert record.to_dict() == {
        "session_id": record.session_id,
        "thread_id": record.session_id,
        "title": "",
        "created_at": "2023-11-14T22:13:20+00:00",
        "updated_at": "2023-11-14T22:13:20+00:00",
        "last_question": "",
        "turn_count": 0,
    }
    assert store.count(USER_ID) == 1
    assert removed == []


def test_session_store_create_explicit_id_and_validation():
    """显式 ID 创建可用，重复 ID 与非法标题 / ID 抛出 ValueError。"""
    store = _new_store(clock=_FakeClock())

    record = store.create(
        USER_ID,
        title="  茅台跟踪  ",
        session_id="th-explicit",
    )
    assert record.session_id == "th-explicit"
    assert record.title == "茅台跟踪"

    with pytest.raises(ValueError, match="会话已存在"):
        store.create(USER_ID, session_id="th-explicit")
    with pytest.raises(ValueError):
        store.create(USER_ID, session_id="bad id")
    with pytest.raises(ValueError):
        store.create(USER_ID, title="题" * (MAX_SESSION_TITLE_LENGTH + 1))
    with pytest.raises(ValueError):
        store.create(USER_ID, title="坏\x00标题")


def test_session_store_user_isolation():
    """不同用户的会话互相不可见、不可续聊、不可删除。"""
    removed: list[str] = []
    store = _new_store(clock=_FakeClock(), on_remove=removed.append)
    record = store.create(USER_ID, session_id="th-private", title="私有")

    assert store.get(USER_ID, "th-private") is not None
    assert store.get(OTHER_USER_ID, "th-private") is None
    assert store.list(OTHER_USER_ID) == ([], 0)
    assert store.delete(OTHER_USER_ID, "th-private") is False
    assert store.count(OTHER_USER_ID) == 0
    assert removed == []

    with pytest.raises(SessionOwnershipError):
        store.ensure(OTHER_USER_ID, "th-private", question="越权")
    assert store.get(USER_ID, "th-private").title == "私有"

    assert store.delete(USER_ID, "th-private") is True
    assert removed == ["th-private"]
    assert store.count(USER_ID) == 0


def test_session_store_create_explicit_expired_id_recreates():
    """指定 ID 恰好过期时先清理旧会话再以同一 ID 创建新会话。"""
    clock = _FakeClock(1000.0)
    removed: list[str] = []
    store = _new_store(ttl_seconds=10.0, clock=clock, on_remove=removed.append)

    store.create(USER_ID, session_id="th-exp")
    clock.advance(10.0)
    recreated = store.create(USER_ID, session_id="th-exp")

    assert removed == ["th-exp"]
    assert recreated.session_id == "th-exp"
    assert recreated.created_ts == 1010.0
    assert recreated.turn_count == 0
    assert store.count(USER_ID) == 1


def test_session_store_ensure_creates_and_updates():
    """ensure 新建会话并生成标题；续聊刷新时间、轮次与最近问题。"""
    clock = _FakeClock(1000.0)
    removed: list[str] = []
    store = _new_store(clock=clock, on_remove=removed.append)

    record, created = store.ensure(
        USER_ID,
        "th-1",
        question="  贵州茅台 2024\n年 ROE 是多少？  ",
    )
    assert created is True
    assert record.session_id == "th-1"
    assert record.title == "贵州茅台 2024 年 ROE 是多少？"
    assert record.last_question == "贵州茅台 2024 年 ROE 是多少？"
    assert record.turn_count == 1
    assert record.created_ts == record.updated_ts == 1000.0

    clock.advance(5.0)
    updated, created = store.ensure(USER_ID, "th-1", question="那 2023 年呢？")
    assert created is False
    assert updated.turn_count == 2
    assert updated.created_ts == 1000.0
    assert updated.updated_ts == 1005.0
    assert updated.title == "贵州茅台 2024 年 ROE 是多少？"
    assert updated.last_question == "那 2023 年呢？"

    clock.advance(5.0)
    third, created = store.ensure(USER_ID, "th-1")
    assert created is False
    assert third.turn_count == 3
    assert third.updated_ts == 1010.0
    assert third.last_question == "那 2023 年呢？"
    assert third.title == "贵州茅台 2024 年 ROE 是多少？"
    assert removed == []

    with pytest.raises(ValueError):
        store.ensure(USER_ID, "bad id", question="x")
    with pytest.raises(ValueError):
        store.ensure(USER_ID, None, question="x")  # type: ignore[arg-type]


def test_session_store_ensure_fills_empty_title_only_once():
    """显式创建的空标题会由首次问题补全，已有标题不被后续问题覆盖。"""
    store = _new_store(clock=_FakeClock(1000.0))

    created_record = store.create(USER_ID, session_id="s1")
    assert created_record.title == ""

    record, created = store.ensure(USER_ID, "s1", question="第一问")
    assert created is False
    assert record.title == "第一问"
    assert record.turn_count == 1
    assert record.last_question == "第一问"

    updated, created = store.ensure(USER_ID, "s1", question="第二问")
    assert created is False
    assert updated.title == "第一问"
    assert updated.last_question == "第二问"
    assert updated.turn_count == 2


def test_session_store_get_and_delete():
    """查询不存在返回 None；删除触发回调且重复删除返回 False。"""
    removed: list[str] = []
    store = _new_store(clock=_FakeClock(), on_remove=removed.append)
    store.create(USER_ID, session_id="s1")
    store.create(USER_ID, session_id="s2")

    assert store.get(USER_ID, "s1") is not None
    assert store.get(USER_ID, "missing") is None
    assert store.delete(USER_ID, "s1") is True
    assert removed == ["s1"]
    assert store.delete(USER_ID, "s1") is False
    assert store.get(USER_ID, "s1") is None
    assert removed == ["s1"]
    assert store.count(USER_ID) == 1


def test_session_store_delete_expired_returns_false_and_cleans():
    """删除已过期会话返回 False，但仍触发回调清理 checkpointer。"""
    clock = _FakeClock(1000.0)
    removed: list[str] = []
    store = _new_store(ttl_seconds=10.0, clock=clock, on_remove=removed.append)
    store.create(USER_ID, session_id="s1")

    clock.advance(10.0)
    assert store.delete(USER_ID, "s1") is False
    assert removed == ["s1"]
    assert store.count(USER_ID) == 0


def test_session_store_ttl_expiry_and_recreate():
    """空闲达到 TTL 后会话消失；同 ID 的 ensure 会创建全新会话。"""
    clock = _FakeClock(1000.0)
    removed: list[str] = []
    store = _new_store(ttl_seconds=10.0, clock=clock, on_remove=removed.append)

    first, created = store.ensure(USER_ID, "s1", question="旧问题")
    assert created is True and first.turn_count == 1

    clock.advance(9.0)
    assert store.get(USER_ID, "s1") is not None

    clock.advance(1.0)
    assert store.get(USER_ID, "s1") is None
    assert removed == ["s1"]
    assert store.list(USER_ID) == ([], 0)

    recreated, created = store.ensure(USER_ID, "s1", question="重建问题")
    assert created is True
    assert recreated.turn_count == 1
    assert recreated.title == "重建问题"
    assert recreated.created_ts == 1010.0
    assert removed == ["s1"]


def test_session_store_purge_expired_and_count():
    """purge_expired 只清理过期会话；count 读取前也会顺带清理。"""
    clock = _FakeClock(1000.0)
    removed: list[str] = []
    store = _new_store(ttl_seconds=10.0, clock=clock, on_remove=removed.append)

    store.create(USER_ID, session_id="s1")
    clock.advance(5.0)
    store.create(USER_ID, session_id="s2")

    clock.advance(5.0)
    assert store.purge_expired() == 1
    assert removed == ["s1"]
    assert store.count(USER_ID) == 1

    clock.advance(5.0)
    assert store.count(USER_ID) == 0
    assert removed == ["s1", "s2"]


def test_session_store_list_ordering_and_pagination():
    """列表按最近活跃倒序、时间相同按 ID 升序；分页与参数校验正确。"""
    clock = _FakeClock(1000.0)
    store = _new_store(clock=clock)
    store.create(USER_ID, session_id="s1")
    clock.advance(1.0)
    store.create(USER_ID, session_id="s2")
    clock.advance(1.0)
    store.create(USER_ID, session_id="s3")
    store.create(OTHER_USER_ID, session_id="other")

    records, total = store.list(USER_ID)
    assert total == 3
    assert [record.session_id for record in records] == ["s3", "s2", "s1"]

    page, total = store.list(USER_ID, limit=2)
    assert total == 3
    assert [record.session_id for record in page] == ["s3", "s2"]

    page, total = store.list(USER_ID, limit=2, offset=2)
    assert total == 3
    assert [record.session_id for record in page] == ["s1"]

    page, total = store.list(USER_ID, limit=2, offset=10)
    assert total == 3
    assert page == []

    with pytest.raises(ValueError):
        store.list(USER_ID, limit=0)
    with pytest.raises(ValueError):
        store.list(USER_ID, limit=-1)
    with pytest.raises(ValueError):
        store.list(USER_ID, limit=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        store.list(USER_ID, offset=-1)

    tie_store = _new_store(clock=_FakeClock(2000.0))
    tie_store.create(USER_ID, session_id="b")
    tie_store.create(USER_ID, session_id="a")
    tie_records, tie_total = tie_store.list(USER_ID)
    assert tie_total == 2
    assert [record.session_id for record in tie_records] == ["a", "b"]


def test_session_store_capacity_eviction():
    """达到 max_sessions 时只淘汰当前用户的最旧会话。"""
    clock = _FakeClock(1000.0)
    removed: list[str] = []
    store = _new_store(
        max_sessions=2,
        clock=clock,
        on_remove=removed.append,
    )
    store.create(OTHER_USER_ID, session_id="other")

    store.create(USER_ID, session_id="s1")
    clock.advance(1.0)
    store.create(USER_ID, session_id="s2")
    clock.advance(1.0)
    store.ensure(USER_ID, "s1", question="刷新")
    clock.advance(1.0)
    store.create(USER_ID, session_id="s3")

    assert removed == ["s2"]
    assert store.count(USER_ID) == 2
    assert store.get(USER_ID, "s2") is None
    assert store.get(OTHER_USER_ID, "other") is not None
    assert [record.session_id for record in store.list(USER_ID)[0]] == ["s3", "s1"]

    clock.advance(1.0)
    created, is_new = store.ensure(USER_ID, "s4", question="新会话")
    assert is_new is True
    assert created.session_id == "s4"
    assert removed == ["s2", "s1"]
    assert [record.session_id for record in store.list(USER_ID)[0]] == ["s4", "s3"]


def test_session_store_callback_failure_is_isolated(caplog):
    """移除回调抛异常只记 warning，不影响会话操作结果。"""

    def broken_callback(session_id: str) -> None:
        raise RuntimeError("回调炸了")

    store = _new_store(clock=_FakeClock(), on_remove=broken_callback)
    store.create(USER_ID, session_id="s1")

    with caplog.at_level("WARNING", logger="app.storage.app_db"):
        assert store.delete(USER_ID, "s1") is True

    assert "会话移除回调执行失败" in caplog.text
    assert store.count(USER_ID) == 0


def test_session_store_rejects_invalid_constructor_arguments(tmp_path):
    """ttl_seconds / max_sessions 非法时构造抛 ValueError。"""
    db_path = tmp_path / "app_state.db"
    for bad_ttl in (0, -1, float("nan"), float("inf"), True, "10"):
        with pytest.raises(ValueError):
            SessionStore(db_path, ttl_seconds=bad_ttl)  # type: ignore[arg-type]
    for bad_max in (0, -1, 1.5, True):
        with pytest.raises(ValueError):
            SessionStore(db_path, max_sessions=bad_max)  # type: ignore[arg-type]


def test_session_store_state_persistence_and_reload(tmp_path):
    """state_json 持久化消息与上下文；新建 store（模拟重启）仍能读取。"""
    db_path = str(tmp_path / "app_state.db")
    store = SessionStore(db_path, clock=_FakeClock(1000.0))
    _seed_test_users(db_path)
    store.ensure(USER_ID, "th-state", question="第一问")
    state = {
        "messages": [
            HumanMessage(content="第一问", id="msg-1"),
            AIMessage(content="回答一", id="msg-2"),
            SystemMessage(content="忽略的非对话消息"),
        ],
        "memory_summary": "摘要",
        "code": "601088",
        "codes": ["601088", "600900"],
        "time_scope": {"mode": "explicit", "years": [2025]},
        "answer": "本轮临时字段不应保存",
    }

    store.save_state("th-state", state)

    reloaded_store = SessionStore(db_path, clock=_FakeClock(1000.0))
    saved = reloaded_store.load_state("th-state")
    assert [m["role"] for m in saved["messages"]] == ["user", "assistant"]
    assert [m["content"] for m in saved["messages"]] == ["第一问", "回答一"]
    assert saved["messages"][0]["id"] == "msg-1"
    assert saved["memory_summary"] == "摘要"
    assert saved["code"] == "601088"
    assert saved["codes"] == ["601088", "600900"]
    assert saved["time_scope"] == {"mode": "explicit", "years": [2025]}
    assert "answer" not in saved
    assert reloaded_store.has_state("th-state") is True

    restored = deserialize_graph_state(saved)
    assert [type(m).__name__ for m in restored["messages"]] == [
        "HumanMessage",
        "AIMessage",
    ]
    assert restored["messages"][0].id == "msg-1"
    assert restored["memory_summary"] == "摘要"
    assert restored["code"] == "601088"
    assert restored["codes"] == ["601088", "600900"]
    assert restored["time_scope"] == {"mode": "explicit", "years": [2025]}

    assert reloaded_store.load_state("missing") == {}
    assert serialize_graph_state(state)["messages"][0]["role"] == "user"


def test_save_state_persists_turn_meta_and_keeps_history(tmp_path):
    """每轮回答的引用/意图/校验元信息挂到最后一条助手消息并在多轮保存中保留。"""
    from app.storage.app_db import extract_messages_from_saved_state

    db_path = str(tmp_path / "app_state.db")
    store = SessionStore(db_path, clock=_FakeClock(1000.0))
    _seed_test_users(db_path)
    store.ensure(USER_ID, "th-meta", question="对比 ROE")

    citation_a = {
        "doc_id": "1225064293",
        "code": "601088",
        "company_name": "中国神华",
        "report_year": 2025,
        "page": 33,
    }
    citation_b = {
        "doc_id": "1225262036",
        "code": "600900",
        "company_name": "长江电力",
        "report_year": 2025,
        "page": 215,
    }
    turn1 = {
        "messages": [
            HumanMessage(content="第一问", id="m1"),
            AIMessage(content="第一答", id="m2"),
        ],
        "answer": "第一答",
        "citations": [citation_a],
        "intent": "fact",
        "verify_passed": True,
        "retry_count": 0,
    }
    store.save_state("th-meta", turn1)
    saved = store.load_state("th-meta")
    assert saved["messages"][0].get("meta") is None
    meta1 = saved["messages"][1]["meta"]
    assert meta1["citations"] == [citation_a]
    assert meta1["intent"] == "fact"
    assert meta1["verify_passed"] is True
    assert meta1["retry_count"] == 0

    # 第二轮：第一条助手消息的 meta 保留，新助手消息挂第二轮 meta。
    turn2 = {
        "messages": [
            HumanMessage(content="第一问", id="m1"),
            AIMessage(content="第一答", id="m2"),
            HumanMessage(content="第二问", id="m3"),
            AIMessage(content="第二答", id="m4"),
        ],
        "answer": "第二答",
        "citations": [citation_a, citation_b],
        "intent": "compare",
        "verify_passed": False,
        "retry_count": 1,
    }
    store.save_state("th-meta", turn2)
    saved = store.load_state("th-meta")
    assert saved["messages"][1]["meta"]["citations"] == [citation_a]
    assert saved["messages"][1]["meta"]["intent"] == "fact"
    meta2 = saved["messages"][3]["meta"]
    assert meta2["citations"] == [citation_a, citation_b]
    assert meta2["intent"] == "compare"
    assert meta2["verify_passed"] is False
    assert meta2["retry_count"] == 1

    # 失败轮次（没有新答案）不覆盖已有助手消息的 meta。
    failed_state = dict(turn2)
    failed_state["answer"] = ""
    failed_state["citations"] = []
    store.save_state("th-meta", failed_state)
    saved = store.load_state("th-meta")
    assert saved["messages"][3]["meta"]["citations"] == [citation_a, citation_b]

    extracted = extract_messages_from_saved_state(saved)
    assert [item["role"] for item in extracted] == [
        "user",
        "assistant",
        "user",
        "assistant",
    ]
    assert extracted[1]["citations"] == [citation_a]
    assert extracted[3]["citations"] == [citation_a, citation_b]
    assert extracted[3]["intent"] == "compare"


def test_extract_messages_recovers_citations_from_answer_text():
    """升级前没有 meta 的老会话可从答案正文参考引用段恢复 citations。"""
    from app.storage.app_db import extract_messages_from_saved_state

    content = (
        "长江电力更高。\n\n"
        "**参考引用**\n"
        "[1] 中国神华《2025年年度报告》第 33 页（doc_id: 1225064293）\n"
        "[2] 长江电力《2025年年度报告》第 215 页（doc_id: 1225262036）\n\n"
        "---\n"
        "免责声明：仅供参考。"
    )
    state = {
        "messages": [
            {"role": "user", "content": "谁更高？"},
            {"role": "assistant", "content": content, "id": "old-a1"},
            {
                "role": "assistant",
                "content": "**参考引用**\n[1] 只有一条（doc_id: 1225064293）",
            },
            {"role": "assistant", "content": "你好，我是研镜。"},
        ]
    }
    extracted = extract_messages_from_saved_state(state)
    assert extracted[0] == {"role": "user", "content": "谁更高？"}
    assert extracted[1]["citations"] == [
        {
            "doc_id": "1225064293",
            "company_name": "中国神华",
            "report_year": 2025,
            "page": 33,
        },
        {
            "doc_id": "1225262036",
            "company_name": "长江电力",
            "report_year": 2025,
            "page": 215,
        },
    ]
    # 格式不完整或没有参考引用段的文本不恢复引用。
    assert "citations" not in extracted[2]
    assert "citations" not in extracted[3]


def test_session_detail_api_returns_saved_citations():
    """GET /sessions/{id} 返回历史助手消息保存的引用元信息。"""
    graph = _FakeGraph()
    client, application = _make_client(graph)
    session_id = client.post("/sessions").json()["session_id"]
    citation = {
        "doc_id": "1225064293",
        "company_name": "中国神华",
        "report_year": 2025,
        "page": 33,
    }
    application.state.session_store.save_state(
        session_id,
        {
            "messages": [
                HumanMessage(content="ROE 多少？", id="h1"),
                AIMessage(content="ROE 为 10.32%。", id="a1"),
            ],
            "answer": "ROE 为 10.32%。",
            "citations": [citation],
            "intent": "fact",
            "verify_passed": True,
            "retry_count": 0,
        },
    )

    data = client.get(f"/sessions/{session_id}").json()
    assert data["messages"][0] == {"role": "user", "content": "ROE 多少？"}
    assistant = data["messages"][1]
    assert assistant["content"] == "ROE 为 10.32%。"
    assert assistant["citations"] == [citation]
    assert assistant["intent"] == "fact"
    assert assistant["verify_passed"] is True
    assert assistant["retry_count"] == 0


# ---------------------------------------------------------------------------
# checkpointer 清理与消息历史读取
# ---------------------------------------------------------------------------


def test_delete_thread_state_calls_checkpointer_and_handles_errors(caplog):
    """有 checkpointer 时调用 delete_thread；缺失或异常返回 False。"""

    class Graph:
        def __init__(self, checkpointer: Any) -> None:
            self.checkpointer = checkpointer

    checkpointer = _FakeCheckpointer()
    assert delete_thread_state(Graph(checkpointer), "th-1") is True
    assert checkpointer.deleted == ["th-1"]

    assert delete_thread_state(object(), "th-1") is False

    class BrokenCheckpointer:
        def delete_thread(self, thread_id: str) -> None:
            raise RuntimeError("清理失败")

    with caplog.at_level("WARNING", logger="app.api.sessions"):
        assert delete_thread_state(Graph(BrokenCheckpointer()), "th-2") is False
    assert "清理 checkpointer 会话状态失败" in caplog.text


def test_extract_session_messages_converts_messages():
    """消息角色映射与文本块拼接符合接口约定。"""

    class Graph:
        def __init__(self, values: Any) -> None:
            self.values = values
            self.calls: list[Any] = []

        def get_state(self, config: Any) -> _FakeSnapshot:
            self.calls.append(config)
            return _FakeSnapshot(self.values)

    graph = Graph(
        {
            "messages": [
                HumanMessage(content="茅台 ROE？"),
                AIMessage(
                    content=[
                        {"type": "text", "text": "第一段"},
                        "纯文本",
                        {"type": "text", "text": "第二段"},
                    ]
                ),
                SystemMessage(content="系统提示"),
                ToolMessage(content="工具结果", tool_call_id="call-1"),
                {"role": "user", "content": "字典消息"},
                {"type": "custom", "content": {"text": "字典文本"}},
            ]
        }
    )

    messages = extract_session_messages(graph, "th-1")

    assert graph.calls == [{"configurable": {"thread_id": "th-1"}}]
    assert messages == [
        {"role": "user", "content": "茅台 ROE？"},
        {"role": "assistant", "content": "第一段\n纯文本\n第二段"},
        {"role": "system", "content": "系统提示"},
        {"role": "tool", "content": "工具结果"},
        {"role": "user", "content": "字典消息"},
        {"role": "other", "content": "字典文本"},
    ]


def test_extract_session_messages_handles_missing_and_errors(caplog):
    """缺少 get_state、读取异常或状态结构异常时降级为空列表。"""
    assert extract_session_messages(object(), "th-1") == []

    class BrokenGraph:
        def get_state(self, config: Any) -> Any:
            raise RuntimeError("读取失败")

    with caplog.at_level("WARNING", logger="app.api.sessions"):
        assert extract_session_messages(BrokenGraph(), "th-1") == []
    assert "读取会话消息历史失败" in caplog.text

    class OddMessagesGraph:
        def get_state(self, config: Any) -> _FakeSnapshot:
            return _FakeSnapshot({"messages": "not-a-list"})

    assert extract_session_messages(OddMessagesGraph(), "th-1") == []

    class NonMappingGraph:
        def get_state(self, config: Any) -> Any:
            return "plain"

    assert extract_session_messages(NonMappingGraph(), "th-1") == []

    class PlainDictGraph:
        def get_state(self, config: Any) -> dict[str, Any]:
            return {"messages": [HumanMessage(content="直接字典状态")]}

    assert extract_session_messages(PlainDictGraph(), "th-1") == [
        {"role": "user", "content": "直接字典状态"}
    ]


# ---------------------------------------------------------------------------
# REST 接口
# ---------------------------------------------------------------------------


def test_sessions_routes_registered_in_openapi():
    """会话管理路由出现在 OpenAPI paths 中。"""
    client, application = _make_client(_FakeGraph())
    paths = application.openapi()["paths"]
    assert set(paths["/sessions"]) >= {"post", "get"}
    assert set(paths["/sessions/{session_id}"]) >= {"get", "delete"}
    assert "/chat" in paths
    assert "/health" in paths


def test_create_session_endpoint_with_and_without_title():
    """POST /sessions 支持无 body、带标题与空对象，非法标题返回 422。"""
    graph = _FakeGraph()
    client, _ = _make_client(graph)

    response = client.post("/sessions")
    assert response.status_code == 201
    data = response.json()
    assert set(data) == {
        "session_id",
        "thread_id",
        "title",
        "created_at",
        "updated_at",
        "last_question",
        "turn_count",
    }
    assert THREAD_ID_PATTERN.fullmatch(data["session_id"])
    assert data["thread_id"] == data["session_id"]
    assert data["title"] == ""
    assert data["last_question"] == ""
    assert data["turn_count"] == 0
    assert data["created_at"] == data["updated_at"]
    assert datetime.fromisoformat(data["created_at"]).tzinfo is not None

    titled = client.post("/sessions", json={"title": "  茅台跟踪  "})
    assert titled.status_code == 201
    assert titled.json()["title"] == "茅台跟踪"

    empty_body = client.post("/sessions", json={})
    assert empty_body.status_code == 201
    assert empty_body.json()["title"] == ""

    for bad_payload in (
        {"title": "题" * (MAX_SESSION_TITLE_LENGTH + 1)},
        {"title": 123},
        {"title": "含\x00控制符"},
    ):
        bad = client.post("/sessions", json=bad_payload)
        assert bad.status_code == 422
    assert graph.stream_calls == []


def test_list_sessions_endpoint_order_and_pagination():
    """GET /sessions 按最近活跃倒序，支持分页并校验查询参数。"""
    graph = _FakeGraph()
    client, application = _make_client(graph)
    clock = _FakeClock(1_700_000_000.0)
    _install_fake_store(application, graph, clock)

    first_id = client.post("/sessions").json()["session_id"]
    clock.advance(10.0)
    second_id = client.post("/sessions").json()["session_id"]
    clock.advance(10.0)
    third_id = client.post("/sessions").json()["session_id"]

    listed = client.get("/sessions").json()
    assert listed["total"] == 3
    assert [item["session_id"] for item in listed["sessions"]] == [
        third_id,
        second_id,
        first_id,
    ]
    assert listed["sessions"][0]["updated_at"] == "2023-11-14T22:13:40+00:00"

    page = client.get("/sessions", params={"limit": 2, "offset": 1}).json()
    assert page["total"] == 3
    assert [item["session_id"] for item in page["sessions"]] == [
        second_id,
        first_id,
    ]

    for params in ({"limit": 0}, {"limit": 101}, {"offset": -1}):
        assert client.get("/sessions", params=params).status_code == 422


def test_get_session_detail_returns_messages():
    """GET /sessions/{id} 返回元数据与从 checkpointer 读取的消息历史。"""
    graph = _FakeGraph(
        messages=[
            HumanMessage(content="茅台 ROE？"),
            AIMessage(
                content=[
                    {"type": "text", "text": "第一部分"},
                    {"type": "text", "text": "第二部分"},
                ]
            ),
            SystemMessage(content="系统提示"),
        ]
    )
    client, _ = _make_client(graph)

    session_id = client.post("/sessions").json()["session_id"]
    response = client.get(f"/sessions/{session_id}")

    assert response.status_code == 200
    data = response.json()
    assert data["session_id"] == session_id
    assert data["thread_id"] == session_id
    assert data["messages"] == [
        {"role": "user", "content": "茅台 ROE？"},
        {"role": "assistant", "content": "第一部分\n第二部分"},
        {"role": "system", "content": "系统提示"},
    ]
    assert graph.state_calls == [{"configurable": {"thread_id": session_id}}]


def test_get_and_delete_unknown_session_return_404():
    """未知会话查询与删除返回 404 统一 JSON；非法路径 ID 返回 422。"""
    client, _ = _make_client(_FakeGraph())

    for method in ("get", "delete"):
        response = getattr(client, method)("/sessions/chat-missing")
        assert response.status_code == 404
        assert response.json() == {
            "status": "error",
            "code": "session_not_found",
            "message": "会话不存在或已过期",
        }

    assert client.get("/sessions/bad$id").status_code == 422
    assert client.delete("/sessions/bad$id").status_code == 422


def test_delete_session_cleans_checkpointer_and_returns_404_after():
    """DELETE 删除会话并调用 checkpointer.delete_thread，之后查询返回 404。"""
    graph = _FakeGraph()
    client, _ = _make_client(graph)

    session_id = client.post("/sessions").json()["session_id"]
    deleted = client.delete(f"/sessions/{session_id}")

    assert deleted.status_code == 200
    assert deleted.json() == {
        "status": "deleted",
        "session_id": session_id,
    }
    assert graph.checkpointer.deleted == [session_id]

    assert client.get(f"/sessions/{session_id}").status_code == 404
    assert client.delete(f"/sessions/{session_id}").status_code == 404
    assert graph.checkpointer.deleted == [session_id]


def test_expired_session_returns_404_and_is_cleaned():
    """会话空闲超过 TTL 后详情返回 404、列表清空并触发 checkpointer 清理。"""
    graph = _FakeGraph()
    client, application = _make_client(graph)
    clock = _FakeClock()
    _install_fake_store(application, graph, clock, ttl_seconds=10.0)

    session_id = client.post("/sessions").json()["session_id"]
    assert client.get(f"/sessions/{session_id}").status_code == 200

    clock.advance(10.0)
    expired = client.get(f"/sessions/{session_id}")
    assert expired.status_code == 404
    assert expired.json()["code"] == "session_not_found"
    assert graph.checkpointer.deleted == [session_id]
    assert client.get("/sessions").json() == {"sessions": [], "total": 0}


def test_create_app_applies_session_config_limits():
    """create_app 把 SessionStore 装上应用并按配置容量上限淘汰旧会话。"""
    graph = _FakeGraph()
    client, application = _make_client(graph, session_max_sessions=1)

    first_id = client.post("/sessions").json()["session_id"]
    second_id = client.post("/sessions").json()["session_id"]

    assert first_id != second_id
    assert graph.checkpointer.deleted == [first_id]
    listed = client.get("/sessions").json()
    assert listed["total"] == 1
    assert listed["sessions"][0]["session_id"] == second_id


# ---------------------------------------------------------------------------
# /chat 与会话联动
# ---------------------------------------------------------------------------


def test_chat_auto_creates_and_updates_session():
    """不带 thread_id 的 /chat 自动创建会话；续聊刷新轮次、保留标题。"""
    graph = _FakeGraph()
    client, _ = _make_client(graph)

    events, thread_id = _run_chat(
        client,
        "  贵州茅台 2024 年 ROE 是多少？  ",
    )
    start = next(item for item in events if item["event"] == "start")
    assert start["data"] == {"thread_id": thread_id}
    assert THREAD_ID_PATTERN.fullmatch(thread_id)

    listed = client.get("/sessions").json()
    assert listed["total"] == 1
    session = listed["sessions"][0]
    assert session["session_id"] == session["thread_id"] == thread_id
    assert session["title"] == "贵州茅台 2024 年 ROE 是多少？"
    assert session["last_question"] == "贵州茅台 2024 年 ROE 是多少？"
    assert session["turn_count"] == 1

    _, second_thread_id = _run_chat(
        client,
        "那 2023 年呢？",
        thread_id=thread_id,
    )
    assert second_thread_id == thread_id

    detail = client.get(f"/sessions/{thread_id}").json()
    assert detail["turn_count"] == 2
    assert detail["title"] == "贵州茅台 2024 年 ROE 是多少？"
    assert detail["last_question"] == "那 2023 年呢？"
    assert client.get("/sessions").json()["total"] == 1

    _, explicit_thread_id = _run_chat(
        client,
        "新会话的问题",
        thread_id="th-new-explicit",
    )
    assert explicit_thread_id == "th-new-explicit"
    assert client.get("/sessions").json()["total"] == 2
    explicit = client.get("/sessions/th-new-explicit").json()
    assert explicit["title"] == "新会话的问题"
    assert explicit["turn_count"] == 1


def test_chat_with_deleted_session_recreates_fresh():
    """删除会话后同一 thread_id 再发 /chat 会重建全新会话。"""
    graph = _FakeGraph()
    client, _ = _make_client(graph)

    session_id = client.post("/sessions", json={"title": "旧会话"}).json()[
        "session_id"
    ]
    _run_chat(client, "旧问题", thread_id=session_id)
    assert client.get(f"/sessions/{session_id}").json()["turn_count"] == 1

    assert client.delete(f"/sessions/{session_id}").status_code == 200
    assert graph.checkpointer.deleted == [session_id]

    _, thread_id = _run_chat(client, "重新开始", thread_id=session_id)
    assert thread_id == session_id
    detail = client.get(f"/sessions/{session_id}").json()
    assert detail["title"] == "重新开始"
    assert detail["last_question"] == "重新开始"
    assert detail["turn_count"] == 1
    assert graph.checkpointer.deleted == [session_id]


def test_chat_new_session_evicts_oldest_when_capacity_full():
    """容量已满时 /chat 创建新会话会淘汰最久未活跃会话并清理其状态。"""
    graph = _FakeGraph()
    client, application = _make_client(graph)
    clock = _FakeClock()
    _install_fake_store(application, graph, clock, max_sessions=2)

    first_id = client.post("/sessions").json()["session_id"]
    clock.advance(1.0)
    second_id = client.post("/sessions").json()["session_id"]
    clock.advance(1.0)

    _, thread_id = _run_chat(client, "第三会话的问题")
    assert thread_id not in (first_id, second_id)
    assert graph.checkpointer.deleted == [first_id]

    listed = client.get("/sessions").json()
    assert listed["total"] == 2
    assert {item["session_id"] for item in listed["sessions"]} == {
        second_id,
        thread_id,
    }


# ---------------------------------------------------------------------------
# 真实 build_graph 多轮连续与隔离
# ---------------------------------------------------------------------------


def _make_real_client(monkeypatch: pytest.MonkeyPatch) -> tuple[TestClient, Any]:
    """用真实 build_graph + 假节点创建客户端（不访问外部服务）。"""
    import app.agent.graph as graph_module

    monkeypatch.setattr(
        graph_module,
        "router",
        lambda state: {"intent": "fact"},
    )
    monkeypatch.setattr(
        graph_module,
        "plan_node",
        lambda state: {
            "plan": [
                {
                    "step": "retrieve",
                    "tool": "search_disclosures",
                    "reason": "检索",
                }
            ]
        },
    )
    monkeypatch.setattr(graph_module, "parse_params", lambda state: {})
    monkeypatch.setattr(
        graph_module,
        "retrieve_node",
        lambda state: {"docs": [], "citations": []},
    )
    monkeypatch.setattr(
        graph_module,
        "act_node",
        lambda state: {"tool_results": []},
    )

    def fake_answer_node(state: dict[str, Any]) -> dict[str, Any]:
        """模拟 compose：写入答案并追加一条 AIMessage 到消息历史。"""
        return {
            "answer": "这是回答",
            "messages": [AIMessage(content="这是回答")],
        }

    monkeypatch.setattr(graph_module, "answer_node", fake_answer_node)

    config = Settings(
        _env_file=None,
        app_name="ResearchLens-Test",
        app_version="0.1.0",
        chat_timeout_seconds=5.0,
        chat_heartbeat_seconds=1.0,
        app_db_path=os.path.join(
            tempfile.mkdtemp(prefix="rl-sessions-real-"),
            "app_state.db",
        ),
    )
    application = create_app(config, graph_factory=graph_module.build_graph)
    client = TestClient(application)
    _register_user(client)
    return client, application


def test_real_graph_multi_turn_keeps_history_within_session(monkeypatch):
    """同一会话两轮 /chat 共用 checkpointer 历史，会话详情同步可见。"""
    client, application = _make_real_client(monkeypatch)

    events_first, session_id = _run_chat(client, "第一问")
    assert events_first[-1]["event"] == "done"

    events_second, second_session_id = _run_chat(
        client,
        "第二问",
        thread_id=session_id,
    )
    assert second_session_id == session_id
    assert events_second[-1]["event"] == "done"

    snapshot = application.state.graph.get_state(
        {"configurable": {"thread_id": session_id}}
    )
    messages = snapshot.values.get("messages", [])
    assert [message.content for message in messages] == [
        "第一问",
        "这是回答",
        "第二问",
        "这是回答",
    ]

    detail = client.get(f"/sessions/{session_id}").json()
    assert detail["title"] == "第一问"
    assert detail["last_question"] == "第二问"
    assert detail["turn_count"] == 2
    assert detail["messages"] == [
        {"role": "user", "content": "第一问"},
        {
            "role": "assistant",
            "content": "这是回答",
            "intent": "fact",
            "verify_passed": True,
            "retry_count": 0,
        },
        {"role": "user", "content": "第二问"},
        {
            "role": "assistant",
            "content": "这是回答",
            "intent": "fact",
            "verify_passed": True,
            "retry_count": 0,
        },
    ]


def test_real_graph_sessions_are_isolated(monkeypatch):
    """两个会话交替提问时，messages 历史互不串扰。"""
    client, application = _make_real_client(monkeypatch)

    _, session_a = _run_chat(client, "A 的问题")
    _, session_b = _run_chat(client, "B 的问题")
    _run_chat(client, "A 的第二问", thread_id=session_a)
    _run_chat(client, "B 的第二问", thread_id=session_b)

    assert session_a != session_b
    graph = application.state.graph
    messages_a = graph.get_state(
        {"configurable": {"thread_id": session_a}}
    ).values.get("messages", [])
    messages_b = graph.get_state(
        {"configurable": {"thread_id": session_b}}
    ).values.get("messages", [])

    assert [message.content for message in messages_a] == [
        "A 的问题",
        "这是回答",
        "A 的第二问",
        "这是回答",
    ]
    assert [message.content for message in messages_b] == [
        "B 的问题",
        "这是回答",
        "B 的第二问",
        "这是回答",
    ]
    assert client.get("/sessions").json()["total"] == 2


def test_real_graph_delete_session_clears_history_and_keeps_other(
    monkeypatch,
):
    """删除会话会清空其 checkpointer 历史，再次使用得到全新会话且不影响其他会话。"""
    client, application = _make_real_client(monkeypatch)

    _, session_a = _run_chat(client, "A 的历史问题")
    _, session_b = _run_chat(client, "B 的问题")
    assert client.delete(f"/sessions/{session_a}").status_code == 200

    graph = application.state.graph
    state_a = graph.get_state(
        {"configurable": {"thread_id": session_a}}
    ).values
    assert state_a.get("messages", []) == []

    events, recreated_id = _run_chat(
        client,
        "A 的新问题",
        thread_id=session_a,
    )
    assert recreated_id == session_a
    assert events[-1]["event"] == "done"

    messages_a = graph.get_state(
        {"configurable": {"thread_id": session_a}}
    ).values.get("messages", [])
    messages_b = graph.get_state(
        {"configurable": {"thread_id": session_b}}
    ).values.get("messages", [])

    assert [message.content for message in messages_a] == [
        "A 的新问题",
        "这是回答",
    ]
    assert [message.content for message in messages_b] == [
        "B 的问题",
        "这是回答",
    ]
    assert client.get(f"/sessions/{session_a}").json()["turn_count"] == 1
    assert client.get(f"/sessions/{session_a}").json()["title"] == "A 的新问题"


# ---------------------------------------------------------------------------
# 配置
# ---------------------------------------------------------------------------


def test_session_settings_defaults_and_env_mapping(monkeypatch):
    """会话配置默认值正确，并可通过 SESSION_* 环境变量覆盖。"""
    defaults = Settings(_env_file=None)
    assert defaults.session_ttl_seconds == 2592000.0
    assert defaults.session_max_sessions == 1000
    assert defaults.auth_token_ttl_seconds == 604800.0

    monkeypatch.setenv("SESSION_TTL_SECONDS", "3600")
    monkeypatch.setenv("SESSION_MAX_SESSIONS", "50")
    parsed = Settings(_env_file=None)
    assert parsed.session_ttl_seconds == 3600.0
    assert parsed.session_max_sessions == 50


@pytest.mark.parametrize("bad_ttl", [0, -1, -0.1])
def test_settings_rejects_invalid_session_ttl(bad_ttl):
    """session_ttl_seconds 必须大于 0。"""
    with pytest.raises(ValidationError):
        Settings(_env_file=None, session_ttl_seconds=bad_ttl)


@pytest.mark.parametrize("bad_max", [0, -1])
def test_settings_rejects_invalid_session_max_sessions(bad_max):
    """session_max_sessions 必须 >= 1。"""
    with pytest.raises(ValidationError):
        Settings(_env_file=None, session_max_sessions=bad_max)
