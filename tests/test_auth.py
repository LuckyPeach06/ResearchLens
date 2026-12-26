"""用户认证、管理员用户管理与重启持久化的最小测试。

覆盖范围：
1. 注册 / 登录 / 退出 / 当前用户，首个注册用户自动成为管理员；
2. 管理员用户增删改查接口与权限控制（普通用户 403、未登录 401）；
3. 未登录访问业务接口返回 401，用户之间会话隔离；
4. 进程重启后（新建应用实例、同一 SQLite 文件）会话历史与多轮上下文仍在。
"""

from __future__ import annotations

import os
import tempfile
from typing import Any

from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage, HumanMessage

from app.config import Settings
from app.main import create_app
from app.storage.app_db import open_app_db


class _FakeSnapshot:
    """模拟 LangGraph 的 StateSnapshot（只提供 values 属性）。"""

    def __init__(self, values: dict[str, Any]) -> None:
        self.values = values


class _ChatGraph:
    """最小假图：记录输入消息、追加一问一答并返回状态快照。"""

    def __init__(self) -> None:
        self.messages: list[Any] = []
        self.payloads: list[dict[str, Any]] = []

    def stream(
        self,
        payload: dict[str, Any],
        config: dict[str, Any] | None = None,
        *,
        stream_mode: str | None = None,
    ):
        self.payloads.append(dict(payload))
        # 恢复上下文时 payload 带历史消息；否则从当前进程内的历史继续。
        if "messages" in payload:
            self.messages = list(payload["messages"])
        question = str(payload["question"])
        self.messages.append(HumanMessage(content=question))
        answer = f"回答:{question}"
        yield {"router": {"intent": "fact"}}
        self.messages.append(AIMessage(content=answer))
        yield {"answer": {"answer": answer}}

    def get_state(self, config: dict[str, Any] | None = None) -> _FakeSnapshot:
        return _FakeSnapshot(
            {
                "messages": list(self.messages),
                "answer": "",
                "citations": [],
                "notices": [],
                "verify_passed": True,
                "retry_count": 0,
                "intent": "fact",
            }
        )


def _make_app(db_path: str, graph: Any | None = None) -> TestClient:
    """创建使用临时 SQLite 文件的应用测试客户端。"""
    config = Settings(
        _env_file=None,
        app_name="ResearchLens-Test",
        app_version="0.1.0",
        app_db_path=db_path,
        chat_timeout_seconds=5.0,
        chat_heartbeat_seconds=1.0,
    )
    actual_graph = graph if graph is not None else _ChatGraph()
    application = create_app(config, graph_factory=lambda: actual_graph)
    return TestClient(application)


def _db_path() -> str:
    return os.path.join(tempfile.mkdtemp(prefix="rl-auth-"), "app_state.db")


def _register(client: TestClient, username: str, password: str = "secret1"):
    return client.post(
        "/auth/register",
        json={"username": username, "password": password},
    )


def _login(client: TestClient, username: str, password: str = "secret1"):
    return client.post(
        "/auth/login",
        json={"username": username, "password": password},
    )


def test_register_login_logout_and_me():
    """注册自动登录并成为首个管理员；退出后令牌失效；可重新登录。"""
    client = _make_app(_db_path())

    response = _register(client, "alice")
    assert response.status_code == 201
    user = response.json()
    assert user["username"] == "alice"
    assert user["is_admin"] is True
    assert "rl_session" in response.cookies

    assert client.get("/auth/me").json()["username"] == "alice"

    assert client.post("/auth/logout").status_code == 200
    assert client.get("/auth/me").status_code == 401

    assert _login(client, "alice", "wrong-pass").status_code == 401
    ok = _login(client, "alice")
    assert ok.status_code == 200
    assert ok.json()["is_admin"] is True
    assert client.get("/auth/me").status_code == 200


def test_register_validation_and_duplicate():
    """重复用户名 409，非法用户名或过短密码 422。"""
    client = _make_app(_db_path())
    assert _register(client, "alice").status_code == 201
    assert _register(client, "Alice").status_code == 409
    assert _register(client, "ab").status_code == 422
    assert _register(client, "bob", "123").status_code == 422
    assert _register(client, "bob", "   ").status_code == 422


def test_first_user_admin_second_user_normal():
    """第一个注册用户是管理员；第二个是普通用户且不能访问管理接口。"""
    client = _make_app(_db_path())
    first = _register(client, "alice")
    assert first.json()["is_admin"] is True
    client.post("/auth/logout")

    second = _register(client, "bob")
    assert second.json()["is_admin"] is False
    assert client.get("/admin/users").status_code == 403


def test_admin_user_crud():
    """管理员可以查询、新增、修改、删除用户；不能删除自己。"""
    client = _make_app(_db_path())
    admin = _register(client, "alice").json()

    created = client.post(
        "/admin/users",
        json={"username": "charlie", "password": "secret1"},
    )
    assert created.status_code == 201
    charlie_id = created.json()["user_id"]
    assert created.json()["is_admin"] is False

    listed = client.get("/admin/users")
    assert listed.status_code == 200
    assert {item["username"] for item in listed.json()} == {"alice", "charlie"}

    assert client.post(
        "/admin/users",
        json={"username": "charlie", "password": "secret1"},
    ).status_code == 409

    updated = client.patch(
        f"/admin/users/{charlie_id}",
        json={"username": "charlie2", "password": "newpass1"},
    )
    assert updated.status_code == 200
    assert updated.json()["username"] == "charlie2"

    # 新密码可登录、旧密码失效。
    other = _make_app(client.app.state.settings.app_db_path)
    assert _login(other, "charlie2", "secret1").status_code == 401
    assert _login(other, "charlie2", "newpass1").status_code == 200

    assert client.patch(
        f"/admin/users/{charlie_id}", json={}
    ).status_code == 422
    assert client.patch(
        "/admin/users/u-missing", json={"username": "nobody"}
    ).status_code == 404

    assert client.delete(f"/admin/users/{admin['user_id']}").status_code == 400
    assert client.delete(f"/admin/users/{charlie_id}").status_code == 200
    assert client.delete(f"/admin/users/{charlie_id}").status_code == 404
    assert [item["username"] for item in client.get("/admin/users").json()] == [
        "alice"
    ]


def test_admin_delete_user_removes_tokens_and_sessions():
    """删除用户会同时删除其令牌与会话，原登录态立即失效。"""
    db_path = _db_path()
    admin_client = _make_app(db_path)
    _register(admin_client, "alice")

    bob_client = _make_app(db_path)
    bob = _register(bob_client, "bob").json()
    assert bob_client.post("/sessions", json={"title": "鲍勃会话"}).status_code == 201
    assert bob_client.get("/sessions").json()["total"] == 1

    assert admin_client.delete(f"/admin/users/{bob['user_id']}").status_code == 200
    assert bob_client.get("/auth/me").status_code == 401
    with open_app_db(db_path) as conn:
        remaining = conn.execute(
            "SELECT COUNT(*) AS c FROM sessions WHERE user_id = ?",
            (bob["user_id"],),
        ).fetchone()
    assert int(remaining["c"]) == 0


def test_unauthorized_access_returns_401():
    """未登录访问会话、聊天、管理接口返回 401；公开接口可访问。"""
    client = _make_app(_db_path())
    assert client.get("/health").status_code == 200
    assert client.get("/ui").status_code == 200
    assert client.get("/auth/me").status_code == 401
    assert client.get("/admin/users").status_code == 401
    assert client.get("/sessions").status_code == 401
    assert client.post("/sessions", json={}).status_code == 401
    assert client.get("/sessions/chat-000000000000").status_code == 401
    assert client.delete("/sessions/chat-000000000000").status_code == 401
    assert client.post("/chat", json={"question": "你好"}).status_code == 401


def test_user_session_isolation():
    """用户只能看到和操作自己的会话，使用他人 thread_id 聊天返回 404。"""
    db_path = _db_path()
    alice = _make_app(db_path)
    _register(alice, "alice")
    session = alice.post("/sessions", json={"title": "爱丽丝会话"}).json()
    session_id = session["session_id"]

    bob = _make_app(db_path)
    _register(bob, "bob")
    assert bob.get("/sessions").json()["total"] == 0
    assert bob.get(f"/sessions/{session_id}").status_code == 404
    assert bob.delete(f"/sessions/{session_id}").status_code == 404
    assert bob.post(
        "/chat",
        json={"question": "偷看", "thread_id": session_id},
    ).status_code == 404
    # 原会话不受影响。
    assert alice.get(f"/sessions/{session_id}").status_code == 200


def test_restart_restores_history_and_context():
    """重启后会话列表、历史消息仍在，续聊能恢复上下文，删除后不再出现。"""
    db_path = _db_path()

    # 第一次启动：提问第一轮并落库。
    graph1 = _ChatGraph()
    client1 = _make_app(db_path, graph1)
    _register(client1, "alice")
    session_id = client1.post("/sessions", json={}).json()["session_id"]
    first = client1.post(
        "/chat",
        json={"question": "第一问", "thread_id": session_id},
    )
    assert first.status_code == 200
    assert "event: answer" in first.text
    detail1 = client1.get(f"/sessions/{session_id}").json()
    assert [(m["role"], m["content"]) for m in detail1["messages"]] == [
        ("user", "第一问"),
        ("assistant", "回答:第一问"),
    ]

    # 第二次启动（同一数据库、新图实例，内存 checkpointer 为空）：重新登录。
    graph2 = _ChatGraph()
    client2 = _make_app(db_path, graph2)
    assert _login(client2, "alice").status_code == 200
    listed = client2.get("/sessions").json()
    assert listed["total"] == 1
    assert listed["sessions"][0]["session_id"] == session_id

    detail2 = client2.get(f"/sessions/{session_id}").json()
    assert [m["content"] for m in detail2["messages"]] == ["第一问", "回答:第一问"]

    # 同一会话继续追问：图输入应包含恢复的历史消息，回答后累计 4 条。
    second = client2.post(
        "/chat",
        json={"question": "第二问", "thread_id": session_id},
    )
    assert second.status_code == 200
    restored_contents = [
        str(getattr(message, "content", ""))
        for message in graph2.payloads[0].get("messages", [])
    ]
    assert restored_contents == ["第一问", "回答:第一问"]
    detail3 = client2.get(f"/sessions/{session_id}").json()
    assert [m["content"] for m in detail3["messages"]] == [
        "第一问",
        "回答:第一问",
        "第二问",
        "回答:第二问",
    ]

    # 删除会话后再次启动，会话不再出现。
    assert client2.delete(f"/sessions/{session_id}").status_code == 200
    client3 = _make_app(db_path, _ChatGraph())
    assert _login(client3, "alice").status_code == 200
    assert client3.get("/sessions").json()["total"] == 0
