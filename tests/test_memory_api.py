"""长期记忆管理接口（/memory）测试。

全部使用临时应用状态 SQLite 与假图工厂，不访问真实 LLM / Qdrant。
覆盖：

1. 未登录访问全部接口返回 401；
2. 偏好新增（自动分类）、同 key 更新覆盖、列表、删除、清空；
3. 历史分析摘要列表字段与用户隔离；
4. 过期记录不在列表返回；
5. 非法输入/未知字段 422；记忆禁用 503；
6. 管理员删除用户后其长期记忆被级联清理。
"""

from __future__ import annotations

from typing import Any

import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.main import create_app
from app.storage.app_db import connect_app_db, get_user_by_username


def _make_application(tmp_path, **overrides: Any):
    """创建注入临时应用状态库与假图的 FastAPI 应用。"""
    values: dict[str, Any] = {
        "app_name": "ResearchLens-Test",
        "app_version": "0.1.0",
        "app_db_path": str(tmp_path / "app_state.db"),
    }
    values.update(overrides)
    config = Settings(_env_file=None, **values)
    application = create_app(config, graph_factory=lambda: object())
    return application, config


def _register_client(
    application: Any,
    username: str,
    password: str = "secret1",
) -> TestClient:
    """注册用户并返回携带登录 Cookie 的 TestClient。"""
    client = TestClient(application)
    response = client.post(
        "/auth/register",
        json={"username": username, "password": password},
    )
    assert response.status_code == 201
    return client


def _user_id(config: Settings, username: str) -> str:
    """按用户名查询用户 ID。"""
    user = get_user_by_username(config.app_db_path, username)
    assert user is not None
    return user["user_id"]


# ---------------------------------------------------------------------------
# 认证与基础 CRUD
# ---------------------------------------------------------------------------

def test_memory_endpoints_require_login(tmp_path):
    """未登录访问 /memory 全部接口返回 401 统一 JSON。"""
    application, _ = _make_application(tmp_path)
    client = TestClient(application)

    responses = [
        client.get("/memory"),
        client.post(
            "/memory/preferences",
            json={"content": "回答简洁"},
        ),
        client.delete("/memory/some-id"),
        client.delete("/memory"),
    ]
    for response in responses:
        assert response.status_code == 401
        body = response.json()
        assert body["status"] == "error"
        assert body["code"] == "unauthorized"


def test_preference_crud_and_latest_update(tmp_path):
    """偏好新增自动分类、同 key 覆盖更新、按 id 删除与清空。"""
    application, _ = _make_application(tmp_path)
    client = _register_client(application, "alice")

    empty = client.get("/memory")
    assert empty.status_code == 200
    assert empty.json() == {
        "preferences": [],
        "analysis": [],
        "total": 0,
    }

    created = client.post(
        "/memory/preferences",
        json={"content": "回答先给结论，保持简洁"},
    )
    assert created.status_code == 200
    first = created.json()
    assert first["kind"] == "preference"
    assert first["key"] == "output_format"
    assert first["content"] == "回答先给结论，保持简洁"
    assert first["memory_id"]
    assert "user_id" not in first

    # 同 key 再次提交视为纠错/最新覆盖。
    updated = client.post(
        "/memory/preferences",
        json={"key": "output_format", "content": "用表格展示结果"},
    )
    assert updated.status_code == 200
    second = updated.json()
    assert second["memory_id"] == first["memory_id"]
    assert second["content"] == "用表格展示结果"

    focus = client.post(
        "/memory/preferences",
        json={"content": "关注 ROE 和毛利率"},
    )
    assert focus.status_code == 200
    assert focus.json()["key"] == "focus_metrics"
    focus_id = focus.json()["memory_id"]

    listed = client.get("/memory").json()
    assert listed["total"] == 2
    assert [item["key"] for item in listed["preferences"]] == [
        "focus_metrics",
        "output_format",
    ]

    deleted = client.delete(f"/memory/{focus_id}")
    assert deleted.status_code == 200
    assert deleted.json() == {"deleted": True}
    assert client.get("/memory").json()["total"] == 1

    # 重复删除同一个 id 返回 404（不泄露不存在/非本人差异）。
    again = client.delete(f"/memory/{focus_id}")
    assert again.status_code == 404
    assert again.json()["code"] == "memory_not_found"

    cleared = client.delete("/memory")
    assert cleared.status_code == 200
    assert cleared.json() == {"deleted": 1}
    assert client.get("/memory").json()["total"] == 0
    assert client.delete("/memory").json() == {"deleted": 0}


def test_analysis_memory_listing_fields(tmp_path):
    """历史分析摘要通过 GET /memory 的 analysis 字段返回。"""
    application, config = _make_application(tmp_path)
    client = _register_client(application, "alice")
    user_id = _user_id(config, "alice")
    application.state.memory_store.save_analysis(
        user_id,
        code="601088",
        company_name="中国神华",
        period="2025-12-31",
        question="中国神华 2025 年 ROE 是多少？",
        conclusion="ROE 为 10.32%。",
        citations=[
            {
                "doc_id": "doc-1",
                "company_name": "中国神华",
                "report_year": 2025,
                "page": 9,
                "text": "不应返回的原文",
            }
        ],
        trace_id="trace-1",
        session_id="chat-1",
    )

    body = client.get("/memory").json()

    assert body["preferences"] == []
    assert body["total"] == 1
    analysis = body["analysis"]
    assert len(analysis) == 1
    item = analysis[0]
    assert item["kind"] == "analysis"
    assert item["code"] == "601088"
    assert item["company_name"] == "中国神华"
    assert item["period"] == "2025-12-31"
    assert item["question"] == "中国神华 2025 年 ROE 是多少？"
    assert item["content"] == "ROE 为 10.32%。"
    assert item["trace_id"] == "trace-1"
    assert item["session_id"] == "chat-1"
    assert item["citations"] == [
        {
            "doc_id": "doc-1",
            "company_name": "中国神华",
            "report_year": 2025,
            "page": 9,
        }
    ]
    assert all("text" not in citation for citation in item["citations"])


def test_expired_memories_are_hidden_from_list(tmp_path):
    """过期记忆不在 GET /memory 返回。"""
    application, config = _make_application(tmp_path)
    client = _register_client(application, "alice")
    created = client.post(
        "/memory/preferences",
        json={"content": "回答简洁"},
    ).json()
    conn = connect_app_db(config.app_db_path)
    try:
        conn.execute(
            "UPDATE user_memories SET expires_at = 0 WHERE memory_id = ?",
            (created["memory_id"],),
        )
        conn.commit()
    finally:
        conn.close()

    assert client.get("/memory").json() == {
        "preferences": [],
        "analysis": [],
        "total": 0,
    }


# ---------------------------------------------------------------------------
# 校验与用户隔离
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "payload",
    [
        {},
        {"content": "   "},
        {"content": "x" * 301},
        {"content": "回答简洁", "extra": 1},
        {"content": "回答简洁", "key": "BAD KEY"},
        {"content": "回答简洁", "key": ""},
        {"content": "回答简洁", "key": 123},
    ],
    ids=[
        "missing-content",
        "blank-content",
        "too-long-content",
        "unknown-field",
        "invalid-key",
        "empty-key",
        "non-string-key",
    ],
)
def test_preference_request_validation_returns_422(tmp_path, payload):
    """请求体字段缺失、空白、超长、未知字段或非法 key 返回 422。"""
    application, _ = _make_application(tmp_path)
    client = _register_client(application, "alice")

    response = client.post("/memory/preferences", json=payload)

    assert response.status_code == 422


def test_user_isolation_between_memory_lists_and_deletes(tmp_path):
    """用户 B 看不到也删不掉用户 A 的长期记忆。"""
    application, config = _make_application(tmp_path)
    alice = _register_client(application, "alice")
    bob = _register_client(application, "bob")

    alice_memory = alice.post(
        "/memory/preferences",
        json={"content": "回答先给结论"},
    ).json()
    bob.post(
        "/memory/preferences",
        json={"content": "回答详细一些"},
    )

    alice_list = alice.get("/memory").json()
    bob_list = bob.get("/memory").json()
    assert [item["memory_id"] for item in alice_list["preferences"]] == [
        alice_memory["memory_id"]
    ]
    assert len(bob_list["preferences"]) == 1
    assert bob_list["preferences"][0]["memory_id"] != alice_memory["memory_id"]

    forbidden_delete = bob.delete(f"/memory/{alice_memory['memory_id']}")
    assert forbidden_delete.status_code == 404
    assert forbidden_delete.json()["code"] == "memory_not_found"

    assert bob.delete("/memory").json() == {"deleted": 1}
    assert bob.get("/memory").json()["total"] == 0
    # Bob 清空自己的记忆不影响 Alice。
    assert alice.get("/memory").json()["total"] == 1


def test_memory_disabled_returns_503(tmp_path):
    """MEMORY_ENABLED=false 时所有 /memory 接口返回 503 memory_disabled。"""
    application, _ = _make_application(tmp_path, memory_enabled=False)
    client = _register_client(application, "alice")

    responses = [
        client.get("/memory"),
        client.post("/memory/preferences", json={"content": "回答简洁"}),
        client.delete("/memory/some-id"),
        client.delete("/memory"),
    ]
    for response in responses:
        assert response.status_code == 503
        body = response.json()
        assert body["status"] == "error"
        assert body["code"] == "memory_disabled"


def test_admin_delete_user_cascades_memories(tmp_path):
    """管理员删除用户后，该用户的长期记忆被外键级联清理。"""
    application, config = _make_application(tmp_path)
    alice = _register_client(application, "alice")  # 首个注册用户为管理员
    bob = _register_client(application, "bob")
    bob.post("/memory/preferences", json={"content": "回答简洁"})
    bob_id = _user_id(config, "bob")
    assert len(application.state.memory_store.list_memories(bob_id)) == 1

    deleted = alice.delete(f"/admin/users/{bob_id}")
    assert deleted.status_code == 200
    assert application.state.memory_store.list_memories(bob_id) == []
    assert bob.get("/auth/me").status_code == 401
