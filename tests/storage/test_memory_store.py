"""长期记忆 SQLite 存储测试。

全部使用 tmp_path 创建临时应用状态库，不读取或修改主库。覆盖：

1. 表结构幂等创建与用户删除级联；
2. 偏好 upsert（最新覆盖）、删除、清空与类别过滤；
3. 历史分析摘要保存、指纹去重更新、引用裁剪与损坏 JSON 容错；
4. 用户隔离：列表/删除/清空互不可见；
5. 条数上限淘汰与 TTL 过期过滤/清理；
6. 文本清洗截断、密钥脱敏与参数校验；
7. 重建 store 后数据仍在（持久化）。
"""

from __future__ import annotations

import sqlite3

import pytest

from app.storage.app_db import (
    connect_app_db,
    create_user,
    delete_user,
    init_app_schema,
)
from app.storage.memory_store import (
    MEMORY_KIND_ANALYSIS,
    MEMORY_KIND_PREFERENCE,
    SqliteMemoryStore,
    validate_memory_key,
)


class _FakeClock:
    """可手动推进的假时钟。"""

    def __init__(self, value: float = 1000.0) -> None:
        self.value = value

    def __call__(self) -> float:
        return self.value

    def advance(self, seconds: float) -> None:
        self.value += seconds


@pytest.fixture
def db_env(tmp_path):
    """初始化临时应用状态库并创建两个测试用户。"""
    path = tmp_path / "app_state.db"
    init_app_schema(path)
    alice = create_user(path, "alice", "secret1")
    bob = create_user(path, "bob", "secret2")
    return path, alice["user_id"], bob["user_id"]


def _store(path, *, clock=None, **kwargs) -> SqliteMemoryStore:
    """构造测试用 store。"""
    return SqliteMemoryStore(
        path,
        clock=clock or _FakeClock(),
        max_preferences=kwargs.pop("max_preferences", 20),
        max_analysis=kwargs.pop("max_analysis", 50),
        ttl_seconds=kwargs.pop("ttl_seconds", 1000.0),
        **kwargs,
    )


# ---------------------------------------------------------------------------
# 表结构与用户删除级联
# ---------------------------------------------------------------------------

def test_init_schema_creates_memory_table_idempotently(db_env):
    """init_app_schema 幂等创建 user_memories 表与索引。"""
    path, alice_id, _ = db_env
    init_app_schema(path)
    init_app_schema(path)

    conn = connect_app_db(path)
    try:
        tables = conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table'"
        ).fetchall()
        names = {item["name"] for item in tables}
        assert "user_memories" in names
        indexes = {
            item["name"]
            for item in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='index'"
            ).fetchall()
        }
        assert "idx_user_memories_user_kind_updated" in indexes
    finally:
        conn.close()
    store = _store(path)
    record = store.upsert_preference(alice_id, "output_format", "回答简洁")
    assert record["kind"] == MEMORY_KIND_PREFERENCE


def test_delete_user_cascades_memories(db_env):
    """删除用户时外键级联删除其长期记忆。"""
    path, alice_id, bob_id = db_env
    store = _store(path)
    store.upsert_preference(alice_id, "output_format", "回答简洁")
    store.upsert_preference(bob_id, "output_format", "详细回答")

    assert delete_user(path, alice_id) is True

    assert store.list_memories(alice_id) == []
    assert len(store.list_memories(bob_id)) == 1


# ---------------------------------------------------------------------------
# 偏好
# ---------------------------------------------------------------------------

def test_upsert_preference_overwrites_same_key_with_latest(db_env):
    """同一 key 重复写入更新内容与时间，保留 memory_id 与 created_at。"""
    path, alice_id, _ = db_env
    clock = _FakeClock(1000.0)
    store = _store(path, clock=clock, ttl_seconds=500.0)

    first = store.upsert_preference(alice_id, "output_format", "回答简洁")
    clock.advance(10)
    second = store.upsert_preference(
        alice_id,
        "output_format",
        "先给结论，再分点说明",
    )

    assert second["memory_id"] == first["memory_id"]
    assert second["key"] == "output_format"
    assert second["content"] == "先给结论，再分点说明"
    assert second["created_at"] == 1000.0
    assert second["updated_at"] == 1010.0
    assert second["expires_at"] == 1510.0

    pref_records = store.list_memories(alice_id, kind="preference")
    assert len(pref_records) == 1
    assert pref_records[0]["content"] == "先给结论，再分点说明"


def test_delete_preference_and_clear_memories_with_kind(db_env):
    """按 key 删除偏好、按类别/全部清空并返回正确删除数量。"""
    path, alice_id, _ = db_env
    store = _store(path)
    store.upsert_preference(alice_id, "output_format", "回答简洁")
    store.upsert_preference(alice_id, "focus_metrics", "关注 ROE 和毛利率")
    store.save_analysis(
        alice_id,
        code="601088",
        company_name="中国神华",
        period="2025-12-31",
        question="中国神华 ROE 是多少？",
        conclusion="ROE 为 10.32%",
    )

    assert store.delete_preference(alice_id, "output_format") is True
    assert store.delete_preference(alice_id, "output_format") is False
    remaining = store.list_memories(alice_id, kind="preference")
    assert [item["key"] for item in remaining] == ["focus_metrics"]

    assert store.clear_memories(alice_id, kind="preference") == 1
    assert store.list_memories(alice_id, kind="preference") == []
    assert len(store.list_memories(alice_id, kind="analysis")) == 1

    assert store.clear_memories(alice_id) == 1
    assert store.list_memories(alice_id) == []


def test_user_isolation_for_list_delete_and_clear(db_env):
    """用户只能看到/删除自己的记忆，操作他人记录返回 False。"""
    path, alice_id, bob_id = db_env
    store = _store(path)
    alice_pref = store.upsert_preference(alice_id, "output_format", "回答简洁")
    bob_pref = store.upsert_preference(bob_id, "output_format", "详细回答")

    assert [item["memory_id"] for item in store.list_memories(alice_id)] == [
        alice_pref["memory_id"]
    ]
    assert [item["memory_id"] for item in store.list_memories(bob_id)] == [
        bob_pref["memory_id"]
    ]

    # Bob 不能删除 Alice 的记录，也不能按 key 删除 Alice 独有的偏好。
    assert store.delete_memory(bob_id, alice_pref["memory_id"]) is False
    assert store.delete_memory(alice_id, alice_pref["memory_id"]) is True
    assert store.delete_preference(bob_id, "focus_metrics") is False
    store.upsert_preference(alice_id, "focus_metrics", "关注毛利率")

    assert store.clear_memories(bob_id) == 1
    assert store.list_memories(bob_id) == []
    assert len(store.list_memories(alice_id)) == 1


# ---------------------------------------------------------------------------
# 历史分析摘要
# ---------------------------------------------------------------------------

def test_save_analysis_and_upsert_by_fingerprint(db_env):
    """相同公司/报告期/问题覆盖更新，引用只保留定位字段且最多 5 条。"""
    path, alice_id, _ = db_env
    clock = _FakeClock(2000.0)
    store = _store(path, clock=clock, ttl_seconds=100.0)
    citations = [
        {
            "doc_id": f"doc-{index}",
            "company_name": "中国神华",
            "report_year": 2025,
            "page": index,
            "text": "不应保存的完整原文",
            "score": 0.9,
        }
        for index in range(1, 8)
    ]

    first = store.save_analysis(
        alice_id,
        code="601088",
        company_name="中国神华",
        period="2025-12-31",
        question="中国神华 2025 年 ROE 是多少？",
        conclusion="ROE 为 10.32%，毛利率 35.08% [1]。",
        citations=citations,
        trace_id="trace-1",
        session_id="chat-1",
    )

    assert first["kind"] == MEMORY_KIND_ANALYSIS
    assert len(first["key"]) == 16
    assert first["code"] == "601088"
    assert first["company_name"] == "中国神华"
    assert first["period"] == "2025-12-31"
    assert first["citations"] == [
        {
            "doc_id": f"doc-{index}",
            "company_name": "中国神华",
            "report_year": 2025,
            "page": index,
        }
        for index in range(1, 6)
    ]
    assert all("text" not in item for item in first["citations"])
    assert first["trace_id"] == "trace-1"
    assert first["session_id"] == "chat-1"
    assert first["created_at"] == 2000.0
    assert first["expires_at"] == 2100.0

    # 相同指纹（问题前后空白不影响）覆盖为最新结论。
    clock.advance(20)
    second = store.save_analysis(
        alice_id,
        code="601088",
        company_name="中国神华",
        period="2025-12-31",
        question="  中国神华 2025 年 ROE 是多少？ ",
        conclusion="最新 ROE 为 10.32%。",
        citations=[{"doc_id": "doc-2", "page": 9}],
        trace_id="trace-2",
    )
    assert second["memory_id"] == first["memory_id"]
    assert second["content"] == "最新 ROE 为 10.32%。"
    assert second["created_at"] == 2000.0
    assert second["updated_at"] == 2020.0
    assert second["trace_id"] == "trace-2"
    assert len(store.list_memories(alice_id, kind="analysis")) == 1

    # 不同问题生成新指纹记录。
    third = store.save_analysis(
        alice_id,
        code="601088",
        company_name="中国神华",
        period="2025-12-31",
        question="中国神华 2025 年毛利率是多少？",
        conclusion="毛利率为 35.08%。",
    )
    assert third["memory_id"] != first["memory_id"]
    assert len(store.list_memories(alice_id, kind="analysis")) == 2


def test_corrupted_citations_json_is_tolerated(db_env, caplog):
    """citations_json 损坏时列表仍可读取，引用降级为空列表并记 warning。"""
    path, alice_id, _ = db_env
    store = _store(path)
    record = store.save_analysis(
        alice_id,
        code="600519",
        company_name="贵州茅台",
        period="2025-12-31",
        question="茅台营业收入是多少？",
        conclusion="营业收入约 1,700 亿元。",
    )
    conn = sqlite3.connect(str(path))
    try:
        conn.execute(
            "UPDATE user_memories SET citations_json = ? WHERE memory_id = ?",
            ("{broken-json", record["memory_id"]),
        )
        conn.commit()
    finally:
        conn.close()

    with caplog.at_level("WARNING", logger="app.storage.memory_store"):
        records = store.list_memories(alice_id, kind="analysis")

    assert len(records) == 1
    assert records[0]["citations"] == []
    assert any("citations_json 解析失败" in item.message for item in caplog.records)


# ---------------------------------------------------------------------------
# 条数上限与 TTL
# ---------------------------------------------------------------------------

def test_limits_prune_oldest_records_per_kind(db_env):
    """超过条数上限时按更新时间淘汰该用户最旧记录。"""
    path, alice_id, _ = db_env
    clock = _FakeClock(100.0)
    store = _store(path, clock=clock, max_preferences=2, max_analysis=2)

    for index, key in enumerate(("output_format", "focus_metrics", "custom")):
        clock.advance(1)
        store.upsert_preference(alice_id, key, f"偏好-{index}")
    prefs = store.list_memories(alice_id, kind="preference")
    assert {item["key"] for item in prefs} == {"focus_metrics", "custom"}

    for index in range(3):
        clock.advance(1)
        store.save_analysis(
            alice_id,
            code="601088",
            company_name="中国神华",
            period="2025-12-31",
            question=f"问题-{index}",
            conclusion=f"结论-{index}",
        )
    analysis = store.list_memories(alice_id, kind="analysis")
    assert {item["question"] for item in analysis} == {"问题-1", "问题-2"}


def test_ttl_filters_and_purges_expired_memories(db_env):
    """过期记录读取时被过滤、purge 时被删除；写入前也会清理过期行。"""
    path, alice_id, _ = db_env
    clock = _FakeClock(500.0)
    store = _store(path, clock=clock, ttl_seconds=30.0)

    store.upsert_preference(alice_id, "output_format", "回答简洁")
    assert len(store.list_memories(alice_id)) == 1

    clock.advance(29)
    assert len(store.list_memories(alice_id)) == 1
    # 到期边界（expires_at == now）视为已过期。
    clock.advance(1)
    assert store.list_memories(alice_id) == []
    assert len(store.list_memories(alice_id, include_expired=True)) == 1

    assert store.purge_expired(alice_id) == 1
    assert store.list_memories(alice_id, include_expired=True) == []
    assert store.purge_expired() == 0

    # 写入时会清理该用户的过期记录。
    store.upsert_preference(alice_id, "focus_metrics", "关注 ROE")
    clock.advance(31)
    store.upsert_preference(alice_id, "output_format", "先给结论")
    records = store.list_memories(alice_id, include_expired=True)
    assert [item["key"] for item in records] == ["output_format"]
    assert store.purge_expired() == 0


# ---------------------------------------------------------------------------
# 校验、脱敏与持久化
# ---------------------------------------------------------------------------

def test_text_is_cleaned_truncated_and_secrets_are_redacted(db_env):
    """写入文本合并空白、按上限截断，并脱敏常见密钥形态。"""
    path, alice_id, _ = db_env
    store = _store(path)
    fake_sk = "sk-" + "A1b2C3d4E5f6G7h8I9j0"
    long_text = "  请关注   ROE 和毛利率 " + fake_sk + " " + "长" * 400

    record = store.upsert_preference(alice_id, "focus_metrics", long_text)

    assert len(record["content"]) <= 300
    assert "  " not in record["content"]
    assert fake_sk not in record["content"]
    assert "***" in record["content"]


@pytest.mark.parametrize(
    "key",
    ["", "   ", "Output_Format", "bad key", "a" * 65, 123],
)
def test_validate_memory_key_rejects_invalid_values(key):
    """memory_key 只允许小写字母、数字、下划线和冒号连字符。"""
    with pytest.raises(ValueError, match="memory key"):
        validate_memory_key(key)


def test_preference_and_analysis_validation_errors(db_env):
    """非法 user_id / content / conclusion / kind / limit 抛 ValueError。"""
    path, alice_id, _ = db_env
    store = _store(path)

    with pytest.raises(ValueError, match="user_id"):
        store.upsert_preference("  ", "output_format", "简洁")
    with pytest.raises(ValueError, match="content"):
        store.upsert_preference(alice_id, "output_format", "   ")
    with pytest.raises(ValueError, match="content"):
        store.upsert_preference(alice_id, "output_format", 123)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="conclusion"):
        store.save_analysis(
            alice_id,
            code=None,
            company_name=None,
            period=None,
            question=None,
            conclusion="  ",
        )
    with pytest.raises(ValueError, match="kind"):
        store.list_memories(alice_id, kind="unknown")
    with pytest.raises(ValueError):
        store.list_memories(alice_id, limit=0)
    with pytest.raises(ValueError, match="memory_id"):
        store.delete_memory(alice_id, " ")
    for kwargs in (
        {"max_preferences": 0},
        {"max_analysis": 0},
        {"ttl_seconds": 0},
        {"ttl_seconds": -1},
        {"clock": "not-callable"},
    ):
        with pytest.raises(ValueError):
            SqliteMemoryStore(path, **kwargs)


def test_data_persists_across_store_instances(db_env):
    """重新创建 store 实例后数据仍然存在。"""
    path, alice_id, _ = db_env
    first_store = _store(path)
    pref = first_store.upsert_preference(alice_id, "output_format", "回答简洁")
    analysis = first_store.save_analysis(
        alice_id,
        code="600900",
        company_name="长江电力",
        period="2025-12-31",
        question="长江电力分红多少？",
        conclusion="每 10 股派发现金股利 8 元。",
    )

    second_store = _store(path)
    memories = second_store.list_memories(alice_id)
    assert {item["memory_id"] for item in memories} == {
        pref["memory_id"],
        analysis["memory_id"],
    }


def test_memory_settings_defaults_and_validation():
    """长期记忆配置默认值正确，非法上限/TTL 由 Pydantic 拒绝。"""
    from pydantic import ValidationError

    from app.config import Settings

    parsed = Settings(_env_file=None)
    assert parsed.memory_enabled is True
    assert parsed.memory_max_preferences == 20
    assert parsed.memory_max_analysis == 50
    assert parsed.memory_ttl_seconds == 7776000.0

    for values in (
        {"memory_max_preferences": 0},
        {"memory_max_analysis": 0},
        {"memory_ttl_seconds": 0},
        {"memory_ttl_seconds": -1},
    ):
        with pytest.raises(ValidationError):
            Settings(_env_file=None, **values)
