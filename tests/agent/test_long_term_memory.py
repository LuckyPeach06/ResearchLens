"""跨会话长期记忆规则与文本处理测试。

全部离线运行，不调用 LLM、不访问网络；指令执行集成使用 tmp_path 下的
临时应用状态 SQLite。覆盖：

1. 偏好分类（输出格式 / 风险偏好 / 默认时间口径 / 关注指标 / 通用笔记）；
2. 记住、忘记、清空指令解析与执行（含最新覆盖、空内容、未找到）；
3. 历史分析摘要提取（成功条件、结论截断、引用裁剪、direct_reply/未校验排除）；
4. 长期记忆上下文格式化（标签、条数上限、截断、token 预算与空输入）。
"""

from __future__ import annotations

import pytest

from app.agent.long_term_memory import (
    DEFAULT_LONG_TERM_MEMORY_TOKEN_BUDGET,
    MAX_FORMAT_ANALYSIS,
    MAX_FORMAT_PREFERENCES,
    NOTE_KEY_PREFIX,
    PREFERENCE_KEY_LABELS,
    classify_preference_key,
    execute_memory_command,
    extract_analysis_memory,
    format_long_term_memory,
    parse_memory_command,
)
from app.agent.memory_context import estimate_tokens
from app.storage.app_db import create_user, init_app_schema
from app.storage.memory_store import SqliteMemoryStore


class _FakeClock:
    """可手动推进的假时钟。"""

    def __init__(self, value: float = 1000.0) -> None:
        self.value = value

    def __call__(self) -> float:
        return self.value

    def advance(self, seconds: float) -> None:
        self.value += seconds


@pytest.fixture
def memory_store(tmp_path):
    """初始化临时应用状态库与记忆 store，返回 (store, user_id, path)。"""
    path = tmp_path / "app_state.db"
    init_app_schema(path)
    user = create_user(path, "alice", "secret1")
    store = SqliteMemoryStore(path, clock=_FakeClock())
    return store, user["user_id"], path


# ---------------------------------------------------------------------------
# 偏好分类
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    ("content", "expected"),
    [
        ("回答先给结论，保持简洁", "output_format"),
        ("以后回答都用表格展示", "output_format"),
        ("我风险偏好稳健", "risk_preference"),
        ("风险承受能力较低，偏保守", "risk_preference"),
        ("默认使用 2025 年报", "default_period"),
        ("以后默认看最新报告期", "default_period"),
        ("关注 ROE 和毛利率", "focus_metrics"),
        ("重点看净利润和现金流", "focus_metrics"),
    ],
)
def test_classify_preference_key_maps_known_categories(content, expected):
    """常见偏好描述归类到固定 key。"""
    assert classify_preference_key(content) == expected
    assert expected in PREFERENCE_KEY_LABELS


def test_classify_preference_key_prioritizes_output_format_and_notes():
    """“以后回答先给结论”归为输出格式而非时间口径；未知内容生成稳定笔记 key。"""
    assert classify_preference_key("以后回答先给结论") == "output_format"
    generic = classify_preference_key("我主要跟踪航运行业和煤炭价格")
    assert generic.startswith(NOTE_KEY_PREFIX)
    leaf = generic[len(NOTE_KEY_PREFIX):]
    assert len(leaf) == 8
    assert classify_preference_key("  我主要跟踪航运行业和煤炭价格  ") == generic
    assert classify_preference_key("我主要关注白酒行业") == "focus_metrics"


# ---------------------------------------------------------------------------
# 指令解析
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    ("question", "expected_action", "expected_content"),
    [
        (
            "记住：回答先给结论，保持简洁",
            "remember",
            "回答先给结论，保持简洁",
        ),
        ("请记住 关注ROE和毛利率", "remember", "关注ROE和毛利率"),
        ("帮我记住：默认使用 2025 年报", "remember", "默认使用 2025 年报"),
        ("记一下 我风险偏好稳健", "remember", "我风险偏好稳健"),
        ("记住", "remember", ""),
        ("忘记我的输出格式偏好", "forget", "我的输出格式偏好"),
        ("请忘记关注指标", "forget", "关注指标"),
        ("清除所有记忆", "clear", ""),
        ("清空我的长期记忆", "clear", ""),
        ("删除全部记忆", "clear", ""),
        ("忘记所有记忆", "clear", ""),
    ],
)
def test_parse_memory_command_recognizes_commands(
    question,
    expected_action,
    expected_content,
):
    """记住/忘记/清空指令解析出正确动作与内容。"""
    command = parse_memory_command(question)
    assert command is not None
    assert command.action == expected_action
    assert (command.content or "") == expected_content


def test_parse_memory_command_maps_forget_targets_to_keys():
    """忘记指令把目标描述映射为对应偏好 key。"""
    assert parse_memory_command("忘记我的输出格式偏好").key == "output_format"
    assert parse_memory_command("请忘记关注指标").key == "focus_metrics"
    assert parse_memory_command("忘掉默认时间口径").key == "default_period"
    assert parse_memory_command("删除我的风险偏好").key == "risk_preference"
    assert parse_memory_command("记住：回答简洁").key == "output_format"


@pytest.mark.parametrize(
    "question",
    [
        "",
        "   ",
        None,
        123,
        "中国神华 2025 年 ROE 是多少？",
        "请帮我分析一下贵州茅台的盈利能力",
        "你觉得记住哪些指标比较重要？",
    ],
)
def test_parse_memory_command_ignores_normal_questions(question):
    """普通投研问题或非字符串输入不识别为记忆指令。"""
    assert parse_memory_command(question) is None  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# 指令执行（临时 SQLite）
# ---------------------------------------------------------------------------

def test_execute_remember_preference_and_latest_wins(memory_store):
    """记住偏好写入存储；重复同类别覆盖为最新内容。"""
    store, user_id, _ = memory_store

    first = execute_memory_command(
        store,
        user_id,
        "记住：回答先给结论，保持简洁",
    )
    assert first is not None
    assert first.handled is True
    assert "已记住偏好（输出格式）" in first.reply
    assert first.memory is not None
    assert first.memory["kind"] == "preference"
    assert first.memory["key"] == "output_format"
    assert first.memory["content"] == "回答先给结论，保持简洁"

    second = execute_memory_command(
        store,
        user_id,
        "记住：用表格展示结果，保持简洁",
    )
    assert second is not None and second.memory is not None
    assert second.memory["memory_id"] == first.memory["memory_id"]
    records = store.list_memories(user_id, kind="preference")
    assert len(records) == 1
    assert records[0]["content"] == "用表格展示结果，保持简洁"


def test_execute_remember_generic_note_and_empty_content(memory_store):
    """未知偏好保存为通用笔记；空内容返回引导文案且不写库。"""
    store, user_id, _ = memory_store

    note = execute_memory_command(
        store,
        user_id,
        "记住：我主要跟踪煤炭价格和航运运价",
    )
    assert note is not None and note.memory is not None
    assert note.memory["key"].startswith("note:")
    assert "已记住偏好（通用笔记）" in note.reply

    empty = execute_memory_command(store, user_id, "记住")
    assert empty is not None
    assert empty.handled is True
    assert empty.memory is None
    assert "请告诉我要记住" in empty.reply
    assert len(store.list_memories(user_id)) == 1


def test_execute_forget_and_clear_memories(memory_store):
    """忘记指定类别、未找到提示、清空全部记忆。"""
    store, user_id, _ = memory_store
    execute_memory_command(store, user_id, "记住：回答简洁")
    execute_memory_command(store, user_id, "记住：关注 ROE 和毛利率")
    store.save_analysis(
        user_id,
        code="601088",
        company_name="中国神华",
        period="2025-12-31",
        question="中国神华 ROE 是多少？",
        conclusion="ROE 为 10.32%",
    )

    forgotten = execute_memory_command(store, user_id, "忘记我的输出格式偏好")
    assert forgotten is not None
    assert "已忘记偏好（输出格式）" in forgotten.reply
    assert store.list_memories(user_id, kind="preference")[0]["key"] == (
        "focus_metrics"
    )

    missing = execute_memory_command(store, user_id, "忘记输出格式偏好")
    assert missing is not None
    assert "没有找到偏好（输出格式）" in missing.reply

    cleared = execute_memory_command(store, user_id, "清除所有记忆")
    assert cleared is not None
    assert "已清空你的长期记忆（共 2 条）" in cleared.reply
    assert store.list_memories(user_id) == []

    cleared_again = execute_memory_command(store, user_id, "清空记忆")
    assert cleared_again is not None
    assert "已经是空的" in cleared_again.reply


def test_execute_returns_none_for_normal_question(memory_store):
    """普通问题不是记忆指令，返回 None 且不修改存储。"""
    store, user_id, _ = memory_store
    assert execute_memory_command(
        store,
        user_id,
        "中国神华 2025 年营业收入是多少？",
    ) is None
    assert store.list_memories(user_id) == []


# ---------------------------------------------------------------------------
# 分析摘要提取
# ---------------------------------------------------------------------------

def _analysis_state(**overrides):
    """构造满足分析记忆提取条件的图最终状态。"""
    state = {
        "question": "中国神华 2025 年 ROE 是多少？",
        "code": "601088",
        "codes": ["601088"],
        "time_scope": {
            "mode": "explicit",
            "years": [2025],
            "periods": ["2025-12-31"],
            "assumption": "",
        },
        "answer": (
            "中国神华 2025 年 ROE 为 10.32% [1]，毛利率为 35.08%。\n\n"
            "**口径说明**：2025 年度\n\n"
            "**提示**：\n- 示例提示\n\n"
            "**参考引用**\n[1] 中国神华《2025年年度报告》第 9 页（doc_id: doc-1）\n\n"
            "---\n免责声明：以上内容仅供参考。"
        ),
        "citations": [
            {
                "doc_id": f"doc-{index}",
                "code": "601088",
                "company_name": "中国神华",
                "report_year": 2025,
                "page": index,
                "text": "不应保存的公告原文",
            }
            for index in range(1, 8)
        ],
        "trace_id": "trace-1",
        "verify_passed": True,
        "direct_reply": False,
    }
    state.update(overrides)
    return state


def test_extract_analysis_memory_from_successful_state():
    """成功状态提取公司/报告期/问题/结论正文/引用定位与 trace_id。"""
    memory = extract_analysis_memory(_analysis_state())

    assert memory is not None
    assert memory["code"] == "601088"
    assert memory["company_name"] == "中国神华"
    assert memory["period"] == "2025-12-31"
    assert memory["question"] == "中国神华 2025 年 ROE 是多少？"
    assert memory["conclusion"] == (
        "中国神华 2025 年 ROE 为 10.32% [1]，毛利率为 35.08%。"
    )
    assert "口径说明" not in memory["conclusion"]
    assert "免责声明" not in memory["conclusion"]
    assert memory["trace_id"] == "trace-1"
    assert len(memory["citations"]) == 5
    assert memory["citations"][0] == {
        "doc_id": "doc-1",
        "company_name": "中国神华",
        "report_year": 2025,
        "page": 1,
    }
    assert all("text" not in item for item in memory["citations"])


def test_extract_analysis_memory_fallbacks_codes_and_company():
    """无单 code 时取 codes[0]；不在股票池的代码公司名为 None。"""
    state = _analysis_state(
        code=None,
        codes=["", "600900"],
        citations=[],
    )
    memory = extract_analysis_memory(state)
    assert memory is not None
    assert memory["code"] == "600900"
    assert memory["company_name"] == "长江电力"
    assert memory["citations"] == []

    unknown = extract_analysis_memory(
        _analysis_state(
            code="999999",
            codes=[],
            trace_id=None,
            time_scope={},
        )
    )
    assert unknown is not None
    assert unknown["code"] == "999999"
    assert unknown["company_name"] is None
    assert unknown["period"] is None
    assert unknown["trace_id"] is None


def test_extract_analysis_memory_truncates_long_conclusion():
    """结论正文最多保留 500 字，且不会包含代码拼装章节。"""
    long_body = "结" * 800
    state = _analysis_state(
        answer=f"{long_body}\n\n**参考引用**\n[1] 示例",
    )
    memory = extract_analysis_memory(state)
    assert memory is not None
    assert len(memory["conclusion"]) == 500
    assert memory["conclusion"] in long_body


@pytest.mark.parametrize(
    "overrides",
    [
        {"direct_reply": True},
        {"verify_passed": False},
        {"verify_passed": None},
        {"answer": ""},
        {"answer": "   "},
        {"answer": None},
        {"answer": "   \n\n**参考引用**\n[1] 示例"},
    ],
)
def test_extract_analysis_memory_skips_ineligible_states(overrides):
    """固定回复、未通过校验、空答案或只有拼装章节时不保存记忆。"""
    assert extract_analysis_memory(_analysis_state(**overrides)) is None


def test_extract_analysis_memory_rejects_non_mapping():
    """非映射状态返回 None。"""
    assert extract_analysis_memory(None) is None  # type: ignore[arg-type]
    assert extract_analysis_memory("bad") is None  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# 上下文格式化
# ---------------------------------------------------------------------------

def _pref(key: str, content: str, **overrides):
    record = {
        "key": key,
        "content": content,
        "kind": "preference",
    }
    record.update(overrides)
    return record


def _analysis(content: str, **overrides):
    record = {
        "kind": "analysis",
        "content": content,
        "code": "601088",
        "company_name": "中国神华",
        "period": "2025-12-31",
        "question": "中国神华 ROE 是多少？",
        "citations": [{"doc_id": "doc-1", "page": 9}],
        "trace_id": "trace-1",
    }
    record.update(overrides)
    return record


def test_format_long_term_memory_builds_sections():
    """偏好与历史分析按固定结构输出，缺失可选字段时安全降级。"""
    text = format_long_term_memory(
        [
            _pref("output_format", "回答先给结论，保持简洁"),
            _pref("note:abcd1234", "主要跟踪航运运价"),
            _pref("unknown_key", "其他说明"),
        ],
        [
            _analysis("ROE 为 10.32%"),
            _analysis(
                "毛利率为 35.08%",
                company_name=None,
                code=None,
                period=None,
                question=None,
                citations=[],
                trace_id=None,
            ),
        ],
    )

    assert "用户偏好：\n- 输出格式：回答先给结论，保持简洁" in text
    assert "- 通用笔记：主要跟踪航运运价" in text
    assert "- 偏好：其他说明" in text
    assert "历史分析摘要：" in text
    assert (
        "- 中国神华(601088) 2025-12-31：问：中国神华 ROE 是多少？；"
        "结论：ROE 为 10.32%（引用：doc-1 p9；trace_id：trace-1）"
    ) in text
    assert "- 公司：结论：毛利率为 35.08%" in text


def test_format_long_term_memory_empty_inputs_and_invalid_budget():
    """无记忆或预算非正数/非法时返回空字符串。"""
    assert format_long_term_memory([], []) == ""
    assert format_long_term_memory(None, None) == ""
    assert format_long_term_memory("bad", "bad") == ""  # type: ignore[arg-type]
    assert format_long_term_memory(
        [_pref("output_format", "简洁")],
        [],
        max_tokens=0,
    ) == ""
    assert format_long_term_memory(
        [_pref("output_format", "简洁")],
        [],
        max_tokens=True,  # type: ignore[arg-type]
    ) == ""


def test_format_long_term_memory_enforces_item_limits_and_truncation():
    """偏好最多 20 条、分析最多 10 条，单条内容超长截断。"""
    preferences = [
        _pref("note:abcdef12", "内容" * 200) if index == 0 else _pref(
            f"note:{index:08d}",
            f"偏好-{index}",
        )
        for index in range(30)
    ]
    analysis = [
        _analysis(f"结论-{index}") for index in range(15)
    ]
    text = format_long_term_memory(preferences, analysis)

    assert text.count("\n- ") + (1 if text.startswith("- ") else 0) > 20
    pref_section = text.split("历史分析摘要：", 1)[0]
    analysis_section = text.split("历史分析摘要：", 1)[1]
    assert pref_section.count("\n- ") == MAX_FORMAT_PREFERENCES
    assert analysis_section.count("\n- ") == MAX_FORMAT_ANALYSIS
    # 超长偏好单条被截断并追加省略号。
    first_pref_line = pref_section.splitlines()[1]
    assert first_pref_line.endswith("…")
    assert len(first_pref_line) <= len("- 通用笔记：") + 160


def test_format_long_term_memory_respects_token_budget():
    """总上下文超过 max_tokens 时按预算截断。"""
    preferences = [
        _pref("focus_metrics", f"关注指标-{index}：" + "很长的偏好" * 20)
        for index in range(MAX_FORMAT_PREFERENCES)
    ]
    analysis = [
        _analysis("结论" * 80) for _ in range(MAX_FORMAT_ANALYSIS)
    ]
    full = format_long_term_memory(preferences, analysis, max_tokens=100000)
    assert estimate_tokens(full) > 200

    limited = format_long_term_memory(preferences, analysis, max_tokens=200)
    assert estimate_tokens(limited) <= 200
    assert limited.endswith("…（已截断）")

    default_limited = format_long_term_memory(preferences, analysis)
    assert estimate_tokens(default_limited) <= DEFAULT_LONG_TERM_MEMORY_TOKEN_BUDGET
