"""Planner 计划生成节点测试。

Planner 当前使用意图到固定计划的确定性映射，测试不访问 LLM、数据库或网络。
覆盖五类意图计划结构、工具白名单、回测降级、默认意图和返回值副本隔离。
"""

from __future__ import annotations

import pytest

import app.agent.nodes.planner as planner_module
from app.agent.nodes.planner import (
    AVAILABLE_TOOL_NAMES,
    PLAN_STEP_TYPES,
    plan,
)
from app.agent.nodes.router import DEFAULT_INTENT, RESEARCH_INTENTS


EXPECTED_TOOLS_BY_INTENT = {
    "fact": {"search_disclosures", "get_financials", "calc_metrics"},
    "compare": {"search_disclosures", "get_financials", "calc_metrics"},
    "analyze": {"search_disclosures", "get_financials", "calc_metrics"},
    "screen": {"screen_stocks", "search_disclosures"},
    "backtest": set(),
}


@pytest.mark.parametrize("intent", RESEARCH_INTENTS)
def test_plan_returns_valid_structured_plan_for_every_intent(intent):
    """五类投研意图都返回非空、字段完整且工具名合法的计划，并以 compose 收尾。"""
    result = plan({"intent": intent})

    assert isinstance(result, dict)
    assert set(result) == {"plan"}
    steps = result["plan"]
    assert isinstance(steps, list)
    assert steps

    tools: set[str] = set()
    for step in steps:
        assert set(step) == {"step", "tool", "reason"}
        assert step["step"] in PLAN_STEP_TYPES
        assert step["tool"] is None or step["tool"] in AVAILABLE_TOOL_NAMES
        assert isinstance(step["reason"], str)
        assert step["reason"].strip()
        if step["tool"] is not None:
            tools.add(step["tool"])

    assert tools == EXPECTED_TOOLS_BY_INTENT[intent]
    assert steps[-1] == {
        "step": "compose",
        "tool": None,
        "reason": steps[-1]["reason"],
    }


def test_backtest_plan_degrades_without_unimplemented_tool():
    """回测工具未实现时只生成说明能力的 compose 步骤，不伪造工具名。"""
    steps = plan({"intent": "backtest"})["plan"]

    assert len(steps) == 1
    assert steps[0]["step"] == "compose"
    assert steps[0]["tool"] is None
    assert "回测" in steps[0]["reason"]
    assert "尚未" in steps[0]["reason"]


@pytest.mark.parametrize(
    "state",
    [
        {},
        {"intent": None},
        {"intent": ""},
        {"intent": "   "},
        {"intent": "unknown"},
        {"intent": 123},
    ],
    ids=["missing", "none", "empty", "whitespace", "unknown", "int"],
)
def test_plan_defaults_to_analyze_for_missing_or_unknown_intent(state):
    """intent 缺失或不在白名单时，使用 analyze 的默认计划。"""
    assert plan(state) == plan({"intent": DEFAULT_INTENT})


@pytest.mark.parametrize(
    ("raw_intent", "expected_intent"),
    [
        ("  FACT  ", "fact"),
        ("Compare\n", "compare"),
        ("SCREEN", "screen"),
    ],
)
def test_plan_normalizes_intent_case_and_whitespace(
    raw_intent,
    expected_intent,
):
    """intent 会去除空白并转小写后再匹配计划。"""
    assert plan({"intent": raw_intent}) == plan(
        {"intent": expected_intent}
    )


def test_plan_returns_fresh_copies_and_does_not_mutate_state():
    """修改返回计划不会污染模块常量，也不会修改传入 state。"""
    state = {"intent": "fact", "question": "中国神华 2025 年营收多少？"}
    original_state = dict(state)

    first = plan(state)
    first["plan"][0]["tool"] = "tampered"
    first["plan"].append(
        {"step": "compose", "tool": None, "reason": "额外步骤"}
    )

    second = plan(state)

    assert second["plan"][0]["tool"] == "search_disclosures"
    assert len(second["plan"]) == 4
    assert state == original_state


def test_plan_accepts_reserved_codes_and_time_scope_without_changing_output():
    """预留的 codes / time_scope 字段不会影响当前静态计划，也不会被修改。"""
    state = {
        "intent": "compare",
        "codes": ["601088", "600519"],
        "time_scope": {
            "mode": "explicit",
            "years": [2025],
            "periods": ["2025-12-31"],
            "assumption": "",
        },
    }
    original_state = {
        **state,
        "codes": list(state["codes"]),
        "time_scope": {**state["time_scope"]},
    }

    result = plan(state)

    assert result == plan({"intent": "compare"})
    assert state == original_state


def test_plan_clone_preserves_optional_step_args(monkeypatch):
    """复制计划时保留并深拷贝步骤的可选 args，避免共享嵌套结构。"""
    original_step = {
        "step": "act",
        "tool": "calc_metrics",
        "reason": "预留参数测试",
        "args": {
            "codes": ["601088", "600519"],
            "periods": ["2025-12-31"],
        },
    }
    monkeypatch.setitem(
        planner_module._INTENT_PLANS,
        "fact",
        (original_step,),
    )

    result = plan({"intent": "fact"})
    returned_args = result["plan"][0]["args"]
    assert returned_args == original_step["args"]

    returned_args["codes"].append("600900")
    assert original_step["args"]["codes"] == ["601088", "600519"]
