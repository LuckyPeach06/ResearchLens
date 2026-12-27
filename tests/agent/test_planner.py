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
    "backtest": {"run_factor_backtest"},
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


def test_backtest_plan_uses_run_factor_backtest_for_execution_questions():
    """含回测执行词的问题规划为 run_factor_backtest → compose。"""
    steps = plan(
        {"intent": "backtest", "question": "按动量因子每月选前 3 只股票回测一下"}
    )["plan"]

    assert [step["step"] for step in steps] == ["act", "compose"]
    assert steps[0]["tool"] == "run_factor_backtest"
    assert "回测" in steps[0]["reason"]
    assert steps[1]["tool"] is None


def test_backtest_plan_defaults_to_run_factor_backtest_without_question():
    """缺少问题时 backtest 意图默认执行 run_factor_backtest。"""
    steps = plan({"intent": "backtest"})["plan"]

    assert len(steps) == 2
    assert steps[0]["step"] == "act"
    assert steps[0]["tool"] == "run_factor_backtest"
    assert steps[-1]["step"] == "compose"


def test_backtest_plan_uses_calc_factors_for_single_company_query():
    """单公司因子问题规划为 calc_factors → compose。"""
    steps = plan(
        {"intent": "backtest", "question": "贵州茅台 2025 年动量因子是多少？"}
    )["plan"]

    assert [step["step"] for step in steps] == ["act", "compose"]
    assert steps[0]["tool"] == "calc_factors"
    assert steps[0]["reason"]


def test_backtest_plan_uses_calc_factor_panel_for_generic_factor_query():
    """泛因子问题（未点名公司、非回测执行）规划为 calc_factor_panel。"""
    steps = plan(
        {"intent": "backtest", "question": "各股票动量因子排名情况如何？"}
    )["plan"]

    assert [step["step"] for step in steps] == ["act", "compose"]
    assert steps[0]["tool"] == "calc_factor_panel"

    # 同时点名多家公司时同样走横截面因子面板。
    multi = plan(
        {
            "intent": "backtest",
            "question": "贵州茅台和五粮液的价值因子分别是多少？",
        }
    )["plan"]
    assert multi[0]["tool"] == "calc_factor_panel"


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


# ---------------------------------------------------------------------------
# 多年度趋势计划
# ---------------------------------------------------------------------------

def test_planner_includes_calc_metrics_series_tool():
    """工具白名单包含多年度趋势工具。"""
    assert "calc_metrics_series" in AVAILABLE_TOOL_NAMES


@pytest.mark.parametrize(
    "question",
    [
        "分析中国神华近 5 年 ROE 走势",
        "对比中国神华 2021-2025 年 ROE",
        "中国神华 2023 年和 2024 年 ROE 分别是多少？",
        "分析中国神华的 ROE 趋势",
    ],
)
def test_trend_questions_plan_retrieve_series_compose(question):
    """趋势问题规划为 retrieve → calc_metrics_series → compose。"""
    steps = plan({"intent": "analyze", "question": question})["plan"]

    assert [(step["step"], step["tool"]) for step in steps] == [
        ("retrieve", "search_disclosures"),
        ("act", "calc_metrics_series"),
        ("compose", None),
    ]
    assert all(step["reason"].strip() for step in steps)


def test_screen_plan_ignores_multi_year_trend_detection():
    """选股问题即使含“近 5 年”也保持屏幕筛选计划，不走趋势工具。"""
    steps = plan(
        {
            "intent": "screen",
            "question": "找出近 5 年 ROE 大于 15% 的股票",
        }
    )["plan"]

    tools = [step["tool"] for step in steps]
    assert "screen_stocks" in tools
    assert "calc_metrics_series" not in tools


def test_backtest_factor_plan_ignores_multi_year_trend_detection():
    """回测/因子问题含年份区间时仍走因子或回测计划，不走趋势工具。"""
    steps = plan(
        {
            "intent": "backtest",
            "question": "贵州茅台 2021-2025 年动量因子是多少？",
        }
    )["plan"]

    assert [step["tool"] for step in steps] == ["calc_factors", None]
