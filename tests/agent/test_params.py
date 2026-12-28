"""参数解析节点测试。

参数解析使用确定性规则，不调用 LLM；默认最新年报期通过 monkeypatch
替换 ``_load_latest_annual_period``，测试不访问真实 DuckDB。覆盖：

1. 公司名称/股票代码识别与多家公司场景；
2. 显式年份、报告类型、默认最新年报期、筛选类不设默认期、近 N 年不展开；
3. 指标别名、去重顺序与默认全部指标；
4. 筛选条件的比较词、百分数换算与 limit；
5. 各工具 args 填充、已有 args 优先、非 act 步骤与未知工具保持不变；
6. 不修改入参 state；空问题返回空增量；
7. 在 LangGraph 最小图中 planner → parse_params → 下游可读到带参计划。
"""

from __future__ import annotations

from copy import deepcopy
from datetime import date
from typing import Any

import pytest
from langgraph.graph import END, START, StateGraph

import app.agent.nodes.params as params_module
from app.agent.nodes.params import (
    is_trend_question,
    parse_params,
    resolve_trend_time_scope,
)
from app.agent.nodes.planner import plan as plan_node
from app.agent.state import ResearchState
from app.data.pool import STOCK_ALIASES, STOCK_POOL
from app.tools.metrics import SUPPORTED_METRICS


@pytest.fixture(autouse=True)
def _stub_latest_annual_period(monkeypatch):
    """默认把最新年报期固定为 2025-12-31，避免测试访问真实数据库。"""
    monkeypatch.setattr(
        params_module,
        "_load_latest_annual_period",
        lambda: "2025-12-31",
    )


def _fact_plan() -> list[dict[str, Any]]:
    """构造最小的 fact 计划，包含 retrieve / act / compose 步骤。"""
    return [
        {
            "step": "retrieve",
            "tool": "search_disclosures",
            "reason": "检索公告/年报原文",
        },
        {
            "step": "act",
            "tool": "get_financials",
            "reason": "查询财务原始科目",
        },
        {
            "step": "act",
            "tool": "calc_metrics",
            "reason": "计算财务指标",
        },
        {
            "step": "compose",
            "tool": None,
            "reason": "生成带引用答案",
        },
    ]


def _screen_plan() -> list[dict[str, Any]]:
    """构造最小的 screen 计划。"""
    return [
        {
            "step": "act",
            "tool": "screen_stocks",
            "reason": "按条件筛选股票",
        },
        {
            "step": "compose",
            "tool": None,
            "reason": "整理筛选结果",
        },
    ]


def _step_args(result: dict[str, Any], tool: str) -> dict[str, Any]:
    """从解析结果的新计划中取出指定 act 工具的 args。"""
    for step in result["plan"]:
        if step.get("step") == "act" and step.get("tool") == tool:
            return step.get("args", {})
    raise AssertionError(f"计划中未找到 act 工具：{tool}")


def _step_args_list(result: dict[str, Any], tool: str) -> list[dict[str, Any]]:
    """从解析结果的新计划中按顺序取出指定 act 工具的所有 args。"""
    return [
        step.get("args", {})
        for step in result["plan"]
        if step.get("step") == "act" and step.get("tool") == tool
    ]


# ---------------------------------------------------------------------------
# 公司代码解析
# ---------------------------------------------------------------------------

def test_parse_company_name_to_single_code():
    """问题中出现股票池公司全称时解析出单一代码并写入 code/codes。"""
    result = parse_params(
        {
            "question": "中国神华 2025 年 ROE 是多少？",
            "intent": "fact",
            "plan": _fact_plan(),
        }
    )

    assert result["code"] == "601088"
    assert result["codes"] == ["601088"]


def test_parse_explicit_stock_code():
    """问题中直接出现 6 位股票代码时优先识别为代码。"""
    result = parse_params(
        {
            "question": "600519 2025 年 ROE 是多少？",
            "intent": "fact",
            "plan": _fact_plan(),
        }
    )

    assert result["code"] == "600519"
    assert result["codes"] == ["600519"]


def test_parse_name_and_code_of_same_company_is_deduplicated():
    """公司名称与对应代码同时出现时只保留一个代码。"""
    result = parse_params(
        {
            "question": "中国神华（601088）2025 年 ROE 是多少？",
            "intent": "fact",
            "plan": _fact_plan(),
        }
    )

    assert result["code"] == "601088"
    assert result["codes"] == ["601088"]


def test_parse_company_short_aliases():
    """公司常用简称可解析为股票池代码，同时不改变全称与代码的解析结果。"""
    cases = [
        ("神华去年卖了多少煤？", ["601088"], "601088"),
        ("长电去年发了多少电？", ["600900"], "600900"),
        ("茅台是干什么的？", ["600519"], "600519"),
        ("茅台酒去年卖了多少？", ["600519"], "600519"),
        ("京东方主要业务是什么？", ["000725"], "000725"),
        ("中石化2020年营业收入是多少？", ["600028"], "600028"),
        ("中石油2024年营业收入是多少？", ["601857"], "601857"),
        ("中铝2021年营业收入是多少？", ["601600"], "601600"),
    ]
    for question, expected_codes, expected_code in cases:
        result = parse_params(
            {
                "question": question,
                "intent": "fact",
                "plan": _fact_plan(),
            }
        )
        assert result["codes"] == expected_codes, question
        assert result["code"] == expected_code, question


def test_parse_multiple_company_aliases_in_order():
    """多个公司简称按出现顺序解析，并去重同一公司的重复简称。"""
    result = parse_params(
        {
            "question": "对比神华和长电2025年的营业收入",
            "intent": "compare",
            "plan": _fact_plan(),
        }
    )
    assert result["codes"] == ["601088", "600900"]
    assert "code" not in result

    same_company = parse_params(
        {
            "question": "贵州茅台和茅台酒2025年的营业收入对比",
            "intent": "compare",
            "plan": _fact_plan(),
        }
    )
    assert same_company["codes"] == ["600519"]
    assert same_company["code"] == "600519"


def test_stock_aliases_are_controlled_and_valid():
    """简称必须是股票池中的合法代码、至少两字且不与公司全称重复。"""
    pool_codes = {item["code"] for item in STOCK_POOL}
    pool_names = {item["name"] for item in STOCK_POOL}
    assert STOCK_ALIASES
    for alias, code in STOCK_ALIASES.items():
        assert code in pool_codes, alias
        assert len(alias) >= 2, alias
        assert alias not in pool_names, alias


def test_parse_multiple_companies_expands_plan_steps_per_code():
    """多家公司按出现顺序写入 codes，并把财务/指标步骤按公司展开。"""
    result = parse_params(
        {
            "question": "对比中国神华和贵州茅台的毛利率",
            "intent": "compare",
            "plan": _fact_plan(),
        }
    )

    assert result["codes"] == ["601088", "600519"]
    assert "code" not in result

    assert _step_args_list(result, "get_financials") == [
        {"code": "601088"},
        {"code": "600519"},
    ]
    assert _step_args_list(result, "calc_metrics") == [
        {
            "code": "601088",
            "metrics": ["gross_margin"],
            "period": "2025-12-31",
        },
        {
            "code": "600519",
            "metrics": ["gross_margin"],
            "period": "2025-12-31",
        },
    ]
    assert [(step["step"], step.get("tool")) for step in result["plan"]] == [
        ("retrieve", "search_disclosures"),
        ("act", "get_financials"),
        ("act", "get_financials"),
        ("act", "calc_metrics"),
        ("act", "calc_metrics"),
        ("compose", None),
    ]


def test_parse_three_companies_preserves_existing_args_and_forces_code():
    """三家公司按顺序展开；已有 args 保留且 code 强制为当前公司。"""
    plan = _fact_plan()
    plan[2]["args"] = {
        "metrics": ["pe"],
        "period": "2023-12-31",
        "code": "000001",
    }

    result = parse_params(
        {
            "question": (
                "对比中国神华、贵州茅台和长江电力 2025 年的 ROE，"
                "查询最近 6 期财务数据"
            ),
            "intent": "compare",
            "plan": plan,
        }
    )

    assert result["codes"] == ["601088", "600519", "600900"]
    assert "code" not in result
    assert _step_args_list(result, "get_financials") == [
        {"code": "601088", "periods": 6},
        {"code": "600519", "periods": 6},
        {"code": "600900", "periods": 6},
    ]
    assert _step_args_list(result, "calc_metrics") == [
        {
            "code": "601088",
            "metrics": ["pe"],
            "period": "2023-12-31",
        },
        {
            "code": "600519",
            "metrics": ["pe"],
            "period": "2023-12-31",
        },
        {
            "code": "600900",
            "metrics": ["pe"],
            "period": "2023-12-31",
        },
    ]
    step_tools = [(step["step"], step.get("tool")) for step in result["plan"]]
    assert step_tools == [
        ("retrieve", "search_disclosures"),
        ("act", "get_financials"),
        ("act", "get_financials"),
        ("act", "get_financials"),
        ("act", "calc_metrics"),
        ("act", "calc_metrics"),
        ("act", "calc_metrics"),
        ("compose", None),
    ]


def test_parse_falls_back_to_state_code_when_question_has_no_company():
    """问题中没有公司时沿用调用方传入的 state.code。"""
    result = parse_params(
        {
            "question": "2025 年 ROE 是多少？",
            "code": " 600519 ",
            "intent": "fact",
            "plan": _fact_plan(),
        }
    )

    assert result["code"] == "600519"
    assert result["codes"] == ["600519"]
    assert _step_args(result, "calc_metrics")["code"] == "600519"


def test_parse_falls_back_to_state_codes_for_multi_company_follow_up():
    """多轮追问省略公司名时沿用上一轮的 state.codes 并按公司展开。"""
    result = parse_params(
        {
            "question": "那它们 2025 年的毛利率呢？",
            "codes": [" 601088 ", "600900", "601088", "", None],
            "intent": "compare",
            "plan": _fact_plan(),
        }
    )

    assert result["codes"] == ["601088", "600900"]
    assert "code" not in result
    assert _step_args_list(result, "calc_metrics") == [
        {
            "code": "601088",
            "metrics": ["gross_margin"],
            "period": "2025-12-31",
        },
        {
            "code": "600900",
            "metrics": ["gross_margin"],
            "period": "2025-12-31",
        },
    ]


def test_parse_without_company_does_not_write_code_fields():
    """问题和 state 都没有公司时，不写 code/codes，工具参数也不填 code。"""
    result = parse_params(
        {
            "question": "找出 ROE 大于 10% 的股票",
            "intent": "screen",
            "plan": _screen_plan(),
        }
    )

    assert "code" not in result
    assert "codes" not in result
    screen_args = _step_args(result, "screen_stocks")
    assert "code" not in screen_args


# ---------------------------------------------------------------------------
# 时间范围解析
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    ("question", "expected_period"),
    [
        ("中国神华 2025 年 ROE 是多少？", "2025-12-31"),
        ("中国神华 2025 年度 ROE 是多少？", "2025-12-31"),
        ("中国神华 2025 年一季报 ROE 是多少？", "2025-03-31"),
        ("中国神华 2025 年半年报 ROE 是多少？", "2025-06-30"),
        ("中国神华 2025 年中报 ROE 是多少？", "2025-06-30"),
        ("中国神华 2025 年三季报 ROE 是多少？", "2025-09-30"),
    ],
)
def test_parse_explicit_year_and_report_type(question, expected_period):
    """显式年份按报告类型映射到对应报告期，默认按年报 12-31。"""
    result = parse_params({"question": question, "intent": "fact"})

    assert result["time_scope"] == {
        "mode": "explicit",
        "years": [2025],
        "periods": [expected_period],
        "assumption": "",
    }


def test_parse_default_latest_annual_period_with_assumption():
    """非筛选问题未指定时间时默认使用最新年报期，并记录口径说明。"""
    result = parse_params(
        {
            "question": "中国神华的盈利能力怎么样？",
            "intent": "analyze",
            "plan": _fact_plan(),
        }
    )

    assert result["time_scope"] == {
        "mode": "latest_annual",
        "years": [2025],
        "periods": ["2025-12-31"],
        "assumption": "未指定时间范围，默认使用最新年报期 2025-12-31",
    }
    assert _step_args(result, "calc_metrics")["period"] == "2025-12-31"


def test_parse_default_latest_annual_skipped_when_db_unavailable(monkeypatch):
    """无法取得最新年报期时不写 time_scope，不中断参数解析。"""
    monkeypatch.setattr(
        params_module,
        "_load_latest_annual_period",
        lambda: None,
    )

    result = parse_params(
        {
            "question": "中国神华的盈利能力怎么样？",
            "intent": "analyze",
            "plan": _fact_plan(),
        }
    )

    assert "time_scope" not in result
    assert "period" not in _step_args(result, "calc_metrics")


def test_parse_screen_without_year_uses_tool_default_period():
    """筛选类问题未指定年份时不设默认时间范围，也不给工具传 period。"""
    result = parse_params(
        {
            "question": "找出 ROE 大于 10% 的股票",
            "intent": "screen",
            "plan": _screen_plan(),
        }
    )

    assert "time_scope" not in result
    assert "period" not in _step_args(result, "screen_stocks")


def test_parse_screen_with_explicit_year_sets_period():
    """筛选类问题显式给出年份时，按对应年报期筛选。"""
    result = parse_params(
        {
            "question": "找出 2025 年 ROE 大于 10% 的股票",
            "intent": "screen",
            "plan": _screen_plan(),
        }
    )

    assert result["time_scope"]["mode"] == "explicit"
    assert result["time_scope"]["periods"] == ["2025-12-31"]
    assert _step_args(result, "screen_stocks")["period"] == "2025-12-31"


@pytest.mark.parametrize(
    ("question", "expected_mode", "expected_years"),
    [
        ("分析中国神华近 5 年 ROE 走势", "recent", [2021, 2022, 2023, 2024, 2025]),
        ("对比中国神华 2021-2025 年 ROE", "range", [2021, 2022, 2023, 2024, 2025]),
        ("中国神华 2023 年和 2024 年 ROE 分别是多少？", "range", [2023, 2024]),
    ],
    ids=["recent-years", "year-range", "multiple-years"],
)
def test_parse_multiple_or_range_years_expands_annual_scope(
    question,
    expected_mode,
    expected_years,
):
    """多年度区间/近 N 年/多个显式年份展开为按年升序的年报范围。"""
    result = parse_params({"question": question, "intent": "analyze"})

    assert result["time_scope"] == {
        "mode": expected_mode,
        "years": expected_years,
        "periods": [f"{year}-12-31" for year in expected_years],
        "assumption": "",
    }


@pytest.mark.parametrize(
    ("question", "expected"),
    [
        ("中国神华 2025 年 ROE 是多少？", False),
        ("中国神华 2025 年 ROE 同比变化是多少？", False),
        ("分析中国神华近 5 年 ROE 走势", True),
        ("对比中国神华 2021-2025 年 ROE", True),
        ("中国神华 2023 年和 2024 年 ROE 分别是多少？", True),
        ("中国神华上市以来历年的 ROE 表现", True),
        ("分析中国神华 ROE 趋势", True),
        ("分析中国神华近三年 ROE", True),
    ],
)
def test_is_trend_question_detection(question, expected):
    """趋势识别覆盖趋势词、区间、近 N 年和多显式年份，不误判单期问题。"""
    assert is_trend_question(question) is expected


def test_is_trend_question_excludes_screen_and_backtest():
    """选股/回测意图即使含“近 N 年”也不走趋势工具。"""
    question = "找出近 5 年 ROE 大于 10% 的股票"
    assert is_trend_question(question, "screen") is False
    assert is_trend_question(question, "backtest") is False


def test_parse_trend_question_without_time_defaults_to_recent_three_years():
    """趋势问题未指定时间时默认最近 3 个年报期，并写入口径说明。"""
    result = parse_params(
        {
            "question": "分析中国神华的 ROE 趋势",
            "intent": "analyze",
            "plan": _fact_plan(),
        }
    )

    assert result["time_scope"]["mode"] == "trend_default"
    assert result["time_scope"]["years"] == [2023, 2024, 2025]
    assert result["time_scope"]["periods"] == [
        "2023-12-31",
        "2024-12-31",
        "2025-12-31",
    ]
    assert "最近 3 个年报期" in result["time_scope"]["assumption"]
    assert "2023-2025" in result["time_scope"]["assumption"]


def test_parse_single_explicit_year_with_trend_keyword_keeps_explicit():
    """单个显式年份优先于趋势默认三年，不被默认口径覆盖。"""
    result = parse_params(
        {
            "question": "分析中国神华 2025 年 ROE 趋势",
            "intent": "analyze",
        }
    )

    assert result["time_scope"] == {
        "mode": "explicit",
        "years": [2025],
        "periods": ["2025-12-31"],
        "assumption": "",
    }


def test_parse_chinese_recent_years():
    """“近三年”等中文数字写法按最新年报期倒推。"""
    result = parse_params(
        {
            "question": "中国神华近三年 ROE 走势",
            "intent": "analyze",
        }
    )

    assert result["time_scope"]["mode"] == "recent"
    assert result["time_scope"]["years"] == [2023, 2024, 2025]


def test_parse_open_year_scope_uses_available_annual_years(monkeypatch):
    """上市以来/历年等开放范围使用财务表可用年报年份，多公司传交集参数。"""
    seen_codes: list[list[str] | None] = []

    def _fake_available_years(codes=None):
        seen_codes.append(codes)
        return [2020, 2021, 2022, 2023, 2024, 2025]

    monkeypatch.setattr(
        params_module,
        "_load_available_annual_years",
        _fake_available_years,
    )

    result = parse_params(
        {
            "question": "对比中国神华和贵州茅台上市以来 ROE 走势",
            "intent": "compare",
        }
    )

    assert seen_codes == [["601088", "600519"]]
    assert result["time_scope"] == {
        "mode": "open",
        "years": [2020, 2021, 2022, 2023, 2024, 2025],
        "periods": [f"{year}-12-31" for year in range(2020, 2026)],
        "assumption": "",
    }


def test_resolve_reversed_year_range_returns_none():
    """起止年份倒置的区间视为非法，不展开时间范围。"""
    assert resolve_trend_time_scope("对比中国神华 2025-2021 年 ROE") is None


def test_resolve_year_range_caps_at_twelve_periods():
    """超过 12 年的区间保留最近 12 个年报期并说明截断。"""
    result = resolve_trend_time_scope("中国神华 2010-2025 年 ROE 走势")

    assert result["mode"] == "range"
    assert result["years"] == list(range(2014, 2026))
    assert len(result["periods"]) == 12
    assert "12 期上限" in result["assumption"]


def test_parse_trend_range_ignored_for_screen_and_backtest():
    """选股与回测/因子查询不启用多年度趋势展开。"""
    screen = parse_params(
        {
            "question": "找出近 5 年 ROE 大于 10% 的股票",
            "intent": "screen",
            "plan": _screen_plan(),
        }
    )
    assert "time_scope" not in screen

    factor = parse_params(
        {
            "question": "贵州茅台 2021-2025 年动量因子是多少？",
            "intent": "backtest",
            "plan": _backtest_plan("calc_factors"),
        }
    )
    assert "time_scope" not in factor


# ---------------------------------------------------------------------------
# 指标解析
# ---------------------------------------------------------------------------

def test_parse_metric_aliases_in_first_seen_order_and_deduplicated():
    """指标别名映射为标准名，按首次出现顺序去重。"""
    result = parse_params(
        {
            "question": "分析中国神华 2025 年毛利率、ROE 和 ROE 变化",
            "intent": "analyze",
            "plan": _fact_plan(),
        }
    )

    assert _step_args(result, "calc_metrics")["metrics"] == [
        "gross_margin",
        "roe",
    ]


def test_parse_defaults_to_all_supported_metrics_when_none_mentioned():
    """问题未提到指标时，calc_metrics 默认使用全部支持指标。"""
    result = parse_params(
        {
            "question": "中国神华 2025 年营收多少？",
            "intent": "fact",
            "plan": _fact_plan(),
        }
    )

    assert _step_args(result, "calc_metrics")["metrics"] == list(
        SUPPORTED_METRICS
    )


# ---------------------------------------------------------------------------
# 筛选条件解析
# ---------------------------------------------------------------------------

def test_parse_screen_filters_and_limit():
    """解析多个筛选条件、百分数换算以及前 N 只限制。"""
    result = parse_params(
        {
            "question": "找出 ROE 大于 10%、PE 小于 20 的股票，前 5 只",
            "intent": "screen",
            "plan": _screen_plan(),
        }
    )

    assert _step_args(result, "screen_stocks") == {
        "filters": [
            {"metric": "roe", "op": ">", "value": 0.1},
            {"metric": "pe", "op": "<", "value": 20.0},
        ],
        "limit": 5,
    }


@pytest.mark.parametrize(
    ("condition", "expected_filter"),
    [
        ("ROE 大于 10%", {"metric": "roe", "op": ">", "value": 0.1}),
        ("ROE 不低于 10%", {"metric": "roe", "op": ">=", "value": 0.1}),
        ("ROE 10% 以上", {"metric": "roe", "op": ">=", "value": 0.1}),
        ("毛利率 30% 以上", {"metric": "gross_margin", "op": ">=", "value": 0.3}),
        ("PE 低于 20", {"metric": "pe", "op": "<", "value": 20.0}),
        ("PE 不超过 20", {"metric": "pe", "op": "<=", "value": 20.0}),
        ("PE 20 以下", {"metric": "pe", "op": "<=", "value": 20.0}),
        ("PB 等于 2", {"metric": "pb", "op": "==", "value": 2.0}),
        ("PB 不等于 2", {"metric": "pb", "op": "!=", "value": 2.0}),
    ],
)
def test_parse_filter_operators(condition, expected_filter):
    """常见比较词和后缀写法映射为工具层比较符，比率类指标 % 换算为小数。"""
    result = parse_params(
        {
            "question": f"筛选 {condition} 的股票",
            "intent": "screen",
            "plan": _screen_plan(),
        }
    )

    assert _step_args(result, "screen_stocks")["filters"] == [expected_filter]


def test_parse_screen_without_filters_leaves_args_empty():
    """未识别到筛选条件时不造参数，由工具校验失败后降级。"""
    result = parse_params(
        {
            "question": "帮我筛选一下股票",
            "intent": "screen",
            "plan": _screen_plan(),
        }
    )

    assert "args" not in result["plan"][0]


@pytest.mark.parametrize(
    ("question", "expected_limit"),
    [
        ("找出 ROE 大于 10% 的股票，前 10 只", 10),
        ("找出 ROE 大于 10% 的股票 top 8", 8),
        ("找出 ROE 大于 10% 的股票 limit=6", 6),
    ],
)
def test_parse_screen_limit_variants(question, expected_limit):
    """支持“前 N 只 / top N / limit=N”三种数量写法。"""
    result = parse_params(
        {
            "question": question,
            "intent": "screen",
            "plan": _screen_plan(),
        }
    )

    assert _step_args(result, "screen_stocks")["limit"] == expected_limit


# ---------------------------------------------------------------------------
# 计划 args 填充与状态保护
# ---------------------------------------------------------------------------

def test_parse_fills_get_financials_periods_when_mentioned():
    """问题提到“最近 N 期”时填充 get_financials 的 periods 参数。"""
    result = parse_params(
        {
            "question": "查询中国神华最近 6 期财务数据",
            "intent": "fact",
            "plan": _fact_plan(),
        }
    )

    assert _step_args(result, "get_financials") == {
        "code": "601088",
        "periods": 6,
    }


def test_parse_get_financials_omits_periods_by_default():
    """未提到期数时不传 periods，使用 get_financials 默认值。"""
    result = parse_params(
        {
            "question": "中国神华 2025 年营收多少？",
            "intent": "fact",
            "plan": _fact_plan(),
        }
    )

    assert _step_args(result, "get_financials") == {"code": "601088"}


def test_parse_existing_step_args_take_precedence():
    """计划步骤已有 args 时优先保留，解析结果只补充缺失字段。"""
    plan = [
        {
            "step": "act",
            "tool": "calc_metrics",
            "reason": "指标计算",
            "args": {"metrics": ["pe"], "period": "2023-12-31"},
        }
    ]

    result = parse_params(
        {
            "question": "中国神华 2025 年 ROE 是多少？",
            "intent": "fact",
            "plan": plan,
        }
    )

    assert result["plan"][0]["args"] == {
        "code": "601088",
        "metrics": ["pe"],
        "period": "2023-12-31",
    }


def test_parse_keeps_non_act_and_unknown_tool_steps_unchanged():
    """非 act 步骤与未知工具步骤保持原样，不添加 args。"""
    plan = [
        {
            "step": "retrieve",
            "tool": "search_disclosures",
            "reason": "检索",
        },
        {
            "step": "act",
            "tool": "unknown_tool",
            "reason": "未注册工具占位",
        },
        {
            "step": "compose",
            "tool": None,
            "reason": "生成答案",
        },
    ]

    result = parse_params(
        {
            "question": "中国神华 2025 年 ROE 是多少？",
            "intent": "analyze",
            "plan": plan,
        }
    )

    assert result["plan"] == plan
    assert all("args" not in step for step in result["plan"])


def test_parse_does_not_mutate_input_state_or_plan():
    """解析过程不修改传入的 state 和计划步骤。"""
    plan = _fact_plan()
    state = {
        "question": "中国神华 2025 年 ROE 和毛利率是多少？",
        "intent": "fact",
        "plan": plan,
        "code": "601088",
    }
    original_state = deepcopy(state)

    parse_params(state)

    assert state == original_state


@pytest.mark.parametrize(
    "state",
    [{}, {"question": None}, {"question": ""}, {"question": "   "}],
    ids=["missing", "none", "empty", "whitespace"],
)
def test_parse_returns_empty_update_for_missing_or_blank_question(state):
    """问题缺失或空白时返回空增量，不改动状态。"""
    assert parse_params(state) == {}


# ---------------------------------------------------------------------------
# LangGraph 集成
# ---------------------------------------------------------------------------

def test_parse_params_node_in_graph_after_planner():
    """planner → parse_params → 下游节点可读取带 args 的计划与时间范围。"""
    captured: dict[str, Any] = {}

    def downstream(state: ResearchState) -> dict[str, Any]:
        captured["plan"] = state["plan"]
        captured["code"] = state["code"]
        captured["time_scope"] = state["time_scope"]
        return {"answer": "下游节点已读取参数"}

    graph = StateGraph(ResearchState)
    graph.add_node("planner", plan_node)
    graph.add_node("parse_params", parse_params)
    graph.add_node("downstream", downstream)
    graph.add_edge(START, "planner")
    graph.add_edge("planner", "parse_params")
    graph.add_edge("parse_params", "downstream")
    graph.add_edge("downstream", END)

    result = graph.compile().invoke(
        {
            "question": "中国神华 2025 年 ROE 和毛利率是多少？",
            "intent": "fact",
        }
    )

    calc_step = next(
        step for step in captured["plan"] if step.get("tool") == "calc_metrics"
    )
    financials_step = next(
        step for step in captured["plan"] if step.get("tool") == "get_financials"
    )
    assert calc_step["args"] == {
        "code": "601088",
        "metrics": ["roe", "gross_margin"],
        "period": "2025-12-31",
    }
    assert financials_step["args"] == {"code": "601088"}
    assert captured["code"] == "601088"
    assert captured["time_scope"]["periods"] == ["2025-12-31"]
    assert result["answer"] == "下游节点已读取参数"


# ---------------------------------------------------------------------------
# 回测与因子参数解析
# ---------------------------------------------------------------------------

def _backtest_plan(tool: str = "run_factor_backtest") -> list[dict[str, Any]]:
    """构造最小的回测/因子计划。"""
    return [
        {
            "step": "act",
            "tool": tool,
            "reason": "因子或回测工具",
        },
        {
            "step": "compose",
            "tool": None,
            "reason": "总结结果",
        },
    ]


@pytest.mark.parametrize(
    ("question", "expected_factor"),
    [
        ("按动量因子回测一下", "momentum"),
        ("按价值策略回测", "value"),
        ("用 ROE 因子做回测", "quality"),
        ("按质量因子回测", "quality"),
        ("回测一下全部股票", None),
    ],
)
def test_parse_backtest_factor_aliases(question, expected_factor):
    """回测问题中的因子别名映射为首个标准因子名；未提到时不传。"""
    result = parse_params(
        {
            "question": question,
            "intent": "backtest",
            "plan": _backtest_plan(),
        }
    )
    args = _step_args(result, "run_factor_backtest")
    if expected_factor is None:
        assert "factor" not in args
    else:
        assert args["factor"] == expected_factor


@pytest.mark.parametrize(
    ("question", "expected_dates"),
    [
        (
            "回测 2024-01-01 到 2025-12-31",
            {"start_date": "2024-01-01", "end_date": "2025-12-31"},
        ),
        (
            "回测 2023年到2025年",
            {"start_date": "2023-01-01", "end_date": "2025-12-31"},
        ),
        (
            "回测 2023-2025年",
            {"start_date": "2023-01-01", "end_date": "2025-12-31"},
        ),
        (
            "回测 2025年",
            {"start_date": "2025-01-01", "end_date": "2025-12-31"},
        ),
        ("回测一下", {}),
    ],
)
def test_parse_backtest_date_ranges(question, expected_dates):
    """显式日期区间、年份区间、单一年份与缺省日期解析正确。"""
    result = parse_params(
        {
            "question": question,
            "intent": "backtest",
            "plan": _backtest_plan(),
        }
    )
    args = _step_args(result, "run_factor_backtest")
    for key in ("start_date", "end_date"):
        if key in expected_dates:
            assert args[key] == expected_dates[key]
        else:
            assert key not in args


def test_parse_backtest_recent_years_and_top_n(monkeypatch):
    """近 N 年按当前日期往前推，持仓数量复用前 N 只解析。"""
    monkeypatch.setattr(
        params_module,
        "_today",
        lambda: date(2026, 12, 26),
    )
    result = parse_params(
        {
            "question": "按动量因子回测近3年，每月选前5只",
            "intent": "backtest",
            "plan": _backtest_plan(),
        }
    )
    args = _step_args(result, "run_factor_backtest")
    assert args == {
        "factor": "momentum",
        "top_n": 5,
        "start_date": "2023-12-26",
    }
    # 回测执行计划不套用默认最新年报期。
    assert "time_scope" not in result


def test_parse_backtest_ignores_default_latest_annual_and_multi_company_expansion():
    """回测不设默认年报口径，也不会按公司展开或填充 code。"""
    result = parse_params(
        {
            "question": "贵州茅台和五粮液按价值因子回测2025年",
            "intent": "backtest",
            "plan": _backtest_plan(),
        }
    )
    assert len(result["plan"]) == 2
    args = _step_args(result, "run_factor_backtest")
    assert args == {
        "factor": "value",
        "start_date": "2025-01-01",
        "end_date": "2025-12-31",
    }
    assert result["codes"] == ["600519", "000858"]
    assert "code" not in result
    assert "time_scope" not in result


def test_parse_single_factor_tool_args_with_explicit_and_default_dates():
    """单公司因子查询解析 code / factors / 显式年份 as_of；无年份不设默认口径。"""
    explicit = parse_params(
        {
            "question": "贵州茅台 2025 年动量、价值和质量因子是多少？",
            "intent": "backtest",
            "plan": _backtest_plan("calc_factors"),
        }
    )
    assert _step_args(explicit, "calc_factors") == {
        "code": "600519",
        "factors": ["momentum", "value", "quality"],
        "as_of": "2025-12-31",
    }
    assert explicit["time_scope"]["periods"] == ["2025-12-31"]

    default_date = parse_params(
        {
            "question": "贵州茅台动量因子是多少？",
            "intent": "backtest",
            "plan": _backtest_plan("calc_factors"),
        }
    )
    assert _step_args(default_date, "calc_factors") == {
        "code": "600519",
        "factors": ["momentum"],
    }
    assert "time_scope" not in default_date


def test_parse_factor_panel_args_and_multi_company_codes():
    """泛因子查询与多公司因子面板的 args 解析。"""
    generic = parse_params(
        {
            "question": "各股票动量因子排名情况如何？",
            "intent": "backtest",
            "plan": _backtest_plan("calc_factor_panel"),
        }
    )
    assert _step_args(generic, "calc_factor_panel") == {
        "factors": ["momentum"]
    }

    multi = parse_params(
        {
            "question": "贵州茅台和五粮液 2025 年的动量因子分别是多少？",
            "intent": "backtest",
            "plan": _backtest_plan("calc_factor_panel"),
        }
    )
    assert _step_args(multi, "calc_factor_panel") == {
        "factors": ["momentum"],
        "as_of": "2025-12-31",
        "codes": ["600519", "000858"],
    }


def test_parse_backtest_existing_step_args_take_precedence():
    """计划步骤已有 args 优先于问题解析结果。"""
    plan = _backtest_plan()
    plan[0]["args"] = {"factor": "quality", "top_n": 7}
    result = parse_params(
        {
            "question": "按动量因子回测2025年，前3只",
            "intent": "backtest",
            "plan": plan,
        }
    )
    assert _step_args(result, "run_factor_backtest") == {
        "factor": "quality",
        "top_n": 7,
        "start_date": "2025-01-01",
        "end_date": "2025-12-31",
    }


# ---------------------------------------------------------------------------
# 多年度趋势计划参数填充
# ---------------------------------------------------------------------------

def _trend_plan() -> list[dict[str, Any]]:
    """构造趋势问题的最小计划，包含 retrieve / calc_metrics_series / compose。"""
    return [
        {
            "step": "retrieve",
            "tool": "search_disclosures",
            "reason": "检索多年度公告/年报原文",
        },
        {
            "step": "act",
            "tool": "calc_metrics_series",
            "reason": "计算多年度指标序列与趋势摘要",
        },
        {
            "step": "compose",
            "tool": None,
            "reason": "生成带引用答案",
        },
    ]


def test_parse_trend_plan_fills_series_args_with_recent_periods():
    """趋势问题把指标与年份倒推得到的 periods 填入 calc_metrics_series。"""
    result = parse_params(
        {
            "question": "分析中国神华近 5 年 ROE 走势",
            "intent": "analyze",
            "plan": _trend_plan(),
        }
    )

    assert result["time_scope"]["mode"] == "recent"
    assert _step_args(result, "calc_metrics_series") == {
        "code": "601088",
        "metrics": ["roe"],
        "periods": [
            "2021-12-31",
            "2022-12-31",
            "2023-12-31",
            "2024-12-31",
            "2025-12-31",
        ],
    }


def test_parse_trend_plan_without_explicit_time_uses_default_three_years():
    """趋势问题未指定时间时使用默认近 3 个年报期。"""
    result = parse_params(
        {
            "question": "分析中国神华的 ROE 趋势",
            "intent": "analyze",
            "plan": _trend_plan(),
        }
    )

    assert result["time_scope"]["mode"] == "trend_default"
    args = _step_args(result, "calc_metrics_series")
    assert args["code"] == "601088"
    assert args["metrics"] == ["roe"]
    assert args["periods"] == [
        "2023-12-31",
        "2024-12-31",
        "2025-12-31",
    ]


def test_parse_multi_company_trend_expands_series_step_per_company():
    """多公司趋势计划中 calc_metrics_series 按公司展开并共享同一组 periods。"""
    result = parse_params(
        {
            "question": "对比中国神华和贵州茅台 2021-2025 年的 ROE 变化趋势",
            "intent": "compare",
            "plan": _trend_plan(),
        }
    )

    assert result["codes"] == ["601088", "600519"]
    assert "code" not in result
    assert _step_args_list(result, "calc_metrics_series") == [
        {
            "code": "601088",
            "metrics": ["roe"],
            "periods": [
                "2021-12-31",
                "2022-12-31",
                "2023-12-31",
                "2024-12-31",
                "2025-12-31",
            ],
        },
        {
            "code": "600519",
            "metrics": ["roe"],
            "periods": [
                "2021-12-31",
                "2022-12-31",
                "2023-12-31",
                "2024-12-31",
                "2025-12-31",
            ],
        },
    ]
    assert [(step["step"], step.get("tool")) for step in result["plan"]] == [
        ("retrieve", "search_disclosures"),
        ("act", "calc_metrics_series"),
        ("act", "calc_metrics_series"),
        ("compose", None),
    ]


def test_parse_trend_plan_without_metrics_uses_all_supported_metrics():
    """趋势问题未提指标时，calc_metrics_series 使用全部支持指标。"""
    result = parse_params(
        {
            "question": "分析中国神华 2021-2025 年的财务趋势",
            "intent": "analyze",
            "plan": _trend_plan(),
        }
    )

    args = _step_args(result, "calc_metrics_series")
    assert args["metrics"] == list(SUPPORTED_METRICS)
    assert args["periods"] == [
        "2021-12-31",
        "2022-12-31",
        "2023-12-31",
        "2024-12-31",
        "2025-12-31",
    ]
