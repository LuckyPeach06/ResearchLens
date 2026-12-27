"""Act 节点测试。

通过 monkeypatch 替换工具注册表中的工具函数，测试不访问 DuckDB、Qdrant
或网络。覆盖：

1. 只执行 act 步骤且按顺序调用，成功记录完整 ToolResult 字段；
2. 与 planner / 参数解析节点衔接时工具收到解析后的参数；
3. 未知工具记录 error，不抛异常并写入失败提示；
4. 参数错误、运行期错误、超时和其他异常记录 error 后继续执行后续步骤；
5. 部分失败与全部失败的 notices 文案，全部成功或无 act 步骤无提示；
6. 缺失 args 按空参数调用，由工具报错并被记录；
7. 不修改入参 state；
8. 在 LangGraph 最小图中，下游节点可读取 tool_results 与 notices。
"""

from __future__ import annotations

from copy import deepcopy
from typing import Any

import pytest
from langgraph.graph import END, START, StateGraph

import app.agent.nodes.act as act_module
from app.agent.nodes.act import (
    ACT_TOOL_REGISTRY,
    ALL_FAILED_NOTICE_TEMPLATE,
    PARTIAL_FAILURE_NOTICE_TEMPLATE,
    act,
)
from app.agent.nodes.params import parse_params
from app.agent.nodes.planner import plan as plan_node
from app.agent.state import ResearchState
from app.tools.guard import ToolTimeoutError


TOOL_RESULT_FIELDS = {
    "tool",
    "code",
    "period",
    "args",
    "result",
    "status",
    "error",
    "duration_ms",
}


# ---------------------------------------------------------------------------
# 正常执行
# ---------------------------------------------------------------------------

def test_act_executes_all_act_steps_in_order_and_records_results(monkeypatch):
    """按计划顺序执行全部 act 步骤，记录完整 ToolResult 且不修改入参 state。"""
    calls: list[tuple[str, dict[str, Any]]] = []

    def fake_get_financials(**kwargs: Any) -> dict[str, Any]:
        calls.append(("get_financials", kwargs))
        return {
            "code": "601088",
            "company_name": "中国神华",
            "periods": [{"period": "2025-12-31", "revenue": 1.0}],
        }

    def fake_calc_metrics(**kwargs: Any) -> dict[str, Any]:
        calls.append(("calc_metrics", kwargs))
        return {
            "code": "601088",
            "period": "2025-12-31",
            "metrics": {"roe": {"value": 0.12}},
        }

    monkeypatch.setitem(
        ACT_TOOL_REGISTRY, "get_financials", fake_get_financials
    )
    monkeypatch.setitem(ACT_TOOL_REGISTRY, "calc_metrics", fake_calc_metrics)

    plan = [
        {
            "step": "retrieve",
            "tool": "search_disclosures",
            "reason": "检索公告",
        },
        {
            "step": "act",
            "tool": "get_financials",
            "reason": "查询财务原始科目",
            "args": {"code": "601088", "periods": 1},
        },
        {
            "step": "act",
            "tool": "calc_metrics",
            "reason": "计算 ROE",
            "args": {
                "code": "601088",
                "metrics": ["roe"],
                "period": "2025-12-31",
            },
        },
        {
            "step": "compose",
            "tool": None,
            "reason": "生成带引用答案",
        },
    ]
    state = {"question": "中国神华 2025 年 ROE 是多少？", "plan": plan}
    original_state = deepcopy(state)

    result = act(state)

    assert set(result) == {"tool_results"}
    assert calls == [
        ("get_financials", {"code": "601088", "periods": 1}),
        (
            "calc_metrics",
            {
                "code": "601088",
                "metrics": ["roe"],
                "period": "2025-12-31",
            },
        ),
    ]

    tool_results = result["tool_results"]
    assert len(tool_results) == 2
    for item in tool_results:
        assert set(item) == TOOL_RESULT_FIELDS
        assert item["status"] == "ok"
        assert item["error"] is None
        assert isinstance(item["duration_ms"], float)
        assert item["duration_ms"] >= 0.0

    assert tool_results[0]["tool"] == "get_financials"
    assert tool_results[0]["code"] == "601088"
    assert tool_results[0]["period"] is None
    assert tool_results[0]["args"] == {"code": "601088", "periods": 1}
    assert tool_results[0]["result"] == {
        "code": "601088",
        "company_name": "中国神华",
        "periods": [{"period": "2025-12-31", "revenue": 1.0}],
    }

    assert tool_results[1]["tool"] == "calc_metrics"
    assert tool_results[1]["code"] == "601088"
    assert tool_results[1]["period"] == "2025-12-31"
    assert tool_results[1]["args"] == {
        "code": "601088",
        "metrics": ["roe"],
        "period": "2025-12-31",
    }
    assert tool_results[1]["result"] == {
        "code": "601088",
        "period": "2025-12-31",
        "metrics": {"roe": {"value": 0.12}},
    }

    assert state == original_state


# ---------------------------------------------------------------------------
# 未知工具与异常降级
# ---------------------------------------------------------------------------

def test_act_unknown_tool_records_error_and_all_failed_notice():
    """未知工具不调用任何函数，记录 error 并写入全部失败提示。"""
    plan = [
        {
            "step": "act",
            "tool": "unknown_tool",
            "reason": "未注册工具占位",
            "args": {"factor": "momentum"},
        }
    ]

    result = act({"plan": plan})

    tool_result = result["tool_results"][0]
    assert tool_result["tool"] == "unknown_tool"
    assert tool_result["status"] == "error"
    assert tool_result["result"] is None
    assert tool_result["error"] == "工具未注册：unknown_tool"
    assert tool_result["duration_ms"] == 0.0
    assert tool_result["args"] == {"factor": "momentum"}
    assert tool_result["code"] is None
    assert tool_result["period"] is None
    assert result["notices"] == [
        ALL_FAILED_NOTICE_TEMPLATE.format(tools="unknown_tool")
    ]


@pytest.mark.parametrize(
    ("exc", "expected_error_fragment"),
    [
        (
            ValueError("参数不合法：metrics 不能为空"),
            "参数不合法：metrics 不能为空",
        ),
        (RuntimeError("数据库连接失败"), "数据库连接失败"),
        (ToolTimeoutError("calc_metrics", 10.0), "工具调用超时"),
        (ZeroDivisionError("division by zero"), "division by zero"),
    ],
    ids=["value-error", "runtime-error", "timeout", "unexpected-error"],
)
def test_act_records_tool_exception_and_continues(
    monkeypatch,
    exc,
    expected_error_fragment,
):
    """工具异常记录为 error 且不中断后续 act 步骤，写入部分失败提示。"""

    def failing_tool(**kwargs: Any) -> dict[str, Any]:
        raise exc

    def succeeding_tool(**kwargs: Any) -> list[dict[str, Any]]:
        return [{"code": "601088", "company_name": "中国神华"}]

    monkeypatch.setitem(ACT_TOOL_REGISTRY, "calc_metrics", failing_tool)
    monkeypatch.setitem(ACT_TOOL_REGISTRY, "screen_stocks", succeeding_tool)

    plan = [
        {
            "step": "act",
            "tool": "calc_metrics",
            "reason": "指标计算",
            "args": {
                "code": "601088",
                "metrics": ["roe"],
                "period": "2025-12-31",
            },
        },
        {
            "step": "act",
            "tool": "screen_stocks",
            "reason": "股票筛选",
            "args": {"filters": [{"metric": "roe", "op": ">", "value": 0.1}]},
        },
    ]

    result = act({"plan": plan})

    first, second = result["tool_results"]
    assert first["status"] == "error"
    assert first["result"] is None
    assert expected_error_fragment in first["error"]
    assert isinstance(first["duration_ms"], float)
    assert first["duration_ms"] >= 0.0
    assert first["tool"] == "calc_metrics"
    assert first["code"] == "601088"
    assert first["period"] == "2025-12-31"

    assert second["status"] == "ok"
    assert second["error"] is None
    assert second["result"] == [{"code": "601088", "company_name": "中国神华"}]

    assert result["notices"] == [
        PARTIAL_FAILURE_NOTICE_TEMPLATE.format(tools="指标计算")
    ]
    assert "相关结论已降级" in result["notices"][0]


def test_act_all_steps_failed_uses_all_failed_notice(monkeypatch):
    """全部 act 步骤失败时使用全部失败文案，并汇总去重后的工具中文名。"""

    def failing_tool(**kwargs: Any) -> Any:
        raise RuntimeError("数据库暂不可用")

    monkeypatch.setitem(ACT_TOOL_REGISTRY, "get_financials", failing_tool)
    monkeypatch.setitem(ACT_TOOL_REGISTRY, "calc_metrics", failing_tool)

    plan = [
        {
            "step": "act",
            "tool": "get_financials",
            "reason": "查询财务",
            "args": {"code": "601088"},
        },
        {
            "step": "act",
            "tool": "calc_metrics",
            "reason": "计算指标",
            "args": {"code": "601088", "metrics": ["roe"], "period": "2025-12-31"},
        },
    ]

    result = act({"plan": plan})

    assert [item["status"] for item in result["tool_results"]] == [
        "error",
        "error",
    ]
    assert result["notices"] == [
        ALL_FAILED_NOTICE_TEMPLATE.format(tools="财务数据查询、指标计算")
    ]
    assert "无法获得结构化财务数据" in result["notices"][0]


def test_act_missing_args_calls_tool_with_empty_kwargs_and_records_error(
    monkeypatch,
):
    """步骤缺少 args 时按空参数调用工具，工具报错被记录为 error。"""
    calls: list[dict[str, Any]] = []

    def fake_get_financials(**kwargs: Any) -> dict[str, Any]:
        calls.append(kwargs)
        raise ValueError("工具参数不合法（tool=get_financials）：missing code")

    monkeypatch.setitem(
        ACT_TOOL_REGISTRY, "get_financials", fake_get_financials
    )

    result = act(
        {
            "plan": [
                {
                    "step": "act",
                    "tool": "get_financials",
                    "reason": "查询财务",
                }
            ]
        }
    )

    assert calls == [{}]
    tool_result = result["tool_results"][0]
    assert tool_result["status"] == "error"
    assert tool_result["args"] == {}
    assert "missing code" in tool_result["error"]
    assert tool_result["result"] is None


# ---------------------------------------------------------------------------
# 边界与 LangGraph 集成
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "state",
    [
        {},
        {"plan": []},
        {"plan": None},
        {
            "plan": [
                {
                    "step": "retrieve",
                    "tool": "search_disclosures",
                    "reason": "检索",
                },
                {"step": "compose", "tool": None, "reason": "生成答案"},
            ]
        },
        {"plan": [{"step": "act", "tool": None, "reason": "无工具"}]},
        {"plan": [{"step": "act", "tool": "   ", "reason": "空白工具名"}]},
    ],
    ids=[
        "missing-plan",
        "empty-plan",
        "none-plan",
        "no-act-steps",
        "act-tool-none",
        "act-tool-blank",
    ],
)
def test_act_without_executable_steps_returns_empty_results_without_notice(
    state,
):
    """没有可执行的 act 步骤时返回空 tool_results 且不写 notices。"""
    assert act(state) == {"tool_results": []}


def test_act_node_in_graph_after_planner_and_parse_params(monkeypatch):
    """planner → parse_params → act：工具收到解析后的参数，下游读到结果。"""
    calls: list[tuple[str, dict[str, Any]]] = []

    def fake_get_financials(**kwargs: Any) -> dict[str, Any]:
        calls.append(("get_financials", kwargs))
        return {"code": kwargs.get("code"), "periods": []}

    def fake_calc_metrics(**kwargs: Any) -> dict[str, Any]:
        calls.append(("calc_metrics", kwargs))
        return {"code": kwargs.get("code"), "metrics": {}}

    monkeypatch.setitem(
        ACT_TOOL_REGISTRY, "get_financials", fake_get_financials
    )
    monkeypatch.setitem(ACT_TOOL_REGISTRY, "calc_metrics", fake_calc_metrics)

    captured: dict[str, Any] = {}

    def downstream(state: ResearchState) -> dict[str, Any]:
        captured["tool_results"] = state["tool_results"]
        return {"answer": "下游节点已读取工具结果"}

    graph = StateGraph(ResearchState)
    graph.add_node("planner", plan_node)
    graph.add_node("parse_params", parse_params)
    graph.add_node("act", act)
    graph.add_node("downstream", downstream)
    graph.add_edge(START, "planner")
    graph.add_edge("planner", "parse_params")
    graph.add_edge("parse_params", "act")
    graph.add_edge("act", "downstream")
    graph.add_edge("downstream", END)

    result = graph.compile().invoke(
        {
            "question": "中国神华 2025 年 ROE 和毛利率是多少？",
            "intent": "fact",
        }
    )

    assert calls == [
        ("get_financials", {"code": "601088"}),
        (
            "calc_metrics",
            {
                "code": "601088",
                "metrics": ["roe", "gross_margin"],
                "period": "2025-12-31",
            },
        ),
    ]
    tool_results = captured["tool_results"]
    assert len(tool_results) == 2
    assert [item["status"] for item in tool_results] == ["ok", "ok"]
    assert result.get("notices", []) == []
    assert result["answer"] == "下游节点已读取工具结果"


def test_act_executes_multi_company_plan_per_code_in_order(monkeypatch):
    """多公司计划按公司顺序执行，各自 ToolResult.code 正确且无失败提示。"""
    calls: list[tuple[str, dict[str, Any]]] = []

    def fake_get_financials(**kwargs: Any) -> dict[str, Any]:
        calls.append(("get_financials", kwargs))
        return {
            "code": kwargs.get("code"),
            "company_name": f"公司{kwargs.get('code')}",
            "periods": [],
        }

    def fake_calc_metrics(**kwargs: Any) -> dict[str, Any]:
        calls.append(("calc_metrics", kwargs))
        return {
            "code": kwargs.get("code"),
            "period": kwargs.get("period"),
            "metrics": {"roe": {"value": 0.1}},
        }

    monkeypatch.setitem(
        ACT_TOOL_REGISTRY, "get_financials", fake_get_financials
    )
    monkeypatch.setitem(ACT_TOOL_REGISTRY, "calc_metrics", fake_calc_metrics)

    state: dict[str, Any] = {
        "question": "对比中国神华和长江电力 2025 年的 ROE，谁更高？",
        "intent": "compare",
    }
    state.update(plan_node(state))
    state.update(parse_params(state))

    result = act(state)

    assert calls == [
        ("get_financials", {"code": "601088"}),
        ("get_financials", {"code": "600900"}),
        (
            "calc_metrics",
            {
                "code": "601088",
                "metrics": ["roe"],
                "period": "2025-12-31",
            },
        ),
        (
            "calc_metrics",
            {
                "code": "600900",
                "metrics": ["roe"],
                "period": "2025-12-31",
            },
        ),
    ]
    tool_results = result["tool_results"]
    assert [
        (item["tool"], item["code"], item["status"])
        for item in tool_results
    ] == [
        ("get_financials", "601088", "ok"),
        ("get_financials", "600900", "ok"),
        ("calc_metrics", "601088", "ok"),
        ("calc_metrics", "600900", "ok"),
    ]
    assert "notices" not in result


def test_act_multi_company_partial_failure_isolates_failed_company(monkeypatch):
    """一家公司工具失败时另一家仍成功，并写入部分失败提示。"""
    calls: list[tuple[str, str | None]] = []

    def fake_get_financials(**kwargs: Any) -> dict[str, Any]:
        calls.append(("get_financials", kwargs.get("code")))
        if kwargs.get("code") == "600900":
            raise ValueError("长江电力数据缺失")
        return {"code": kwargs.get("code"), "periods": []}

    def fake_calc_metrics(**kwargs: Any) -> dict[str, Any]:
        calls.append(("calc_metrics", kwargs.get("code")))
        if kwargs.get("code") == "600900":
            raise ValueError("长江电力指标失败")
        return {"code": kwargs.get("code"), "metrics": {"roe": {"value": 0.1}}}

    monkeypatch.setitem(
        ACT_TOOL_REGISTRY, "get_financials", fake_get_financials
    )
    monkeypatch.setitem(ACT_TOOL_REGISTRY, "calc_metrics", fake_calc_metrics)

    state: dict[str, Any] = {
        "question": "对比中国神华和长江电力 2025 年的 ROE，谁更高？",
        "intent": "compare",
    }
    state.update(plan_node(state))
    state.update(parse_params(state))

    result = act(state)

    assert calls == [
        ("get_financials", "601088"),
        ("get_financials", "600900"),
        ("calc_metrics", "601088"),
        ("calc_metrics", "600900"),
    ]
    tool_results = result["tool_results"]
    assert [
        (item["tool"], item["code"], item["status"])
        for item in tool_results
    ] == [
        ("get_financials", "601088", "ok"),
        ("get_financials", "600900", "error"),
        ("calc_metrics", "601088", "ok"),
        ("calc_metrics", "600900", "error"),
    ]
    assert "长江电力数据缺失" in tool_results[1]["error"]
    assert result["notices"] == [
        PARTIAL_FAILURE_NOTICE_TEMPLATE.format(
            tools="财务数据查询、指标计算"
        )
    ]


def test_act_node_merges_failure_notice_into_graph_state(monkeypatch):
    """act 失败时 notices 合并进共享状态并被下游节点读取。"""

    def failing_tool(**kwargs: Any) -> Any:
        raise RuntimeError("数据库暂不可用")

    monkeypatch.setitem(ACT_TOOL_REGISTRY, "get_financials", failing_tool)

    def downstream(state: ResearchState) -> dict[str, Any]:
        assert state["tool_results"][0]["status"] == "error"
        assert state["notices"] == [
            ALL_FAILED_NOTICE_TEMPLATE.format(tools="财务数据查询")
        ]
        return {"answer": "工具失败，已降级"}

    graph = StateGraph(ResearchState)
    graph.add_node("act", act)
    graph.add_node("downstream", downstream)
    graph.add_edge(START, "act")
    graph.add_edge("act", "downstream")
    graph.add_edge("downstream", END)

    result = graph.compile().invoke(
        {
            "question": "中国神华 2025 年营收多少？",
            "plan": [
                {
                    "step": "act",
                    "tool": "get_financials",
                    "reason": "查询财务",
                    "args": {"code": "601088"},
                }
            ],
        }
    )

    assert result["tool_results"][0]["status"] == "error"
    assert result["notices"] == [
        ALL_FAILED_NOTICE_TEMPLATE.format(tools="财务数据查询")
    ]
    assert result["answer"] == "工具失败，已降级"


def test_act_registry_contains_only_expected_tools():
    """工具注册表暴露 act 阶段支持的全部真实工具及中文标签。"""
    assert set(act_module.ACT_TOOL_REGISTRY) == {
        "get_financials",
        "calc_metrics",
        "calc_metrics_series",
        "screen_stocks",
        "calc_factors",
        "calc_factor_panel",
        "run_factor_backtest",
    }
    assert act_module.TOOL_LABELS["calc_metrics_series"] == "指标趋势"
    assert act_module.TOOL_LABELS["calc_factors"] == "因子计算"
    assert act_module.TOOL_LABELS["calc_factor_panel"] == "因子排名"
    assert act_module.TOOL_LABELS["run_factor_backtest"] == "因子回测"


def test_act_executes_factor_and_backtest_tools_in_order(monkeypatch):
    """因子计算、因子面板与回测工具按计划顺序调用并记录结果。"""
    calls: list[tuple[str, dict[str, Any]]] = []

    def fake_calc_factors(**kwargs: Any) -> dict[str, Any]:
        calls.append(("calc_factors", kwargs))
        return {"code": kwargs["code"], "factors": {"momentum": {"value": 0.1}}}

    def fake_calc_factor_panel(**kwargs: Any) -> dict[str, Any]:
        calls.append(("calc_factor_panel", kwargs))
        return {"as_of": kwargs.get("as_of"), "items": []}

    def fake_run_factor_backtest(**kwargs: Any) -> dict[str, Any]:
        calls.append(("run_factor_backtest", kwargs))
        return {"factor": kwargs.get("factor"), "final_nav": 1.1}

    monkeypatch.setitem(
        ACT_TOOL_REGISTRY, "calc_factors", fake_calc_factors
    )
    monkeypatch.setitem(
        ACT_TOOL_REGISTRY, "calc_factor_panel", fake_calc_factor_panel
    )
    monkeypatch.setitem(
        ACT_TOOL_REGISTRY, "run_factor_backtest", fake_run_factor_backtest
    )

    plan = [
        {
            "step": "act",
            "tool": "calc_factors",
            "reason": "单股因子",
            "args": {"code": "600519", "factors": ["momentum"]},
        },
        {
            "step": "act",
            "tool": "calc_factor_panel",
            "reason": "因子面板",
            "args": {"factors": ["value"]},
        },
        {
            "step": "act",
            "tool": "run_factor_backtest",
            "reason": "回测",
            "args": {"factor": "quality", "top_n": 3},
        },
    ]

    result = act({"plan": plan})

    assert calls == [
        ("calc_factors", {"code": "600519", "factors": ["momentum"]}),
        ("calc_factor_panel", {"factors": ["value"]}),
        ("run_factor_backtest", {"factor": "quality", "top_n": 3}),
    ]
    tool_results = result["tool_results"]
    assert [item["tool"] for item in tool_results] == [
        "calc_factors",
        "calc_factor_panel",
        "run_factor_backtest",
    ]
    assert all(item["status"] == "ok" for item in tool_results)
    assert "notices" not in result


def test_act_executes_trend_plan_with_parsed_series_args(monkeypatch):
    """planner → parse_params → act 串联后，趋势工具收到公司/指标/年份列表。"""
    calls: list[tuple[str, dict[str, Any]]] = []

    def fake_calc_metrics_series(**kwargs: Any) -> dict[str, Any]:
        calls.append(("calc_metrics_series", kwargs))
        return {
            "code": kwargs.get("code"),
            "periods": kwargs.get("periods"),
            "metrics": {},
        }

    monkeypatch.setitem(
        ACT_TOOL_REGISTRY,
        "calc_metrics_series",
        fake_calc_metrics_series,
    )

    state = {
        "question": "分析中国神华 2021-2025 年 ROE 走势",
        "intent": "analyze",
    }
    planned = plan_node(state)["plan"]
    parsed = parse_params({**state, "plan": planned})
    result = act({"plan": parsed["plan"]})

    assert calls == [
        (
            "calc_metrics_series",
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
        )
    ]
    assert result["tool_results"][0]["tool"] == "calc_metrics_series"
    assert result["tool_results"][0]["status"] == "ok"
    assert result["tool_results"][0]["code"] == "601088"
    assert result["tool_results"][0]["period"] is None
    assert "notices" not in result
