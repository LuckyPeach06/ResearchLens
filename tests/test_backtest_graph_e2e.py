"""回测/因子 Agent 链路离线端到端测试。

使用真实图节点（router / planner / parse_params / act / compose / verify）
和真实回测工具，只 mock 外部检索服务与 compose LLM：

- 临时 DuckDB 提供 120 个交易日的股票行情与沪深300指数行情；
- 路由规则必须把“按动量因子回测一下”判为 backtest，禁止 router 调用 LLM；
- 回测计划不含 retrieve 步骤，断言检索服务不会被调用；
- act 真实执行 run_factor_backtest，compose 收到的 Prompt 中只包含回测
  摘要（不含逐日 nav_curve），verify 对答案中的数字进行真实校验并通过。
"""

from __future__ import annotations

import json
from datetime import date, timedelta

import pytest

import app.agent.nodes.compose as compose_module
import app.agent.nodes.retrieve as retrieve_module
import app.agent.nodes.router as router_module
import app.data.db as db_module
from app.agent.graph import build_graph
from app.data.db import connect, init_schema
from app.llm import LLMResponse


QUESTION = "按动量因子回测一下"


def _build_backtest_database(db_path) -> None:
    """创建含单只股票与沪深300指数行情的临时 DuckDB。"""
    conn = connect(db_path)
    try:
        init_schema(conn)
        conn.execute(
            "INSERT INTO stock (code, name, industry, list_date, total_shares) "
            "VALUES (?, ?, ?, ?, ?)",
            ["601088", "中国神华", "煤炭", date(2007, 10, 9), 1_000_000],
        )
        conn.execute(
            "INSERT INTO stock (code, name, industry, list_date, total_shares) "
            "VALUES (?, ?, ?, ?, ?)",
            ["600519", "贵州茅台", "食品饮料", date(2001, 8, 27), 1_256_197_800],
        )
        start = date(2025, 1, 1)
        # 120 个逐日交易日：1 月 31 天 + 2 月 28 天 + 3 月 31 天 + 4 月 30 天。
        for offset in range(120):
            trade_date = start + timedelta(days=offset)
            conn.execute(
                "INSERT INTO price_daily (code, trade_date, close) VALUES (?, ?, ?)",
                ["601088", trade_date, 100.0],
            )
            conn.execute(
                "INSERT INTO price_daily (code, trade_date, close) VALUES (?, ?, ?)",
                ["600519", trade_date, 100.0],
            )
            conn.execute(
                "INSERT INTO index_daily (index_code, trade_date, close) "
                "VALUES (?, ?, ?)",
                ["000300", trade_date, 100.0],
            )
    finally:
        conn.close()


def test_backtest_question_runs_real_tool_and_skips_retrieve(
    tmp_path,
    monkeypatch,
):
    """回测问题跳过检索、真实执行回测、Prompt 使用摘要且 verify 通过。"""
    db_path = tmp_path / "backtest_e2e.duckdb"
    _build_backtest_database(db_path)
    monkeypatch.setattr(db_module, "DEFAULT_DB_PATH", db_path)

    def fail_router_llm(*args, **kwargs):
        raise AssertionError("回测规则命中时不应调用 router LLM")

    def fail_retrieve(*args, **kwargs):
        raise AssertionError("回测计划没有 retrieve 步骤，不应调用检索")

    monkeypatch.setattr(router_module, "invoke_llm", fail_router_llm)
    monkeypatch.setattr(retrieve_module, "search_disclosures", fail_retrieve)

    prompts: list[str] = []

    def fake_compose_invoke_llm(prompt: str) -> LLMResponse:
        prompts.append(prompt)
        return LLMResponse(
            content=(
                "回测区间 2025-01-01 至 2025-04-30，共 120 个交易日。"
                "策略期末净值 0.999，总收益率 -0.10%，最大回撤 0.10%；"
                "沪深300基准总收益率 0.00%，超额收益 -0.10 个百分点。"
                "历史回测结果不代表未来表现。"
            ),
            model="fake-model",
            usage={"prompt_tokens": 100, "completion_tokens": 20, "total_tokens": 120},
            latency_ms=1.0,
        )

    monkeypatch.setattr(compose_module, "invoke_llm", fake_compose_invoke_llm)

    graph = build_graph()
    config = {"configurable": {"thread_id": "backtest-e2e"}}
    result = graph.invoke({"question": QUESTION}, config=config)

    assert result["intent"] == "backtest"
    assert result["plan"][0]["tool"] == "run_factor_backtest"
    assert result["docs"] == []
    assert result["citations"] == []

    tool_results = result["tool_results"]
    assert len(tool_results) == 1
    assert tool_results[0]["tool"] == "run_factor_backtest"
    assert tool_results[0]["status"] == "ok"
    assert tool_results[0]["result"]["final_nav"] == pytest.approx(0.999)

    # compose 只收到回测摘要：关键指标在、完整 nav_curve 不在。
    assert len(prompts) == 1
    prompt = prompts[0]
    assert '"rebalance_count": 4' in prompt
    assert '"excess_return": -0.001' in prompt
    assert '"nav_curve"' not in prompt
    assert "回测、因子与多年度趋势结果按以下规则解读" in prompt

    assert result["verify_passed"] is True
    assert result["verify_errors"] == []
    assert result["retry_count"] == 0
    assert "策略期末净值 0.999" in result["answer"]
    assert "免责声明" in result["answer"]
    json.dumps(result["answer"], ensure_ascii=False)


def test_single_company_factor_query_uses_calc_factors_without_retrieve(
    tmp_path,
    monkeypatch,
):
    """单公司因子查询走 calc_factors，跳过检索，Prompt 使用因子摘要。"""
    db_path = tmp_path / "factor_e2e.duckdb"
    _build_backtest_database(db_path)
    monkeypatch.setattr(db_module, "DEFAULT_DB_PATH", db_path)

    def fail_router_llm(*args, **kwargs):
        raise AssertionError("因子规则命中时不应调用 router LLM")

    def fail_retrieve(*args, **kwargs):
        raise AssertionError("因子计划没有 retrieve 步骤，不应调用检索")

    monkeypatch.setattr(router_module, "invoke_llm", fail_router_llm)
    monkeypatch.setattr(retrieve_module, "search_disclosures", fail_retrieve)

    prompts: list[str] = []

    def fake_compose_invoke_llm(prompt: str) -> LLMResponse:
        prompts.append(prompt)
        return LLMResponse(
            content=(
                "贵州茅台 2025-12-31 的动量因子为 0.0000，"
                "公式为 latest_close / base_close - 1。"
            ),
            model="fake-model",
            usage={"prompt_tokens": 80, "completion_tokens": 10, "total_tokens": 90},
            latency_ms=1.0,
        )

    monkeypatch.setattr(compose_module, "invoke_llm", fake_compose_invoke_llm)

    graph = build_graph()
    config = {"configurable": {"thread_id": "factor-e2e"}}
    result = graph.invoke(
        {"question": "贵州茅台 2025 年动量因子是多少？"},
        config=config,
    )

    assert result["intent"] == "backtest"
    assert result["plan"][0]["tool"] == "calc_factors"
    assert result["docs"] == []
    assert result["citations"] == []

    tool_results = result["tool_results"]
    assert len(tool_results) == 1
    assert tool_results[0]["tool"] == "calc_factors"
    assert tool_results[0]["status"] == "ok"
    assert tool_results[0]["args"] == {
        "code": "600519",
        "factors": ["momentum"],
        "as_of": "2025-12-31",
    }
    momentum_result = tool_results[0]["result"]["factors"]["momentum"]
    assert momentum_result["value"] == pytest.approx(0.0)

    assert len(prompts) == 1
    prompt = prompts[0]
    assert "calc_factors：" in prompt
    assert '"code": "600519"' in prompt
    assert '"momentum"' in prompt
    assert '"inputs"' not in prompt

    assert result["verify_passed"] is True
    assert result["verify_errors"] == []
    assert "免责声明" in result["answer"]
