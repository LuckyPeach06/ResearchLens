"""端到端 1 个财报问题测试（离线可重复）。

使用真实图节点（router / planner / parse_params / retrieve / act）和真实
DuckDB 工具，只 mock 外部检索服务并禁止 LLM 兜底调用：

- 临时 DuckDB（tmp_path）提供 601088 的 2024/2025 两期财务数据与 2025 年末
  收盘价，不读取也不修改 data/research_lens.duckdb；
- 把 retrieve 节点使用的 search_disclosures 替换为返回合法公告片段结构的
  fake，验证检索参数透传、docs 透传与 citations 去重派生；
- 把 router 的 LLM 分类函数替换为报错函数，确保问题由规则命中 fact。

覆盖链路：prepare_turn → router → plan → parse_params → retrieve → act →
answer（mock compose）→ verify（mock 校验），最终断言有答案、有引用、有
工具调用记录，且结果可 JSON 序列化。
"""

from __future__ import annotations

import json
from datetime import date
from typing import Any

import pytest
from langchain_core.messages import AIMessage, HumanMessage

import app.agent.nodes.retrieve as retrieve_module
import app.agent.nodes.router as router_module
import app.data.db as db_module
from app.agent.graph import build_graph
from app.data.db import connect, init_schema
from app.tools.metrics import SUPPORTED_METRICS


QUESTION = "中国神华 2025 年营收多少？"
THREAD_ID = "e2e-001"


def _insert_financial_row(
    conn,
    *,
    period: date,
    revenue: float,
    net_profit: float,
    total_assets: float,
    total_liabilities: float,
    equity: float,
    minority_interest: float,
    operating_cash_flow: float,
    gross_profit: float,
    total_shares: int,
) -> None:
    """向临时 financial_report 表写入一行测试财务数据。"""
    conn.execute(
        """
        INSERT INTO financial_report (
            code, period, revenue, net_profit, total_assets,
            total_liabilities, equity, minority_interest,
            operating_cash_flow, gross_profit, total_shares,
            income_missing, balance_missing
        )
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        [
            "601088",
            period,
            revenue,
            net_profit,
            total_assets,
            total_liabilities,
            equity,
            minority_interest,
            operating_cash_flow,
            gross_profit,
            total_shares,
            False,
            False,
        ],
    )


@pytest.fixture
def e2e_db_path(tmp_path):
    """创建仅供 e2e 测试使用的临时 DuckDB，并替换默认数据库路径。"""
    db_path = tmp_path / "e2e.duckdb"
    conn = connect(db_path)
    try:
        init_schema(conn)
        conn.execute(
            """
            INSERT INTO stock (code, name, industry, list_date, total_shares)
            VALUES (?, ?, ?, ?, ?)
            """,
            ["601088", "中国神华", "煤炭", date(2007, 10, 9), 1_000_000],
        )
        _insert_financial_row(
            conn,
            period=date(2024, 12, 31),
            revenue=16_000_000.0,
            net_profit=2_000_000.0,
            total_assets=22_000_000.0,
            total_liabilities=10_000_000.0,
            equity=11_000_000.0,
            minority_interest=1_000_000.0,
            operating_cash_flow=2_500_000.0,
            gross_profit=5_600_000.0,
            total_shares=1_000_000,
        )
        _insert_financial_row(
            conn,
            period=date(2025, 12, 31),
            revenue=20_000_000.0,
            net_profit=2_400_000.0,
            total_assets=25_000_000.0,
            total_liabilities=12_000_000.0,
            equity=12_000_000.0,
            minority_interest=1_000_000.0,
            operating_cash_flow=3_000_000.0,
            gross_profit=7_000_000.0,
            total_shares=1_000_000,
        )
        conn.execute(
            """
            INSERT INTO price_daily (code, trade_date, close)
            VALUES (?, ?, ?)
            """,
            ["601088", date(2025, 12, 31), 12.0],
        )
    finally:
        conn.close()
    return db_path


def _make_disclosure(
    *,
    page: int,
    chunk_index: int,
    text: str,
) -> dict[str, Any]:
    """构造一条符合 search_disclosures 输出结构的公告片段。"""
    return {
        "doc_id": "1225064293",
        "code": "601088",
        "company_name": "中国神华",
        "report_year": 2025,
        "page": page,
        "section": "第三节 管理层讨论与分析",
        "section_index": 3,
        "chunk_index": chunk_index,
        "text": text,
        "score": 0.8867,
        "rrf_score": 0.0325,
    }


def test_single_financial_question_runs_through_full_graph(
    monkeypatch,
    e2e_db_path,
):
    """问一个财报问题跑通完整图，有答案、有引用、有工具调用记录。"""
    # 1. 临时 DuckDB 替换默认数据库路径，真实工具只访问临时库。
    monkeypatch.setattr(db_module, "DEFAULT_DB_PATH", e2e_db_path)

    # 2. 禁止 LLM 兜底：该问题必须由规则命中 fact。
    def fail_llm(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("e2e 问题应由规则命中意图，不应调用 LLM")

    monkeypatch.setattr(router_module, "invoke_llm", fail_llm)

    # 3. 替换外部检索工具，保留真实 retrieve 节点的参数透传与引用派生逻辑。
    retrieval_calls: list[dict[str, Any]] = []
    disclosure_docs = [
        _make_disclosure(
            page=42,
            chunk_index=7,
            text="2025年公司实现营业收入294,916百万元，同比增长约1.2%。",
        ),
        _make_disclosure(
            page=43,
            chunk_index=8,
            text="2025年商品煤产量3.321亿吨，销量4.15亿吨。",
        ),
    ]

    def fake_search_disclosures(**kwargs: Any) -> list[dict[str, Any]]:
        retrieval_calls.append(kwargs)
        return disclosure_docs

    monkeypatch.setattr(
        retrieve_module,
        "search_disclosures",
        fake_search_disclosures,
    )

    # 4. 跑完整图。
    graph = build_graph()
    config = {"configurable": {"thread_id": THREAD_ID}}
    result = graph.invoke({"question": QUESTION}, config=config)
    snapshot = graph.get_state(config)
    state = snapshot.values

    # 路由与计划：规则命中 fact，planner 选择检索 + 两个财务工具。
    assert state["intent"] == "fact"
    plan = state["plan"]
    tools = [step.get("tool") for step in plan if step.get("tool")]
    assert "search_disclosures" in tools
    assert "get_financials" in tools
    assert "calc_metrics" in tools

    # 参数解析：公司代码与显式报告期。
    assert state["code"] == "601088"
    assert state["time_scope"]["mode"] == "explicit"
    assert state["time_scope"]["years"] == [2025]
    assert state["time_scope"]["periods"] == ["2025-12-31"]

    # 检索：参数正确透传，docs 原样保留，citations 按 (doc_id, page) 派生。
    assert retrieval_calls == [
        {
            "query": QUESTION,
            "code": "601088",
            "year": 2025,
            "top_k": 5,
        }
    ]
    assert state["docs"] == disclosure_docs
    assert state["citations"] == [
        {
            "doc_id": "1225064293",
            "code": "601088",
            "company_name": "中国神华",
            "report_year": 2025,
            "page": 42,
        },
        {
            "doc_id": "1225064293",
            "code": "601088",
            "company_name": "中国神华",
            "report_year": 2025,
            "page": 43,
        },
    ]

    # 工具调用：两条 status=ok 记录，数字来自临时 DuckDB。
    tool_results = state["tool_results"]
    assert [item["tool"] for item in tool_results] == [
        "get_financials",
        "calc_metrics",
    ]
    assert [item["status"] for item in tool_results] == ["ok", "ok"]
    for item in tool_results:
        assert item["error"] is None
        assert isinstance(item["duration_ms"], float)
        assert item["duration_ms"] >= 0.0

    financials = tool_results[0]["result"]
    assert financials["code"] == "601088"
    assert financials["company_name"] == "中国神华"
    assert financials["periods"][0]["period"] == "2025-12-31"
    assert financials["periods"][0]["revenue"] == pytest.approx(20_000_000.0)

    metrics = tool_results[1]["result"]
    assert metrics["period"] == "2025-12-31"
    metric_values = {
        name: detail["value"] for name, detail in metrics["metrics"].items()
    }
    assert list(metric_values) == list(SUPPORTED_METRICS)
    assert metric_values["roe"] == pytest.approx(0.2)
    assert metric_values["gross_margin"] == pytest.approx(0.35)
    assert metric_values["revenue_yoy"] == pytest.approx(0.25)
    assert metric_values["profit_yoy"] == pytest.approx(0.2)
    assert metric_values["pe"] == pytest.approx(5.0)
    assert metric_values["pb"] == pytest.approx(1.0)

    # 答案与校验：mock compose 生成答案，mock verify 通过并终止。
    answer = state["answer"]
    assert QUESTION in answer
    assert disclosure_docs[0]["text"] in answer
    assert "get_financials" in answer
    assert "calc_metrics" in answer
    assert state["verify_passed"] is True
    assert state["retry_count"] == 0
    assert state["verify_errors"] == []
    assert not state.get("notices")
    assert not snapshot.next

    # 消息历史：本轮一条 HumanMessage + 一条 AIMessage。
    assert [type(message) for message in state["messages"]] == [
        HumanMessage,
        AIMessage,
    ]
    assert state["messages"][0].content == QUESTION
    assert state["messages"][1].content == answer

    # 业务结果可严格 JSON 序列化（不允许 NaN/Infinity）。
    json.dumps(
        {
            "docs": state["docs"],
            "citations": state["citations"],
            "tool_results": state["tool_results"],
            "answer": state["answer"],
        },
        ensure_ascii=False,
        allow_nan=False,
    )
