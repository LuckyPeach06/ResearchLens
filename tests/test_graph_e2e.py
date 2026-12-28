"""端到端 1 个财报问题测试（离线可重复）。

使用真实图节点（router / planner / parse_params / retrieve / act / compose /
verify）和真实 DuckDB 工具，只 mock 外部检索服务与 compose 的 LLM 调用，
并禁止 router 的 LLM 兜底：

- 临时 DuckDB（tmp_path）提供 601088 的 2024/2025 两期财务数据与 2025 年末
  收盘价，不读取也不修改 data/research_lens.duckdb；
- 把 retrieve 节点使用的 search_disclosures 替换为返回合法公告片段结构的
  fake，验证检索参数透传、docs 透传与 citations 去重派生；
- 把 router 的 LLM 分类函数替换为报错函数，确保问题由规则命中 fact；
- 替换 compose 的 invoke_llm 为确定性的假 LLM 响应，验证 Prompt 内容、
  答案固定结构、引用与免责声明、usage，并让真实 verify 校验通过。

覆盖链路：prepare_turn → router → plan → parse_params → retrieve → act →
compose → verify，最终断言有答案、有引用、有工具调用记录，且结果可 JSON
序列化。
"""

from __future__ import annotations

import json
from datetime import date
from typing import Any

import pytest
from langchain_core.messages import AIMessage, HumanMessage

import app.agent.nodes.compose as compose_module
import app.agent.nodes.retrieve as retrieve_module
import app.agent.nodes.router as router_module
import app.data.db as db_module
import scripts.demo.demo_chat as demo_chat_module
from app.agent.graph import build_graph
from app.agent.nodes.compose import DEFAULT_DISCLAIMER
from app.data.db import connect, init_schema
from app.llm import LLMResponse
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

    # 4. mock compose 的 LLM 调用：返回引用公告片段正文的确定性回答。
    llm_body = (
        f"{disclosure_docs[0]['text']}"
        f"{disclosure_docs[1]['text']} [1][2]"
    )
    compose_prompts: list[str] = []
    llm_usage = {
        "prompt_tokens": 120,
        "completion_tokens": 30,
        "total_tokens": 150,
    }

    def fake_compose_invoke_llm(prompt: str) -> LLMResponse:
        compose_prompts.append(prompt)
        return LLMResponse(
            content=llm_body,
            model="e2e-fake-model",
            usage=dict(llm_usage),
            latency_ms=10.0,
        )

    monkeypatch.setattr(
        compose_module,
        "invoke_llm",
        fake_compose_invoke_llm,
    )

    # 5. 跑完整图。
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

    # compose Prompt：包含问题、带编号的公告片段与工具结果 JSON。
    assert len(compose_prompts) == 1
    prompt = compose_prompts[0]
    assert QUESTION in prompt
    assert "[1] 中国神华 2025年 第42页" in prompt
    assert "[2] 中国神华 2025年 第43页" in prompt
    assert "get_financials：" in prompt
    assert "calc_metrics：" in prompt
    assert '"revenue": 20000000.0' in prompt

    # 答案与校验：compose 拼装固定结构，真实 verify 校验通过并终止。
    answer = state["answer"]
    assert llm_body in answer
    assert "**参考引用**" in answer
    assert (
        "[1] 中国神华《2025年年度报告》第 42 页"
        "（doc_id: 1225064293）"
    ) in answer
    assert (
        "[2] 中国神华《2025年年度报告》第 43 页"
        "（doc_id: 1225064293）"
    ) in answer
    assert answer.endswith(DEFAULT_DISCLAIMER)
    assert "**口径说明**" not in answer
    assert "**提示**" not in answer
    assert state["verify_passed"] is True
    assert state["retry_count"] == 0
    assert state["verify_errors"] == []
    assert not state.get("notices")
    assert not snapshot.next
    assert state["usage"] == llm_usage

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


def test_demo_chat_three_turn_follow_up_keeps_context_and_citations(
    monkeypatch,
    e2e_db_path,
):
    """离线 3 轮连续追问：实体/时间延续、历史注入、引用与校验保持一致。

    使用真实图节点与临时 DuckDB，仅 mock 外部检索与 compose LLM，并通过
    ``scripts.demo.demo_chat.run_questions`` 在同一 thread 中顺序执行默认 3 轮
    剧本，验证：

    - 第 2、3 轮问题省略公司名，仍沿用上一轮 ``code=601088`` 与 2025 年报期；
    - compose Prompt 的历史对话段逐轮包含前序问答，且不包含本轮问题；
    - 每轮答案带引用、真实 verify 校验通过且无重试；
    - 3 轮结束后 messages 为 3 组 Human/AI 交替，状态未被压缩（短对话）。
    """
    monkeypatch.setattr(db_module, "DEFAULT_DB_PATH", e2e_db_path)

    def fail_llm(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("3 轮剧本问题都应由规则命中 fact，不应调用 LLM")

    monkeypatch.setattr(router_module, "invoke_llm", fail_llm)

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

    llm_body = (
        f"{disclosure_docs[0]['text']}"
        f"{disclosure_docs[1]['text']} [1][2]"
    )
    compose_prompts: list[str] = []

    def fake_compose_invoke_llm(prompt: str) -> LLMResponse:
        compose_prompts.append(prompt)
        return LLMResponse(
            content=llm_body,
            model="e2e-fake-model",
            usage={"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
            latency_ms=10.0,
        )

    monkeypatch.setattr(compose_module, "invoke_llm", fake_compose_invoke_llm)

    questions = demo_chat_module.DEFAULT_QUESTIONS
    graph = build_graph()
    outputs: list[str] = []
    results = demo_chat_module.run_questions(
        graph,
        questions,
        THREAD_ID,
        printer=outputs.append,
    )

    # 每轮结果：沿用公司代码与 2025 年报期，答案/引用/校验一致。
    assert len(results) == 3
    assert len(outputs) == 3
    for index, question in enumerate(questions, start=1):
        result = results[index - 1]
        assert result["code"] == "601088"
        assert result["time_scope"]["periods"] == ["2025-12-31"]
        assert llm_body in result["answer"]
        assert result["answer"].endswith(DEFAULT_DISCLAIMER)
        assert result["verify_passed"] is True
        assert result["retry_count"] == 0
        assert result["verify_errors"] == []
        assert len(result["citations"]) == 2
        assert all(
            item["status"] == "ok" for item in result["tool_results"]
        )
        assert f"第 {index} 轮" in outputs[index - 1]
        assert f"用户：{question}" in outputs[index - 1]
        assert "校验：通过" in outputs[index - 1]

    # 检索参数：每轮都使用延续后的 code=601088、year=2025。
    # 第一轮通用营业收入问法保留原问题并追加答案页口径提示；
    # 第二轮为指代追问，补全公司名与年份；第三轮为并列双主题追问，
    # 额外拆出“毛利率”和“净资产收益率”两条子查询。
    assert len(retrieval_calls) == 5
    assert [call["query"] for call in retrieval_calls] == [
        f"{questions[0]} 主要会计数据 合并利润表",
        "中国神华 2025年 那它的净利润是多少？",
        "中国神华 2025年 它的毛利率和 ROE 是多少？",
        "中国神华 2025年 毛利率",
        "中国神华 2025年 净资产收益率",
    ]
    assert [call["top_k"] for call in retrieval_calls] == [5, 5, 5, 3, 3]
    assert all(call["code"] == "601088" for call in retrieval_calls)
    assert all(call["year"] == 2025 for call in retrieval_calls)
    # 第三轮在状态中记录查询改写元信息，第二轮记录指代补全。
    assert results[1]["query_rewrite"]["applied_rules"] == [
        "pronoun_reference",
        "context_company",
        "context_year",
    ]
    assert results[2]["query_rewrite"]["sub_queries"] == [
        "中国神华 2025年 毛利率",
        "中国神华 2025年 净资产收益率",
    ]

    # compose Prompt：历史对话逐轮累积，且排除本轮问题。
    assert len(compose_prompts) == 3
    assert "历史对话（仅用于理解上下文和指代）：\n无" in compose_prompts[0]

    assert "用户：中国神华 2025 年营业收入是多少？" in compose_prompts[1]
    assert f"助手：{results[0]['answer']}" in compose_prompts[1]
    assert "用户：那它的净利润是多少？" not in compose_prompts[1]

    assert "用户：中国神华 2025 年营业收入是多少？" in compose_prompts[2]
    assert "用户：那它的净利润是多少？" in compose_prompts[2]
    assert f"助手：{results[1]['answer']}" in compose_prompts[2]
    assert "用户：它的毛利率和 ROE 是多少？" not in compose_prompts[2]

    # 消息历史：3 组 Human/AI 交替；短对话未触发压缩，摘要为空。
    config = {"configurable": {"thread_id": THREAD_ID}}
    state = graph.get_state(config).values
    assert [type(message) for message in state["messages"]] == [
        HumanMessage,
        AIMessage,
        HumanMessage,
        AIMessage,
        HumanMessage,
        AIMessage,
    ]
    assert [message.content for message in state["messages"][::2]] == list(
        questions
    )
    assert state["messages"][-1].content == results[-1]["answer"]
    assert state.get("memory_summary", "") == ""
    assert not graph.get_state(config).next
