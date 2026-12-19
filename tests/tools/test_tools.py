"""工具层统一契约与验收测试。

各工具自己的细节测试分别在：

- tests/tools/test_tool_financials.py
- tests/tools/test_metrics.py
- tests/tools/test_screener.py
- tests/tools/test_search_disclosures.py
- tests/tools/test_guard.py

本文件从“四个工具作为 Agent 工具的统一契约”角度补充测试：

1. 正常调用：四个工具都返回严格可 JSON 序列化的结果，并产生 status=ok
   的审计日志；
2. 跨工具一致性：同一份临时数据库上，get_financials 的原始科目、
   calc_metrics 的指标结果、screen_stocks 的指标结果口径一致；
3. 边界行为：各工具的最大/最小合法参数、空结果边界；
4. 非法参数：统一抛 ValueError，不创建数据库、不调用检索服务，并记录
   status=invalid_arguments 的审计日志；
5. 全程不读取真实 data/research_lens.duckdb、不访问 DashScope/Qdrant/
   网络：数据库只用 tmp_path 临时 DuckDB，检索统一用 fake 替换。
"""

from __future__ import annotations

import json
import logging
from datetime import date

import pytest

import app.tools.disclosures as disclosures_module
from app.data.db import connect, init_schema
from app.tools.disclosures import MAX_TOP_K, search_disclosures
from app.tools.financials import MAX_PERIODS, get_financials
from app.tools.guard import TOOL_AUDIT_LOGGER_NAME
from app.tools.metrics import SUPPORTED_METRICS, calc_metrics
from app.tools.screener import MAX_LIMIT, screen_stocks


# ---------------------------------------------------------------------------
# 测试辅助：禁止真实检索、构造临时数据库与 fake 检索结果
# ---------------------------------------------------------------------------

@pytest.fixture(autouse=True)
def block_real_retrieval(monkeypatch: pytest.MonkeyPatch) -> None:
    """默认禁止测试调用真实检索服务，避免误访问网络。"""

    def fail(*args: object, **kwargs: object) -> None:
        raise AssertionError("工具契约测试不应访问真实检索服务")

    monkeypatch.setattr(disclosures_module, "_rerank_retrieve", fail)


def install_fake_rerank(
    monkeypatch: pytest.MonkeyPatch,
    *,
    results: list[dict] | None = None,
) -> list[dict]:
    """用 fake 替换 search_disclosures 内部的检索函数并记录调用参数。"""
    calls: list[dict] = []

    def fake_rerank_retrieve(**kwargs: object) -> list[dict]:
        calls.append(kwargs)
        return list(results) if results is not None else []

    monkeypatch.setattr(
        disclosures_module,
        "_rerank_retrieve",
        fake_rerank_retrieve,
    )
    return calls


def make_rag_result() -> dict:
    """构造一条 rerank_retrieve 返回的公告片段结果。"""
    return {
        "doc_id": "1225064293",
        "code": "601088",
        "company_name": "中国神华",
        "report_year": 2025,
        "page": 42,
        "section": "第三节 管理层讨论与分析",
        "section_index": 3,
        "parent_id": "1225064293:sec:3",
        "chunk_index": 7,
        "text": "商品煤产量 3.321 亿吨，同比增长 2.1%。",
        "index_text": "【中国神华 601088 2025年 第三节 管理层讨论与分析】\n商品煤产量 3.321 亿吨。",
        "score": 0.0325,
        "dense_rank": 1,
        "bm25_rank": 2,
        "rerank_score": 0.8867,
        "original_rank": 1,
    }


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
    """向临时 financial_report 表写入一行完整测试数据。"""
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
def tool_db_path(tmp_path):
    """创建供四个工具共享的临时 DuckDB 数据。

    数据设计为便于精确核对跨工具口径：
    - 2025 年报：营收 20,000,000，净利润 2,400,000，归母权益 12,000,000，
      毛利润 7,000,000，总股本 1,000,000；
    - 2024 年报：营收 16,000,000，净利润 2,000,000；
    - 2025-12-31 收盘价 12.0；
    - 对应六项指标：ROE=0.2、毛利率=0.35、营收同比=0.25、净利同比=0.2、
      PE=5.0、PB=1.0。
    """
    db_path = tmp_path / "tools.duckdb"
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
            VALUES (?, ?, ?), (?, ?, ?)
            """,
            [
                "601088",
                date(2024, 12, 31),
                10.0,
                "601088",
                date(2025, 12, 31),
                12.0,
            ],
        )
    finally:
        conn.close()
    return db_path


def _parse_audit_records(caplog) -> list[dict]:
    """从 caplog 中提取工具审计 logger 输出的 JSON 记录。"""
    return [
        json.loads(record.getMessage())
        for record in caplog.records
        if record.name == TOOL_AUDIT_LOGGER_NAME
    ]


# ---------------------------------------------------------------------------
# 正常路径：统一返回结构、JSON 序列化与审计日志
# ---------------------------------------------------------------------------

def test_all_tools_return_json_serializable_results_and_log_ok(
    caplog,
    monkeypatch,
    tool_db_path,
):
    """四个工具正常调用均返回可 JSON 序列化结果，并记录 ok 审计。"""
    rerank_calls = install_fake_rerank(
        monkeypatch,
        results=[make_rag_result()],
    )

    caplog.clear()
    with caplog.at_level(logging.INFO, logger=TOOL_AUDIT_LOGGER_NAME):
        financials = get_financials("601088", periods=2, db_path=tool_db_path)
        metrics = calc_metrics(
            "601088",
            list(SUPPORTED_METRICS),
            "2025-12-31",
            db_path=tool_db_path,
        )
        screened = screen_stocks(
            [{"metric": "roe", "op": ">=", "value": 0.1}],
            db_path=tool_db_path,
        )
        disclosures = search_disclosures(
            "商品煤产量",
            code="601088",
            year=2025,
            top_k=2,
        )

    # 四个返回值都必须能被严格 JSON 序列化（不允许 NaN/Infinity）。
    for result in (financials, metrics, screened, disclosures):
        json.dumps(result, ensure_ascii=False, allow_nan=False)

    # 基本结构断言：确保测的是有效结果，不是空结构。
    assert financials["code"] == "601088"
    assert financials["company_name"] == "中国神华"
    assert [item["period"] for item in financials["periods"]] == [
        "2025-12-31",
        "2024-12-31",
    ]
    assert metrics["code"] == "601088"
    assert metrics["period"] == "2025-12-31"
    assert list(metrics["metrics"]) == list(SUPPORTED_METRICS)
    assert len(screened) == 1
    assert screened[0]["code"] == "601088"
    assert len(disclosures) == 1
    assert disclosures[0]["doc_id"] == "1225064293"
    assert disclosures[0]["page"] == 42
    assert disclosures[0]["score"] == pytest.approx(0.8867)
    assert disclosures[0]["rrf_score"] == pytest.approx(0.0325)

    # 确认 search_disclosures 按要求透传过滤参数。
    assert rerank_calls == [
        {
            "query": "商品煤产量",
            "top_k": 2,
            "candidate_k": 20,
            "code": "601088",
            "year": 2025,
        }
    ]

    # 四个工具调用都应产生 status=ok 的审计记录。
    records = _parse_audit_records(caplog)
    assert len(records) == 4
    by_tool = {record["tool"]: record for record in records}
    assert set(by_tool) == {
        "get_financials",
        "calc_metrics",
        "screen_stocks",
        "search_disclosures",
    }
    for record in by_tool.values():
        assert record["status"] == "ok"
        assert record["duration_ms"] >= 0
        assert record["error_type"] is None
        assert record["error_message"] is None
        assert "db_path" not in record["arguments"]


# ---------------------------------------------------------------------------
# 跨工具口径一致性
# ---------------------------------------------------------------------------

def test_get_financials_calc_metrics_and_screen_stocks_share_metric_definitions(
    tool_db_path,
):
    """原始科目、指标计算和横截面筛选在同一报告期上口径一致。"""
    financials = get_financials("601088", periods=1, db_path=tool_db_path)
    latest = financials["periods"][0]
    assert latest["period"] == "2025-12-31"

    result = calc_metrics(
        "601088",
        list(SUPPORTED_METRICS),
        "2025-12-31",
        db_path=tool_db_path,
    )
    metrics = result["metrics"]

    # 1. calc_metrics 的公式输入与 get_financials 返回的原始科目一致。
    assert metrics["gross_margin"]["value"] == pytest.approx(
        latest["gross_profit"] / latest["revenue"]
    )
    assert metrics["roe"]["value"] == pytest.approx(
        latest["net_profit"] / latest["equity"]
    )
    assert (
        metrics["gross_margin"]["inputs"]["gross_profit"]["value"]
        == latest["gross_profit"]
    )
    assert (
        metrics["gross_margin"]["inputs"]["revenue"]["value"]
        == latest["revenue"]
    )
    assert all(item["value"] is not None for item in metrics.values())

    # 2. screen_stocks 在同一报告期返回的六项指标与 calc_metrics 对齐。
    screened = screen_stocks(
        [
            {"metric": "roe", "op": ">=", "value": 0.1},
            {"metric": "gross_margin", "op": ">=", "value": 0.1},
            {"metric": "revenue_yoy", "op": ">=", "value": 0.1},
            {"metric": "profit_yoy", "op": ">=", "value": 0.1},
            {"metric": "pe", "op": "<=", "value": 10.0},
            {"metric": "pb", "op": "<=", "value": 2.0},
        ],
        db_path=tool_db_path,
    )

    assert len(screened) == 1
    assert screened[0]["code"] == "601088"
    assert screened[0]["period"] == "2025-12-31"
    for metric_name in SUPPORTED_METRICS:
        assert screened[0]["metrics"][metric_name] == pytest.approx(
            metrics[metric_name]["value"],
            rel=1e-12,
            abs=1e-12,
        )


# ---------------------------------------------------------------------------
# 边界行为
# ---------------------------------------------------------------------------

def test_tools_accept_minimum_and_maximum_boundary_values(
    monkeypatch,
    tool_db_path,
):
    """四个工具的合法边界参数都能正常通过并执行。"""
    rerank_calls = install_fake_rerank(monkeypatch, results=[])

    # get_financials：最小 1 期、最大 MAX_PERIODS 期。
    assert len(
        get_financials("601088", periods=1, db_path=tool_db_path)["periods"]
    ) == 1
    assert len(
        get_financials(
            "601088",
            periods=MAX_PERIODS,
            db_path=tool_db_path,
        )["periods"]
    ) == 2

    # screen_stocks：最小 1 条、最大 MAX_LIMIT 条。
    filters = [{"metric": "roe", "op": ">=", "value": 0.1}]
    assert len(screen_stocks(filters, limit=1, db_path=tool_db_path)) == 1
    assert (
        len(
            screen_stocks(
                filters,
                limit=MAX_LIMIT,
                db_path=tool_db_path,
            )
        )
        == 1
    )

    # search_disclosures：最小 1 条、最大 MAX_TOP_K 条。
    assert search_disclosures("商品煤产量", top_k=1) == []
    assert search_disclosures("商品煤产量", top_k=MAX_TOP_K) == []
    assert [call["top_k"] for call in rerank_calls] == [1, MAX_TOP_K]
    assert rerank_calls[0]["candidate_k"] == 20
    assert rerank_calls[1]["candidate_k"] == MAX_TOP_K


def test_tools_handle_empty_or_missing_data_without_error(
    monkeypatch,
    tool_db_path,
):
    """未知股票、无检索候选、无满足条件股票时返回空结构而不是报错。"""
    install_fake_rerank(monkeypatch, results=[])

    unknown_financials = get_financials(
        "000001",
        periods=1,
        db_path=tool_db_path,
    )
    assert unknown_financials["company_name"] is None
    assert unknown_financials["periods"] == []

    unknown_metrics = calc_metrics(
        "000001",
        ["roe"],
        "2025-12-31",
        db_path=tool_db_path,
    )
    assert unknown_metrics["metrics"]["roe"]["value"] is None

    no_match = screen_stocks(
        [{"metric": "roe", "op": ">=", "value": 9.0}],
        db_path=tool_db_path,
    )
    assert no_match == []

    assert search_disclosures("不存在的主题") == []


# ---------------------------------------------------------------------------
# 非法参数统一测试
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    ("tool_name", "invalid_call"),
    [
        (
            "get_financials",
            lambda db_path: get_financials("abc", db_path=db_path),
        ),
        (
            "get_financials",
            lambda db_path: get_financials(
                "601088",
                periods=MAX_PERIODS + 1,
                db_path=db_path,
            ),
        ),
        (
            "calc_metrics",
            lambda db_path: calc_metrics(
                "601088",
                [],
                "2025-12-31",
                db_path=db_path,
            ),
        ),
        (
            "calc_metrics",
            lambda db_path: calc_metrics(
                "601088",
                ["unknown"],
                "2025-12-31",
                db_path=db_path,
            ),
        ),
        (
            "screen_stocks",
            lambda db_path: screen_stocks([], db_path=db_path),
        ),
        (
            "screen_stocks",
            lambda db_path: screen_stocks(
                [{"metric": "roe", "op": ">=", "value": 0.1}],
                limit=MAX_LIMIT + 1,
                db_path=db_path,
            ),
        ),
        (
            "search_disclosures",
            lambda db_path: search_disclosures(""),
        ),
        (
            "search_disclosures",
            lambda db_path: search_disclosures(
                "商品煤产量",
                top_k=MAX_TOP_K + 1,
            ),
        ),
    ],
    ids=[
        "get_financials-invalid-code",
        "get_financials-periods-over-max",
        "calc_metrics-empty-metrics",
        "calc_metrics-unknown-metric",
        "screen_stocks-empty-filters",
        "screen_stocks-limit-over-max",
        "search_disclosures-empty-query",
        "search_disclosures-top-k-over-max",
    ],
)
def test_tools_reject_invalid_arguments_without_side_effects(
    caplog,
    monkeypatch,
    tmp_path,
    tool_name,
    invalid_call,
):
    """非法参数统一抛 ValueError，不触碰数据库或检索服务，并记录审计。"""
    rerank_calls = install_fake_rerank(monkeypatch, results=[])
    db_path = tmp_path / "should-not-exist.duckdb"

    caplog.clear()
    with caplog.at_level(logging.INFO, logger=TOOL_AUDIT_LOGGER_NAME):
        with pytest.raises(ValueError):
            invalid_call(db_path)

    # 参数校验必须在任何 IO 之前完成。
    assert not db_path.exists()
    assert rerank_calls == []

    records = _parse_audit_records(caplog)
    assert len(records) == 1
    assert records[0]["tool"] == tool_name
    assert records[0]["status"] == "invalid_arguments"
    assert records[0]["error_type"] == "ValueError"
    assert records[0]["error_message"]
