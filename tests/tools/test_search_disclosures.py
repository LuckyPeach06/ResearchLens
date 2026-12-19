"""search_disclosures 公告检索工具测试。

所有测试用 monkeypatch 替换内部 _rerank_retrieve，不访问 DashScope、
Qdrant 或网络：
1. 正常结果格式化、分数映射和引用字段；
2. code/year/top_k 参数透传和 code 规范化；
3. 空结果、参数校验、top_k 上限和异常传播。
"""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

import app.tools.disclosures as disclosures_module
from app.tools.disclosures import (
    DEFAULT_CANDIDATE_K,
    MAX_TOP_K,
    search_disclosures,
)


@pytest.fixture(autouse=True)
def block_real_retrieval(monkeypatch: pytest.MonkeyPatch) -> None:
    """默认禁止测试意外调用真实检索服务。"""

    def fail(*args: object, **kwargs: object) -> None:
        raise AssertionError("测试不应访问真实检索服务")

    monkeypatch.setattr(disclosures_module, "_rerank_retrieve", fail)


def install_fake_rerank(
    monkeypatch: pytest.MonkeyPatch,
    *,
    results: list[dict] | None = None,
    error: Exception | None = None,
) -> SimpleNamespace:
    """安装 fake _rerank_retrieve，并返回记录调用参数的 state。"""
    state = SimpleNamespace(calls=[])

    def fake_rerank_retrieve(**kwargs: object) -> list[dict]:
        state.calls.append(kwargs)
        if error is not None:
            raise error
        return results if results is not None else []

    monkeypatch.setattr(
        disclosures_module,
        "_rerank_retrieve",
        fake_rerank_retrieve,
    )
    return state


def make_rag_result(
    *,
    rerank_score: float | None = 0.8867,
    rrf_score: float | None = 0.0325,
    page: int = 42,
) -> dict:
    """构造一条 rerank_retrieve 返回结果。"""
    return {
        "doc_id": "1225064293",
        "code": "601088",
        "company_name": "中国神华",
        "report_year": 2025,
        "page": page,
        "section": "第三节 管理层讨论与分析",
        "section_index": 3,
        "parent_id": "1225064293:sec:3",
        "chunk_index": 123,
        "text": "商品煤产量 3.321 亿吨",
        "index_text": "【中国神华 601088 2025年 第三节 管理层讨论与分析】\n商品煤产量 3.321 亿吨",
        "score": rrf_score,
        "dense_rank": 1,
        "bm25_rank": 2,
        "dense_score": 0.82,
        "bm25_score": 9.1,
        "rerank_score": rerank_score,
        "original_rank": 1,
    }


# ---------------------------------------------------------------------------
# 正常格式化与参数透传
# ---------------------------------------------------------------------------

def test_search_disclosures_formats_page_snippets(monkeypatch):
    """返回带页码的干净片段，并把 rerank_score/RRF score 映射正确。"""
    state = install_fake_rerank(
        monkeypatch,
        results=[
            make_rag_result(rerank_score=0.8867, rrf_score=0.0325, page=42),
            make_rag_result(rerank_score=0.321, rrf_score=0.01, page=43),
        ],
    )

    results = search_disclosures(
        "管理层对煤炭价格的判断",
        code="601088",
        year=2025,
        top_k=3,
    )

    assert state.calls == [
        {
            "query": "管理层对煤炭价格的判断",
            "top_k": 3,
            "candidate_k": DEFAULT_CANDIDATE_K,
            "code": "601088",
            "year": 2025,
        }
    ]

    assert results == [
        {
            "doc_id": "1225064293",
            "code": "601088",
            "company_name": "中国神华",
            "report_year": 2025,
            "page": 42,
            "section": "第三节 管理层讨论与分析",
            "section_index": 3,
            "chunk_index": 123,
            "text": "商品煤产量 3.321 亿吨",
            "score": 0.8867,
            "rrf_score": 0.0325,
        },
        {
            "doc_id": "1225064293",
            "code": "601088",
            "company_name": "中国神华",
            "report_year": 2025,
            "page": 43,
            "section": "第三节 管理层讨论与分析",
            "section_index": 3,
            "chunk_index": 123,
            "text": "商品煤产量 3.321 亿吨",
            "score": 0.321,
            "rrf_score": 0.01,
        },
    ]

    # 内部检索字段不透出到工具返回结构。
    for item in results:
        assert "index_text" not in item
        assert "dense_rank" not in item
        assert "bm25_rank" not in item
        assert "original_rank" not in item

    # 结果可直接交给 JSON/LLM 层。
    json.dumps(results, ensure_ascii=False)


def test_search_disclosures_without_filters_passes_none(monkeypatch):
    """不传 code/year 时向检索链路传 None，默认返回前 5 条。"""
    state = install_fake_rerank(monkeypatch, results=[])

    results = search_disclosures("研发投入情况")

    assert results == []
    assert state.calls == [
        {
            "query": "研发投入情况",
            "top_k": 5,
            "candidate_k": DEFAULT_CANDIDATE_K,
            "code": None,
            "year": None,
        }
    ]


def test_search_disclosures_normalizes_code_whitespace(monkeypatch):
    """code 首尾空白会被规范化后再传给检索链路。"""
    state = install_fake_rerank(monkeypatch, results=[])

    search_disclosures("商品煤产量", code="  601088  ", year=2025)

    assert state.calls[0]["code"] == "601088"


def test_search_disclosures_returns_empty_list_when_no_candidates(monkeypatch):
    """没有检索结果时返回空列表。"""
    install_fake_rerank(monkeypatch, results=[])

    assert search_disclosures("不存在的主题", code="601088", year=2024) == []


def test_search_disclosures_supports_max_top_k_boundary(monkeypatch):
    """top_k 等于 MAX_TOP_K 时通过校验并正确透传。"""
    state = install_fake_rerank(monkeypatch, results=[])

    results = search_disclosures("商品煤产量", top_k=MAX_TOP_K)

    assert results == []
    assert state.calls[0]["top_k"] == MAX_TOP_K
    assert state.calls[0]["candidate_k"] == max(DEFAULT_CANDIDATE_K, MAX_TOP_K)


# ---------------------------------------------------------------------------
# 参数校验
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("query", ["", "   ", None, 123])
def test_search_disclosures_rejects_invalid_query(monkeypatch, query):
    """query 必须是非空字符串。"""
    state = install_fake_rerank(monkeypatch)

    with pytest.raises(ValueError, match="query"):
        search_disclosures(query)  # type: ignore[arg-type]

    assert state.calls == []


@pytest.mark.parametrize(
    "code",
    ["abc", "12345", "1234567", "601088.SH", "６０１０８８", "", 601088],
)
def test_search_disclosures_rejects_invalid_code(monkeypatch, code):
    """code 传入时必须是 6 位数字字符串。"""
    state = install_fake_rerank(monkeypatch)

    with pytest.raises(ValueError, match="code"):
        search_disclosures("商品煤产量", code=code)  # type: ignore[arg-type]

    assert state.calls == []


@pytest.mark.parametrize("year", [0, -1, True, False, 1.5, "2025"])
def test_search_disclosures_rejects_invalid_year(monkeypatch, year):
    """year 传入时必须是正整数。"""
    state = install_fake_rerank(monkeypatch)

    with pytest.raises(ValueError, match="year"):
        search_disclosures("商品煤产量", year=year)  # type: ignore[arg-type]

    assert state.calls == []


@pytest.mark.parametrize(
    "top_k",
    [0, -1, True, False, 1.5, "5", MAX_TOP_K + 1],
)
def test_search_disclosures_rejects_invalid_top_k(monkeypatch, top_k):
    """top_k 必须是 1 到 MAX_TOP_K 的非 bool 正整数。"""
    state = install_fake_rerank(monkeypatch)

    with pytest.raises(ValueError, match="top_k"):
        search_disclosures("商品煤产量", top_k=top_k)  # type: ignore[arg-type]

    assert state.calls == []


# ---------------------------------------------------------------------------
# 异常传播
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "error",
    [
        RuntimeError("Rerank 请求失败：timeout"),
        ValueError("检索集参数错误"),
    ],
)
def test_search_disclosures_propagates_retrieval_errors(monkeypatch, error):
    """检索链路的 RuntimeError / ValueError 原样向上抛出。"""
    install_fake_rerank(monkeypatch, error=error)

    with pytest.raises(type(error), match=str(error)):
        search_disclosures("商品煤产量", code="601088", year=2025)
