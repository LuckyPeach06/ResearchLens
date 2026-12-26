"""Retrieve 节点测试。

使用 ``monkeypatch`` 替换 ``search_disclosures``，测试不访问 Qdrant、
Embedding 或 Rerank 服务。覆盖：

1. 正常检索：docs 原样透传，citations 按 (doc_id, page) 去重保序且只含定位字段；
2. 检索为空：返回空 docs/citations 与提示，不伪造占位文档；
3. 问题缺失/空白：不调用检索工具，返回提示；
4. 参数透传：query、code、top_k 以及 time_scope.years 解析后的 year；
5. 不修改入参 state，工具异常原样向上抛出；
6. 在最小 LangGraph 图中写入的字段可被下游节点读取并正确合并。
"""

from __future__ import annotations

from copy import deepcopy
from typing import Any

import pytest
from langgraph.graph import END, START, StateGraph

import app.agent.nodes.retrieve as retrieve_module
from app.agent.nodes.retrieve import (
    DEFAULT_TOP_K,
    EMPTY_RESULTS_NOTICE,
    MISSING_QUESTION_NOTICE,
    retrieve,
)
from app.agent.state import ResearchState


CITATION_FIELDS = {"doc_id", "code", "company_name", "report_year", "page"}


def _make_doc(
    doc_id: str = "doc-1",
    page: int = 12,
    **overrides: Any,
) -> dict[str, Any]:
    """构造一条符合 search_disclosures 返回结构的测试片段。"""
    doc: dict[str, Any] = {
        "doc_id": doc_id,
        "code": "601088",
        "company_name": "中国神华",
        "report_year": 2025,
        "page": page,
        "section": "第三节 管理层讨论与分析",
        "section_index": 3,
        "chunk_index": 1,
        "text": "原文片段",
        "score": 0.92,
        "rrf_score": 0.5,
    }
    doc.update(overrides)
    return doc


def test_retrieve_passes_docs_and_builds_deduped_citations(monkeypatch):
    """docs 原样透传；citations 按 (doc_id, page) 去重保序且只含定位字段。"""
    docs = [
        _make_doc("doc-b", 8, section="第二节", chunk_index=1),
        _make_doc(
            "doc-a",
            3,
            code="600519",
            company_name="贵州茅台",
            chunk_index=4,
        ),
        _make_doc(
            "doc-b",
            8,
            section="第三节",
            chunk_index=7,
            text="同页另一章节的另一片段",
        ),
        _make_doc("doc-b", 9, chunk_index=8),
    ]
    monkeypatch.setattr(
        retrieve_module,
        "search_disclosures",
        lambda **kwargs: docs,
    )

    result = retrieve(
        {"question": "中国神华 2025 年营收多少？", "code": "601088"}
    )

    assert result["docs"] == docs
    assert result["citations"] == [
        {
            "doc_id": "doc-b",
            "code": "601088",
            "company_name": "中国神华",
            "report_year": 2025,
            "page": 8,
        },
        {
            "doc_id": "doc-a",
            "code": "600519",
            "company_name": "贵州茅台",
            "report_year": 2025,
            "page": 3,
        },
        {
            "doc_id": "doc-b",
            "code": "601088",
            "company_name": "中国神华",
            "report_year": 2025,
            "page": 9,
        },
    ]
    for citation in result["citations"]:
        assert set(citation) == CITATION_FIELDS
        assert "section" not in citation
        assert "text" not in citation
        assert "score" not in citation


def test_retrieve_empty_results_returns_empty_lists_and_notice(monkeypatch):
    """检索结果为空时返回空 docs/citations 与提示，不写入伪造文档。"""
    monkeypatch.setattr(
        retrieve_module,
        "search_disclosures",
        lambda **kwargs: [],
    )

    result = retrieve({"question": "查询一个不存在的主题"})

    assert result == {
        "docs": [],
        "citations": [],
        "notices": [EMPTY_RESULTS_NOTICE],
    }


@pytest.mark.parametrize(
    "state",
    [
        {},
        {"question": None},
        {"question": ""},
        {"question": "   "},
        {"question": 123},
    ],
    ids=["missing", "none", "empty", "whitespace", "not-string"],
)
def test_retrieve_invalid_question_skips_search_and_adds_notice(
    monkeypatch,
    state,
):
    """问题缺失或无效时不调用检索工具，直接返回提示。"""

    def fail_search(**kwargs: Any) -> list[dict[str, Any]]:
        raise AssertionError("问题无效时不应调用检索工具")

    monkeypatch.setattr(retrieve_module, "search_disclosures", fail_search)

    result = retrieve(state)

    assert result == {
        "docs": [],
        "citations": [],
        "notices": [MISSING_QUESTION_NOTICE],
    }


@pytest.mark.parametrize(
    ("time_scope", "expected_year"),
    [
        (None, None),
        ({}, None),
        ({"years": []}, None),
        ({"years": [2025]}, 2025),
        ({"years": [2024, 2025]}, None),
        ({"years": ["2025"]}, None),
    ],
    ids=[
        "none",
        "empty-scope",
        "empty-years",
        "single-year",
        "multiple-years",
        "non-int-year",
    ],
)
def test_retrieve_forwards_query_code_year_and_top_k(
    monkeypatch,
    time_scope,
    expected_year,
):
    """query/code/top_k 透传给工具，仅单一明确年份时下推 year 过滤。"""
    captured: list[dict[str, Any]] = []

    def fake_search(**kwargs: Any) -> list[dict[str, Any]]:
        captured.append(kwargs)
        return [_make_doc()]

    monkeypatch.setattr(retrieve_module, "search_disclosures", fake_search)

    state: dict[str, Any] = {
        "question": "  中国神华 2025 年营收多少？  ",
        "code": "601088",
    }
    if time_scope is not None:
        state["time_scope"] = time_scope

    retrieve(state)

    assert captured == [
        {
            "query": "中国神华 2025 年营收多少？",
            "code": "601088",
            "year": expected_year,
            "top_k": DEFAULT_TOP_K,
        }
    ]


def test_retrieve_multi_codes_calls_per_company_and_merges_docs(monkeypatch):
    """多 codes 按公司顺序检索，合并 docs 去重且 citations 按页去重。"""
    captured: list[dict[str, Any]] = []

    doc_shenhua = _make_doc(
        "doc-a",
        9,
        code="601088",
        company_name="中国神华",
        chunk_index=1,
        text="中国神华第9页",
    )
    doc_shenhua_dup = deepcopy(doc_shenhua)
    doc_shenhua_other_chunk = _make_doc(
        "doc-a",
        9,
        code="601088",
        company_name="中国神华",
        chunk_index=2,
        text="中国神华第9页另一片段",
    )
    doc_changjiang = _make_doc(
        "doc-b",
        12,
        code="600900",
        company_name="长江电力",
        chunk_index=1,
        text="长江电力第12页",
    )

    def fake_search(**kwargs: Any) -> list[dict[str, Any]]:
        captured.append(kwargs)
        if kwargs["code"] == "601088":
            return [doc_shenhua, doc_shenhua_dup, doc_shenhua_other_chunk]
        if kwargs["code"] == "600900":
            return [doc_changjiang]
        return []

    monkeypatch.setattr(retrieve_module, "search_disclosures", fake_search)

    result = retrieve(
        {
            "question": "对比中国神华和长江电力 2025 年的 ROE，谁更高？",
            "codes": [" 601088 ", "601088", "600900", "", None],
            "code": "600519",
            "time_scope": {"years": [2025]},
        }
    )

    assert captured == [
        {
            "query": "对比中国神华和长江电力 2025 年的 ROE，谁更高？",
            "code": "601088",
            "year": 2025,
            "top_k": DEFAULT_TOP_K,
        },
        {
            "query": "对比中国神华和长江电力 2025 年的 ROE，谁更高？",
            "code": "600900",
            "year": 2025,
            "top_k": DEFAULT_TOP_K,
        },
    ]
    assert result["docs"] == [
        doc_shenhua,
        doc_shenhua_other_chunk,
        doc_changjiang,
    ]
    assert result["citations"] == [
        {
            "doc_id": "doc-a",
            "code": "601088",
            "company_name": "中国神华",
            "report_year": 2025,
            "page": 9,
        },
        {
            "doc_id": "doc-b",
            "code": "600900",
            "company_name": "长江电力",
            "report_year": 2025,
            "page": 12,
        },
    ]
    assert "notices" not in result


def test_retrieve_multi_codes_all_empty_returns_notice(monkeypatch):
    """多公司检索全部为空时返回空列表与 EMPTY_RESULTS_NOTICE。"""
    captured: list[dict[str, Any]] = []

    def fake_search(**kwargs: Any) -> list[dict[str, Any]]:
        captured.append(kwargs)
        return []

    monkeypatch.setattr(retrieve_module, "search_disclosures", fake_search)

    result = retrieve(
        {
            "question": "对比隆基绿能和五粮液 2025 年的毛利率",
            "codes": ["601012", "000858"],
        }
    )

    assert [call["code"] for call in captured] == ["601012", "000858"]
    assert result == {
        "docs": [],
        "citations": [],
        "notices": [EMPTY_RESULTS_NOTICE],
    }


def test_retrieve_multi_codes_partial_empty_keeps_other_company_docs(monkeypatch):
    """部分公司检索为空时不伪造占位文档，保留其他公司结果且不写空结果提示。"""
    doc = _make_doc("doc-a", 9, code="601088", company_name="中国神华")

    def fake_search(**kwargs: Any) -> list[dict[str, Any]]:
        if kwargs["code"] == "601088":
            return [doc]
        return []

    monkeypatch.setattr(retrieve_module, "search_disclosures", fake_search)

    result = retrieve(
        {
            "question": "对比中国神华和长江电力的 ROE",
            "codes": ["601088", "600900"],
        }
    )

    assert result["docs"] == [doc]
    assert len(result["citations"]) == 1
    assert result["citations"][0]["code"] == "601088"
    assert "notices" not in result


def test_retrieve_does_not_mutate_input_state(monkeypatch):
    """节点只返回增量字段，不修改传入的 state。"""
    monkeypatch.setattr(
        retrieve_module,
        "search_disclosures",
        lambda **kwargs: [_make_doc()],
    )
    state = {
        "question": "中国神华 2025 年营收多少？",
        "code": "601088",
        "time_scope": {"mode": "explicit", "years": [2025]},
        "docs": [{"doc_id": "existing"}],
    }
    original_state = deepcopy(state)

    retrieve(state)

    assert state == original_state


def test_retrieve_propagates_tool_runtime_error(monkeypatch):
    """工具层外部服务异常原样向上抛出，由后续重试/降级机制处理。"""

    def fail_search(**kwargs: Any) -> list[dict[str, Any]]:
        raise RuntimeError("检索服务暂不可用")

    monkeypatch.setattr(retrieve_module, "search_disclosures", fail_search)

    with pytest.raises(RuntimeError, match="检索服务暂不可用"):
        retrieve({"question": "中国神华 2025 年营收多少？"})


def test_retrieve_node_writes_state_readable_by_downstream_node(monkeypatch):
    """在 LangGraph 最小图中，下游节点可读取 retrieve 写入的 docs/citations。"""
    docs = [_make_doc("doc-b", 8), _make_doc("doc-b", 8, chunk_index=2)]
    monkeypatch.setattr(
        retrieve_module,
        "search_disclosures",
        lambda **kwargs: docs,
    )

    def downstream(state: ResearchState) -> dict[str, Any]:
        assert state["docs"] == docs
        assert len(state["citations"]) == 1
        assert state["citations"][0]["doc_id"] == "doc-b"
        return {"answer": "下游节点已读取检索结果"}

    graph = StateGraph(ResearchState)
    graph.add_node("retrieve", retrieve)
    graph.add_node("downstream", downstream)
    graph.add_edge(START, "retrieve")
    graph.add_edge("retrieve", "downstream")
    graph.add_edge("downstream", END)

    result = graph.compile().invoke({"question": "中国神华 2025 年营收多少？"})

    assert result["docs"] == docs
    assert len(result["citations"]) == 1
    assert result["answer"] == "下游节点已读取检索结果"


def test_retrieve_filters_low_score_results(monkeypatch):
    """低于 Rerank 阈值的片段被丢弃，仅保留相关片段生成 citations。"""
    docs = [
        _make_doc("doc-high", 1, score=0.35),
        _make_doc("doc-low", 2, score=0.05),
        _make_doc("doc-edge", 3, score=0.10),
    ]
    monkeypatch.setattr(
        retrieve_module,
        "search_disclosures",
        lambda **kwargs: docs,
    )

    result = retrieve({"question": "中国神华 ROE 多少？"})

    assert [doc["doc_id"] for doc in result["docs"]] == ["doc-high", "doc-edge"]
    assert [item["doc_id"] for item in result["citations"]] == [
        "doc-high",
        "doc-edge",
    ]
    assert "notices" not in result


def test_retrieve_all_low_score_returns_empty_and_notice(monkeypatch):
    """全部片段低于阈值时视为无有效证据：docs/citations 为空并给出提示。"""
    docs = [_make_doc("doc-low-1", 1, score=0.01), _make_doc("doc-low-2", 2, score=0.0)]
    monkeypatch.setattr(
        retrieve_module,
        "search_disclosures",
        lambda **kwargs: docs,
    )

    result = retrieve({"question": "阿巴阿巴"})

    assert result == {
        "docs": [],
        "citations": [],
        "notices": [EMPTY_RESULTS_NOTICE],
    }


def test_retrieve_keeps_docs_without_score(monkeypatch):
    """缺少数值 score 的片段无法判断相关性时保留（兼容旧数据/测试桩）。"""
    doc = _make_doc("doc-legacy", 6)
    doc.pop("score")
    monkeypatch.setattr(
        retrieve_module,
        "search_disclosures",
        lambda **kwargs: [doc],
    )

    result = retrieve({"question": "中国神华 2025 年营收多少？"})

    assert result["docs"] == [doc]
    assert len(result["citations"]) == 1


def test_retrieve_node_merges_empty_notice_into_graph_state(monkeypatch):
    """检索为空时 notices 会合并进共享状态并被下游节点读取。"""
    monkeypatch.setattr(
        retrieve_module,
        "search_disclosures",
        lambda **kwargs: [],
    )

    def downstream(state: ResearchState) -> dict[str, Any]:
        assert state["docs"] == []
        assert state["citations"] == []
        assert state["notices"] == [EMPTY_RESULTS_NOTICE]
        return {"answer": "未检索到相关原文"}

    graph = StateGraph(ResearchState)
    graph.add_node("retrieve", retrieve)
    graph.add_node("downstream", downstream)
    graph.add_edge(START, "retrieve")
    graph.add_edge("retrieve", "downstream")
    graph.add_edge("downstream", END)

    result = graph.compile().invoke({"question": "查询一个不存在的主题"})

    assert result["notices"] == [EMPTY_RESULTS_NOTICE]
    assert result["answer"] == "未检索到相关原文"
