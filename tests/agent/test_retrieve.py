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
import app.rag.query_transform as query_transform_module
from app.agent.graph import prepare_turn
from app.agent.nodes.retrieve import (
    DEFAULT_TOP_K,
    EMPTY_RESULTS_NOTICE,
    MAX_MERGED_DOCS,
    MAX_MULTI_YEAR_CALLS,
    MAX_MULTI_YEAR_DOCS,
    MISSING_QUESTION_NOTICE,
    MULTI_YEAR_EMPTY_NOTICE_TEMPLATE,
    MULTI_YEAR_TOP_K,
    MULTI_YEAR_TRUNCATED_NOTICE,
    SUB_QUERY_TOP_K,
    _select_multi_year_docs,
    retrieve,
)
from app.agent.state import ResearchState
from app.llm import LLMResponse
from app.rag.query_transform import clear_query_cache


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
        ({"years": ["2025"]}, None),
    ],
    ids=[
        "none",
        "empty-scope",
        "empty-years",
        "single-year",
        "non-int-year",
    ],
)
def test_retrieve_forwards_query_code_year_and_top_k(
    monkeypatch,
    time_scope,
    expected_year,
):
    """单年或缺失时间范围时透传 query/code/top_k，仅单一明确年份下推 year。"""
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


# ---------------------------------------------------------------------------
# 查询改写接入
# ---------------------------------------------------------------------------

def test_retrieve_fuzzy_question_rewrites_and_merges_sub_queries(monkeypatch):
    """模糊指代 + 并列双主题：改写主查询并执行子查询，合并去重保序。"""
    clear_query_cache()
    captured: list[dict[str, Any]] = []
    primary = "中国神华 2025年 它的毛利率和 ROE 是多少？"
    sub_gross = "中国神华 2025年 毛利率"
    sub_roe = "中国神华 2025年 净资产收益率"
    doc_primary_1 = _make_doc("doc-a", 10, chunk_index=1, text="主查询片段1")
    doc_primary_2 = _make_doc("doc-a", 11, chunk_index=2, text="主查询片段2")
    doc_sub_1 = _make_doc("doc-b", 12, chunk_index=3, text="毛利率子查询片段")
    doc_sub_2 = _make_doc("doc-c", 13, chunk_index=4, text="ROE子查询片段")

    def fake_search(**kwargs: Any) -> list[dict[str, Any]]:
        captured.append(kwargs)
        if kwargs["query"] == primary:
            return [doc_primary_1, doc_primary_2]
        if kwargs["query"] == sub_gross:
            # 第一条与主查询重复，合并时去重；第二条为新增片段。
            return [doc_primary_1, doc_sub_1]
        if kwargs["query"] == sub_roe:
            return [doc_sub_2]
        return []

    monkeypatch.setattr(retrieve_module, "search_disclosures", fake_search)

    result = retrieve(
        {
            "question": "它的毛利率和 ROE 是多少？",
            "code": "601088",
            "time_scope": {"years": [2025]},
        }
    )

    assert [call["query"] for call in captured] == [primary, sub_gross, sub_roe]
    assert [call["top_k"] for call in captured] == [
        DEFAULT_TOP_K,
        SUB_QUERY_TOP_K,
        SUB_QUERY_TOP_K,
    ]
    assert all(call["code"] == "601088" for call in captured)
    assert all(call["year"] == 2025 for call in captured)
    assert result["docs"] == [
        doc_primary_1,
        doc_primary_2,
        doc_sub_1,
        doc_sub_2,
    ]
    assert [citation["page"] for citation in result["citations"]] == [
        10,
        11,
        12,
        13,
    ]
    assert result["query_rewrite"] == {
        "original": "它的毛利率和 ROE 是多少？",
        "rewritten": primary,
        "sub_queries": [sub_gross, sub_roe],
        "applied_rules": [
            "pronoun_reference",
            "context_company",
            "multi_aspect",
            "context_year",
        ],
        "used_llm": False,
        "cache_hit": False,
    }
    assert "usage" not in result


def test_retrieve_merges_sub_query_results_and_caps_total_docs(monkeypatch):
    """主查询 + 子查询合并后最多保留 MAX_MERGED_DOCS 条，主查询结果在前。"""
    clear_query_cache()
    primary_docs = [
        _make_doc(f"primary-{index}", index, chunk_index=index, score=0.9)
        for index in range(1, 6)
    ]
    sub_docs = [
        _make_doc(f"sub-{index}", 100 + index, chunk_index=index, score=0.8)
        for index in range(1, 4)
    ]
    sub2_docs = [
        _make_doc(f"sub2-{index}", 200 + index, chunk_index=index, score=0.7)
        for index in range(1, 4)
    ]
    call_counter = {"count": 0}

    def fake_search(**kwargs: Any) -> list[dict[str, Any]]:
        call_counter["count"] += 1
        if call_counter["count"] == 1:
            return primary_docs
        if call_counter["count"] == 2:
            return sub_docs
        return sub2_docs

    monkeypatch.setattr(retrieve_module, "search_disclosures", fake_search)

    result = retrieve(
        {
            "question": "中国神华 2025 年营收和净利润分别是多少？",
            "code": "601088",
            "time_scope": {"years": [2025]},
        }
    )

    assert call_counter["count"] == 3
    assert len(result["docs"]) == MAX_MERGED_DOCS
    assert [doc["doc_id"] for doc in result["docs"][:5]] == [
        "primary-1",
        "primary-2",
        "primary-3",
        "primary-4",
        "primary-5",
    ]
    assert [doc["doc_id"] for doc in result["docs"][5:]] == [
        "sub-1",
        "sub-2",
        "sub-3",
    ]


def test_retrieve_sub_query_failure_degrades_to_primary_results(monkeypatch, caplog):
    """子查询检索抛异常时记录告警并保留主查询与其他子查询结果。"""
    clear_query_cache()
    doc_primary = _make_doc("doc-a", 10, chunk_index=1, text="主查询片段")
    doc_sub_2 = _make_doc("doc-b", 13, chunk_index=4, text="第二条子查询片段")
    queries: list[str] = []

    def fake_search(**kwargs: Any) -> list[dict[str, Any]]:
        query = kwargs["query"]
        queries.append(query)
        if len(queries) == 1:
            return [doc_primary]
        if len(queries) == 2:
            raise RuntimeError("子查询检索超时")
        return [doc_sub_2]

    monkeypatch.setattr(retrieve_module, "search_disclosures", fake_search)

    with caplog.at_level("WARNING", logger="app.agent.nodes.retrieve"):
        result = retrieve(
            {
                "question": "它的毛利率和 ROE 是多少？",
                "code": "601088",
                "time_scope": {"years": [2025]},
            }
        )

    assert len(queries) == 3
    assert result["docs"] == [doc_primary, doc_sub_2]
    assert [item["page"] for item in result["citations"]] == [10, 13]
    assert result["query_rewrite"]["sub_queries"] == [
        "中国神华 2025年 毛利率",
        "中国神华 2025年 净资产收益率",
    ]
    assert "notices" not in result
    assert any("子查询检索失败" in record.message for record in caplog.records)


def test_retrieve_multi_codes_skips_sub_queries(monkeypatch):
    """多公司问题每家只执行主查询，不展开子查询。"""
    clear_query_cache()
    captured: list[dict[str, Any]] = []
    doc_a = _make_doc("doc-a", 9, code="601088", company_name="中国神华")
    doc_b = _make_doc("doc-b", 12, code="600900", company_name="长江电力")

    def fake_search(**kwargs: Any) -> list[dict[str, Any]]:
        captured.append(kwargs)
        return [doc_a] if kwargs["code"] == "601088" else [doc_b]

    monkeypatch.setattr(retrieve_module, "search_disclosures", fake_search)

    result = retrieve(
        {
            "question": "中国神华和长江电力 2025 年营收和毛利率分别是多少？",
            "codes": ["601088", "600900"],
            "time_scope": {"years": [2025]},
        }
    )

    assert len(captured) == 2
    assert [call["code"] for call in captured] == ["601088", "600900"]
    assert all(call["top_k"] == DEFAULT_TOP_K for call in captured)
    assert captured[0]["query"] == captured[1]["query"]
    assert "query_rewrite" in result
    assert result["docs"] == [doc_a, doc_b]


def test_retrieve_llm_rewrite_adds_usage_and_metadata(monkeypatch):
    """启用 LLM 改写时采用模型查询，并把 usage 与元信息写入增量状态。"""
    clear_query_cache()
    captured: list[dict[str, Any]] = []

    def fake_search(**kwargs: Any) -> list[dict[str, Any]]:
        captured.append(kwargs)
        return [_make_doc()]

    def fake_llm(prompt: str) -> LLMResponse:
        return LLMResponse(
            content='{"queries": ["中国神华 2025年 净利润"]}',
            model="fake-model",
            usage={"prompt_tokens": 18, "completion_tokens": 6},
            latency_ms=1.0,
        )

    monkeypatch.setattr(retrieve_module, "search_disclosures", fake_search)
    monkeypatch.setattr(
        query_transform_module,
        "invoke_llm",
        fake_llm,
    )
    monkeypatch.setattr(
        retrieve_module.settings,
        "query_transform_llm_enabled",
        True,
    )

    result = retrieve(
        {
            "question": "那它的净利润是多少？",
            "code": "601088",
            "time_scope": {"years": [2025]},
        }
    )

    assert captured[0]["query"] == "中国神华 2025年 净利润"
    assert result["usage"] == {"prompt_tokens": 18, "completion_tokens": 6}
    assert result["query_rewrite"]["used_llm"] is True
    assert result["query_rewrite"]["rewritten"] == "中国神华 2025年 净利润"
    assert result["query_rewrite"]["applied_rules"] == ["llm"]


def test_retrieve_query_transform_disabled_keeps_original_query(monkeypatch):
    """关闭查询改写开关时完全走旧逻辑，不产生改写元信息。"""
    captured: list[dict[str, Any]] = []

    def fake_search(**kwargs: Any) -> list[dict[str, Any]]:
        captured.append(kwargs)
        return [_make_doc()]

    monkeypatch.setattr(retrieve_module, "search_disclosures", fake_search)
    monkeypatch.setattr(
        retrieve_module.settings,
        "query_transform_enabled",
        False,
    )

    result = retrieve(
        {
            "question": "  神华去年卖了多少煤？  ",
            "code": "601088",
            "time_scope": {"years": [2025]},
        }
    )

    assert captured == [
        {
            "query": "神华去年卖了多少煤？",
            "code": "601088",
            "year": 2025,
            "top_k": DEFAULT_TOP_K,
        }
    ]
    assert "query_rewrite" not in result


def test_retrieve_clear_question_does_not_write_rewrite_metadata(monkeypatch):
    """清晰问题不改写也不写 query_rewrite 元信息，保持旧状态契约。"""
    monkeypatch.setattr(
        retrieve_module,
        "search_disclosures",
        lambda **kwargs: [_make_doc()],
    )

    result = retrieve(
        {
            "question": "中国神华 2025 年营收多少？",
            "code": "601088",
            "time_scope": {"years": [2025]},
        }
    )

    assert "query_rewrite" not in result


def test_prepare_turn_resets_query_rewrite_state():
    """每轮开始前 prepare_turn 清空上一轮的查询改写元信息。"""
    update = prepare_turn(
        {
            "question": "中国神华 2025 年营收多少？",
            "query_rewrite": {"original": "旧问题", "rewritten": "旧改写"},
        }
    )

    assert update["query_rewrite"] == {}


# ---------------------------------------------------------------------------
# 最小多年度检索
# ---------------------------------------------------------------------------

def test_retrieve_multi_years_calls_each_year_in_order_and_keeps_report_year(
    monkeypatch,
):
    """多年度按年份升序逐年调用，每年 Top3，结果保序且保留 report_year。"""
    clear_query_cache()
    captured: list[dict[str, Any]] = []

    def fake_search(**kwargs: Any) -> list[dict[str, Any]]:
        captured.append(kwargs)
        year = kwargs["year"]
        return [
            _make_doc(
                f"doc-{year}-a",
                10 + (year - 2020) * 2,
                report_year=year,
                chunk_index=1,
                text=f"{year} 年片段A",
            ),
            _make_doc(
                f"doc-{year}-b",
                11 + (year - 2020) * 2,
                report_year=year,
                chunk_index=2,
                text=f"{year} 年片段B",
            ),
        ]

    monkeypatch.setattr(retrieve_module, "search_disclosures", fake_search)

    result = retrieve(
        {
            "question": "中国神华 ROE 是多少？",
            "code": "601088",
            "time_scope": {"years": [2022, 2020, 2021]},
        }
    )

    assert [call["year"] for call in captured] == [2020, 2021, 2022]
    assert all(call["code"] == "601088" for call in captured)
    assert all(call["top_k"] == MULTI_YEAR_TOP_K for call in captured)
    assert len({call["query"] for call in captured}) == 1
    assert [doc["report_year"] for doc in result["docs"]] == [
        2020,
        2020,
        2021,
        2021,
        2022,
        2022,
    ]
    assert [citation["report_year"] for citation in result["citations"]] == [
        2020,
        2020,
        2021,
        2021,
        2022,
        2022,
    ]
    assert "notices" not in result


def test_retrieve_multi_years_missing_year_writes_notice_without_fake_docs(
    monkeypatch,
):
    """某个年份检索为空时保留其他年份结果，并写明年份提示且不伪造文档。"""
    clear_query_cache()
    captured: list[dict[str, Any]] = []

    def fake_search(**kwargs: Any) -> list[dict[str, Any]]:
        captured.append(kwargs)
        year = kwargs["year"]
        if year == 2021:
            return []
        return [
            _make_doc(
                f"doc-{year}",
                10 + (year - 2020),
                report_year=year,
                text=f"{year} 年片段",
            )
        ]

    monkeypatch.setattr(retrieve_module, "search_disclosures", fake_search)

    result = retrieve(
        {
            "question": "中国神华 ROE 是多少？",
            "code": "601088",
            "time_scope": {"years": [2020, 2021, 2022]},
        }
    )

    assert [call["year"] for call in captured] == [2020, 2021, 2022]
    assert [doc["report_year"] for doc in result["docs"]] == [2020, 2022]
    assert result["notices"] == [
        MULTI_YEAR_EMPTY_NOTICE_TEMPLATE.format(years="2021")
    ]


def test_retrieve_multi_years_low_score_year_treated_as_empty(monkeypatch):
    """某年只有低于相关性阈值的片段时视为该年空结果并写提示。"""
    clear_query_cache()

    def fake_search(**kwargs: Any) -> list[dict[str, Any]]:
        year = kwargs["year"]
        if year == 2020:
            return [_make_doc("low", 1, report_year=2020, score=0.01)]
        return [_make_doc("ok", 2, report_year=year, score=0.9)]

    monkeypatch.setattr(retrieve_module, "search_disclosures", fake_search)

    result = retrieve(
        {
            "question": "中国神华 ROE 是多少？",
            "code": "601088",
            "time_scope": {"years": [2020, 2021]},
        }
    )

    assert [doc["doc_id"] for doc in result["docs"]] == ["ok"]
    assert result["notices"] == [
        MULTI_YEAR_EMPTY_NOTICE_TEMPLATE.format(years="2020")
    ]


def test_retrieve_multi_years_all_empty_returns_notices(monkeypatch):
    """多年份全部为空时返回空结果、统一空结果提示和年份提示。"""
    monkeypatch.setattr(
        retrieve_module,
        "search_disclosures",
        lambda **kwargs: [],
    )

    result = retrieve(
        {
            "question": "中国神华 ROE 是多少？",
            "code": "601088",
            "time_scope": {"years": [2020, 2021]},
        }
    )

    assert result == {
        "docs": [],
        "citations": [],
        "notices": [
            EMPTY_RESULTS_NOTICE,
            MULTI_YEAR_EMPTY_NOTICE_TEMPLATE.format(years="2020、2021"),
        ],
    }


def test_retrieve_multi_years_caps_at_max_docs_and_keeps_every_year(monkeypatch):
    """6 年 × 每年 2 条超过上限 8 条时，仍保证每个有结果的年份至少 1 条。"""
    clear_query_cache()
    years = [2020, 2021, 2022, 2023, 2024, 2025]

    def fake_search(**kwargs: Any) -> list[dict[str, Any]]:
        year = kwargs["year"]
        return [
            _make_doc(
                f"doc-{year}-{index}",
                index,
                report_year=year,
                chunk_index=index,
                text=f"{year} 片段{index}",
            )
            for index in (1, 2)
        ]

    monkeypatch.setattr(retrieve_module, "search_disclosures", fake_search)

    result = retrieve(
        {
            "question": "中国神华 ROE 是多少？",
            "code": "601088",
            "time_scope": {"years": years},
        }
    )

    assert len(result["docs"]) == MAX_MULTI_YEAR_DOCS == 8
    assert {doc["report_year"] for doc in result["docs"]} == set(years)
    doc_years = [doc["report_year"] for doc in result["docs"]]
    assert doc_years == sorted(doc_years)
    assert len(result["citations"]) <= MAX_MULTI_YEAR_DOCS
    assert "notices" not in result


def test_select_multi_year_docs_picks_highest_score_extras_across_years():
    """每年保底一条后，剩余名额按 rerank 分数全局选择而非优先最早年份。"""
    year_buckets = {
        2020: [
            _make_doc("2020-a", 1, report_year=2020, score=0.90),
            _make_doc("2020-b", 2, report_year=2020, score=0.20),
        ],
        2021: [
            _make_doc("2021-a", 1, report_year=2021, score=0.80),
        ],
        2023: [
            _make_doc("2023-a", 1, report_year=2023, score=0.70),
            _make_doc("2023-b", 2, report_year=2023, score=0.95),
            _make_doc("2023-c", 3, report_year=2023, score=0.60),
        ],
    }

    selected = _select_multi_year_docs(
        year_buckets,
        [2020, 2021, 2023],
        max_docs=4,
    )

    # 2020/2021/2023 各保底第 1 条后，唯一剩余名额给全局最高分的 2023-b。
    assert [doc["doc_id"] for doc in selected] == [
        "2020-a",
        "2021-a",
        "2023-a",
        "2023-b",
    ]


def test_select_multi_year_docs_tie_score_falls_back_to_year_order():
    """剩余候选同分时按年份升序、原顺序稳定选择。"""
    year_buckets = {
        2020: [
            _make_doc("2020-a", 1, report_year=2020, score=0.50),
            _make_doc("2020-b", 2, report_year=2020, score=0.50),
        ],
        2021: [
            _make_doc("2021-a", 1, report_year=2021, score=0.50),
            _make_doc("2021-b", 2, report_year=2021, score=0.50),
        ],
        2023: [
            _make_doc("2023-a", 1, report_year=2023, score=0.50),
            _make_doc("2023-b", 2, report_year=2023, score=0.50),
        ],
    }

    selected = _select_multi_year_docs(
        year_buckets,
        [2020, 2021, 2023],
        max_docs=4,
    )

    assert [doc["doc_id"] for doc in selected] == [
        "2020-a",
        "2020-b",
        "2021-a",
        "2023-a",
    ]


def test_retrieve_multi_years_uses_top3_and_keeps_late_year_extra(monkeypatch):
    """多年度每年取 Top3，较晚年份的高分备选页能进入最终 8 条结果。"""
    clear_query_cache()
    captured: list[dict[str, Any]] = []

    def fake_search(**kwargs: Any) -> list[dict[str, Any]]:
        captured.append(kwargs)
        year = kwargs["year"]
        if year == 2023:
            scores = (0.60, 0.50, 0.99)
        else:
            base = {2020: 0.90, 2021: 0.80, 2022: 0.70}[year]
            scores = (base, 0.10, 0.10)
        return [
            _make_doc(
                f"doc-{year}-{index}",
                index,
                report_year=year,
                chunk_index=index,
                text=f"{year} 片段{index}",
                score=score,
            )
            for index, score in enumerate(scores, start=1)
        ]

    monkeypatch.setattr(retrieve_module, "search_disclosures", fake_search)

    result = retrieve(
        {
            "question": "中国神华最近几年营业收入是多少？",
            "code": "601088",
            "time_scope": {"years": [2020, 2021, 2022, 2023]},
        }
    )

    assert MULTI_YEAR_TOP_K == 3
    assert all(call["top_k"] == 3 for call in captured)
    assert len(result["docs"]) == MAX_MULTI_YEAR_DOCS == 8
    doc_ids = [doc["doc_id"] for doc in result["docs"]]
    # 2023 年第 2、3 条高分备选页都进入最终结果。
    assert "doc-2023-2" in doc_ids
    assert "doc-2023-3" in doc_ids
    doc_years = [doc["report_year"] for doc in result["docs"]]
    assert doc_years == sorted(doc_years)
    assert set(doc_years) == {2020, 2021, 2022, 2023}


def test_retrieve_multi_years_dedupes_identical_docs(monkeypatch):
    """同一片段在同一年重复返回时按身份去重，引用同步去重。"""
    clear_query_cache()
    duplicate = _make_doc(
        "doc-dup",
        8,
        report_year=2020,
        chunk_index=1,
        text="重复片段",
    )
    other = _make_doc(
        "doc-other",
        9,
        report_year=2021,
        chunk_index=1,
        text="另一年片段",
    )

    def fake_search(**kwargs: Any) -> list[dict[str, Any]]:
        if kwargs["year"] == 2020:
            return [duplicate, deepcopy(duplicate)]
        return [other]

    monkeypatch.setattr(retrieve_module, "search_disclosures", fake_search)

    result = retrieve(
        {
            "question": "中国神华 ROE 是多少？",
            "code": "601088",
            "time_scope": {"years": [2020, 2021]},
        }
    )

    assert result["docs"] == [duplicate, other]
    assert len(result["citations"]) == 2


def test_retrieve_multi_company_multi_year_caps_calls_and_notice(monkeypatch):
    """多公司 × 多年份总调用不超过 12 次，超出时写截断提示。"""
    clear_query_cache()
    captured: list[dict[str, Any]] = []
    codes = ["601088", "600900", "600519"]

    def fake_search(**kwargs: Any) -> list[dict[str, Any]]:
        captured.append(kwargs)
        year = kwargs["year"]
        code = kwargs["code"]
        return [
            _make_doc(
                f"doc-{code}-{year}",
                10,
                code=code,
                company_name=f"公司{code}",
                report_year=year,
                chunk_index=1,
                text=f"{code} {year} 片段",
            )
        ]

    monkeypatch.setattr(retrieve_module, "search_disclosures", fake_search)

    result = retrieve(
        {
            "question": "这几家公司 ROE 走势如何？",
            "codes": codes,
            "time_scope": {"years": [2020, 2021, 2022, 2023, 2024, 2025]},
        }
    )

    assert len(captured) == MAX_MULTI_YEAR_CALLS == 12
    assert [call["year"] for call in captured] == [
        2020,
        2020,
        2020,
        2021,
        2021,
        2021,
        2022,
        2022,
        2022,
        2023,
        2023,
        2023,
    ]
    assert [call["code"] for call in captured[:3]] == codes
    assert len(result["docs"]) <= MAX_MULTI_YEAR_DOCS
    assert MULTI_YEAR_TRUNCATED_NOTICE in result["notices"]


def test_retrieve_multi_years_skips_query_rewrite_sub_queries(monkeypatch):
    """多年份场景只执行年份循环主查询，不展开查询改写子查询。"""
    clear_query_cache()
    captured: list[dict[str, Any]] = []

    def fake_search(**kwargs: Any) -> list[dict[str, Any]]:
        captured.append(kwargs)
        year = kwargs["year"]
        return [
            _make_doc(
                f"doc-{year}",
                10 + (year - 2024),
                report_year=year,
                text=f"{year} 片段",
            )
        ]

    monkeypatch.setattr(retrieve_module, "search_disclosures", fake_search)

    result = retrieve(
        {
            "question": "它的毛利率和 ROE 是多少？",
            "code": "601088",
            "time_scope": {"years": [2024, 2025]},
        }
    )

    assert [call["year"] for call in captured] == [2024, 2025]
    assert len(captured) == 2
    assert len({call["query"] for call in captured}) == 1
    assert "query_rewrite" in result
    assert result["query_rewrite"]["sub_queries"]
    assert [doc["report_year"] for doc in result["docs"]] == [2024, 2025]
