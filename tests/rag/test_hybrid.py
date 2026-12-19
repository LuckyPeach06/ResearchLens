"""hybrid 混合检索（RRF 融合）的离线单元测试。

测试不访问网络，也不加载真实索引：
    - 验证 RRF 公式、排序、权重和 k；
    - 验证同一路重复 chunk 只取第一次排名；
    - 验证空列表、单路结果和参数校验；
    - mock dense / BM25 检索，验证 hybrid_retrieve 参数透传与 index_text 保留。
"""

from __future__ import annotations

import pytest

import app.rag.hybrid as hybrid_module
from app.rag.hybrid import DEFAULT_RRF_K, hybrid_retrieve, rrf_fuse


def make_result(
    doc_id: str,
    chunk_index: int,
    *,
    score: float = 0.5,
    text: str | None = None,
    index_text: str | None = None,
) -> dict:
    """构造一条 dense 或 BM25 检索结果。"""
    return {
        "doc_id": doc_id,
        "code": "601088",
        "company_name": "中国神华",
        "report_year": 2025,
        "page": 10 + chunk_index,
        "section": "第三节 管理层讨论与分析",
        "section_index": 3,
        "parent_id": f"{doc_id}:sec:3",
        "chunk_index": chunk_index,
        "text": text if text is not None else f"正文-{doc_id}-{chunk_index}",
        "index_text": (
            index_text
            if index_text is not None
            else f"【中国神华 601088 2025年 第三节 管理层讨论与分析】\n正文-{doc_id}-{chunk_index}"
        ),
        "score": score,
    }


def test_rrf_fuse_formula_and_order() -> None:
    """融合分数按公式累加，并按分数降序排列。"""
    dense_results = [
        make_result("d1", 0, score=0.9),
        make_result("d1", 1, score=0.8),
        make_result("d1", 2, score=0.7),
    ]
    bm25_results = [
        make_result("d1", 1, score=10.0),
        make_result("d1", 3, score=8.0),
        make_result("d1", 0, score=6.0),
    ]

    results = rrf_fuse(dense_results, bm25_results)

    assert [item["chunk_index"] for item in results] == [1, 0, 3, 2]
    by_chunk = {item["chunk_index"]: item for item in results}
    assert by_chunk[1]["score"] == pytest.approx(1 / (60 + 2) + 1 / (60 + 1))
    assert by_chunk[0]["score"] == pytest.approx(1 / (60 + 1) + 1 / (60 + 3))
    assert by_chunk[3]["score"] == pytest.approx(1 / (60 + 2))
    assert by_chunk[2]["score"] == pytest.approx(1 / (60 + 3))
    assert by_chunk[1]["dense_rank"] == 2
    assert by_chunk[1]["bm25_rank"] == 1
    assert by_chunk[3]["dense_rank"] is None
    assert by_chunk[3]["bm25_rank"] == 2
    assert by_chunk[1]["dense_score"] == 0.8
    assert by_chunk[1]["bm25_score"] == 10.0
    assert by_chunk[1]["index_text"].startswith("【中国神华 601088 2025年")
    assert by_chunk[1]["company_name"] == "中国神华"
    assert by_chunk[1]["report_year"] == 2025


def test_rrf_fuse_supports_weights_k_and_top_k() -> None:
    """权重、k 和 top_k 参数会生效。"""
    dense_results = [make_result("d1", 0), make_result("d1", 1)]
    bm25_results = [make_result("d1", 1), make_result("d1", 0)]

    # 提高 dense 权重后，dense 第 1 名排到最前。
    weighted = rrf_fuse(
        dense_results,
        bm25_results,
        k=10,
        dense_weight=2.0,
        bm25_weight=1.0,
    )
    assert [item["chunk_index"] for item in weighted] == [0, 1]
    assert weighted[0]["score"] == pytest.approx(2 / (10 + 1) + 1 / (10 + 2))

    # top_k 只保留前 N 条。
    truncated = rrf_fuse(dense_results, bm25_results, top_k=1)
    assert len(truncated) == 1


def test_rrf_fuse_keeps_first_rank_for_duplicate_chunk() -> None:
    """同一路重复出现同一 chunk 时只取第一次排名和第一次分数。"""
    dense_results = [
        make_result("d1", 0, score=0.9),
        make_result("d1", 0, score=0.1),
        make_result("d1", 1, score=0.8),
    ]

    results = rrf_fuse(dense_results, [])

    assert len(results) == 2
    by_chunk = {item["chunk_index"]: item for item in results}
    assert by_chunk[0]["dense_rank"] == 1
    assert by_chunk[0]["dense_score"] == 0.9
    assert by_chunk[1]["dense_rank"] == 3


def test_rrf_fuse_handles_empty_and_single_route() -> None:
    """空输入、只有一路结果时正常返回。"""
    assert rrf_fuse([], []) == []

    only_dense = rrf_fuse([make_result("d1", 0)], [])
    assert len(only_dense) == 1
    assert only_dense[0]["bm25_rank"] is None

    only_bm25 = rrf_fuse([], [make_result("d1", 1)])
    assert len(only_bm25) == 1
    assert only_bm25[0]["dense_rank"] is None


@pytest.mark.parametrize(
    ("k", "dense_weight", "bm25_weight", "top_k"),
    [
        (0, 1.0, 1.0, None),
        (-1, 1.0, 1.0, None),
        (True, 1.0, 1.0, None),
        ("60", 1.0, 1.0, None),
        (60, -1.0, 1.0, None),
        (60, 1.0, True, None),
        (60, 0, 0, None),
        (60, 1.0, 1.0, 0),
        (60, 1.0, 1.0, True),
        (60, 1.0, 1.0, "5"),
    ],
)
def test_rrf_fuse_validates_options(
    k: object,
    dense_weight: object,
    bm25_weight: object,
    top_k: object,
) -> None:
    """非法 k / 权重 / top_k 抛 ValueError。"""
    with pytest.raises(ValueError):
        rrf_fuse(
            [],
            [],
            k=k,  # type: ignore[arg-type]
            dense_weight=dense_weight,  # type: ignore[arg-type]
            bm25_weight=bm25_weight,  # type: ignore[arg-type]
            top_k=top_k,  # type: ignore[arg-type]
        )


@pytest.mark.parametrize(
    ("dense_results", "bm25_results"),
    [
        ("not-list", []),
        ([], "not-list"),
        ([make_result("d1", 0)], ["not-dict"]),
        ([{"chunk_index": 0}], []),
        ([{"doc_id": "d1"}], []),
    ],
)
def test_rrf_fuse_rejects_invalid_results(
    dense_results: object,
    bm25_results: object,
) -> None:
    """输入不是列表或结果项缺少关键字段时抛 ValueError。"""
    with pytest.raises(ValueError):
        rrf_fuse(dense_results, bm25_results)  # type: ignore[arg-type]


def test_rrf_fuse_rejects_non_int_chunk_index() -> None:
    """chunk_index 不能转成整数时抛 ValueError。"""
    with pytest.raises(ValueError):
        rrf_fuse([{"doc_id": "d1", "chunk_index": "bad"}], [])


def test_hybrid_retrieve_passes_candidate_k_and_code(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """hybrid_retrieve 用 candidate_k 调两路检索，并透传 code / bm25_index。"""
    calls: dict[str, dict] = {}
    fake_bm25_index = object()

    def fake_dense(**kwargs: object) -> list[dict]:
        calls["dense"] = kwargs
        return [make_result("d1", 0, score=0.9)]

    def fake_bm25(**kwargs: object) -> list[dict]:
        calls["bm25"] = kwargs
        return [make_result("d1", 0, score=9.0)]

    monkeypatch.setattr(hybrid_module, "dense_retrieve", fake_dense)
    monkeypatch.setattr(hybrid_module, "bm25_retrieve", fake_bm25)

    results = hybrid_retrieve(
        "商品煤产量",
        top_k=1,
        candidate_k=20,
        code="601088",
        bm25_index=fake_bm25_index,  # type: ignore[arg-type]
    )

    assert calls["dense"] == {
        "query": "商品煤产量",
        "top_k": 20,
        "code": "601088",
        "year": None,
    }
    assert calls["bm25"] == {
        "query": "商品煤产量",
        "top_k": 20,
        "code": "601088",
        "year": None,
        "index": fake_bm25_index,
    }
    assert len(results) == 1
    assert results[0]["score"] == pytest.approx(2 / (DEFAULT_RRF_K + 1))
    assert results[0]["index_text"].startswith("【中国神华 601088 2025年")


def test_hybrid_retrieve_passes_year_to_both_routes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """显式传入 year 时同时透传给 dense 和 BM25 两路。"""
    calls: dict[str, dict] = {}

    def fake_dense(**kwargs: object) -> list[dict]:
        calls["dense"] = kwargs
        return [make_result("d1", 0, score=0.9)]

    def fake_bm25(**kwargs: object) -> list[dict]:
        calls["bm25"] = kwargs
        return [make_result("d1", 0, score=9.0)]

    monkeypatch.setattr(hybrid_module, "dense_retrieve", fake_dense)
    monkeypatch.setattr(hybrid_module, "bm25_retrieve", fake_bm25)

    results = hybrid_retrieve(
        "商品煤产量",
        top_k=1,
        candidate_k=20,
        code="601088",
        year=2025,
    )

    assert calls["dense"]["year"] == 2025
    assert calls["bm25"]["year"] == 2025
    assert calls["dense"]["code"] == "601088"
    assert calls["bm25"]["code"] == "601088"
    assert len(results) == 1


@pytest.mark.parametrize("year", [0, -1, True, False, 1.5, "2025"])
def test_hybrid_retrieve_rejects_invalid_year(year: object) -> None:
    """year 传入时必须是正整数。"""
    with pytest.raises(ValueError, match="year"):
        hybrid_retrieve("商品煤产量", year=year)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("query", "top_k", "candidate_k"),
    [
        ("", 5, 20),
        ("   ", 5, 20),
        ("测试", 0, 20),
        ("测试", True, 20),
        ("测试", 5, 0),
        ("测试", 5, True),
        ("测试", "5", 20),
        ("测试", 5, "20"),
    ],
)
def test_hybrid_retrieve_validates_args(
    query: object,
    top_k: object,
    candidate_k: object,
) -> None:
    """query / top_k / candidate_k 非法时抛 ValueError。"""
    with pytest.raises(ValueError):
        hybrid_retrieve(
            query,  # type: ignore[arg-type]
            top_k=top_k,  # type: ignore[arg-type]
            candidate_k=candidate_k,  # type: ignore[arg-type]
        )
