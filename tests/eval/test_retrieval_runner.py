"""检索评测 runner 的离线单元测试。

不访问网络、不调用真实检索接口：
    - find_first_hit_rank 与 compute_metrics 的指标口径；
    - find_parent_coverage_rank 的父块覆盖口径；
    - 版本化报告路径与不覆盖写入；
    - retrieve_with_method 的方法分发；
    - evaluate_all 的汇总结构（mock retrieve_with_method）。
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

import app.eval.retrieval.runner as runner_module
from app.eval.retrieval.runner import (
    GOLD_SET_PATH,
    METHODS,
    REPORTS_DIR,
    collect_corpus_stats,
    compute_metrics,
    evaluate_all,
    find_first_hit_rank,
    find_parent_coverage_rank,
    format_corpus_scope,
    get_next_report_path,
    retrieve_with_method,
    write_report,
)


def make_result(doc_id: str, page: int, chunk_index: int = 0) -> dict:
    """构造一条最小检索结果。"""
    return {
        "doc_id": doc_id,
        "page": page,
        "chunk_index": chunk_index,
        "section": "第四节 管理层讨论与分析",
        "score": 0.5,
        "text": f"正文-{page}",
    }


def test_find_first_hit_rank_finds_first_matching_rank() -> None:
    """多期望页面时返回第一个命中的 1-based 排名。"""
    expected = [
        {"doc_id": "doc1", "page": 8},
        {"doc_id": "doc1", "page": 18},
    ]
    results = [
        make_result("doc1", 1),
        make_result("doc1", 18),
        make_result("doc1", 8),
    ]

    assert find_first_hit_rank(results, expected, top_k=5) == 2
    assert find_first_hit_rank(results, expected, top_k=1) is None
    assert find_first_hit_rank([], expected) is None
    assert find_first_hit_rank(results, []) is None
    assert find_first_hit_rank(
        results,
        [{"doc_id": "doc2", "page": 18}],
    ) is None


def test_find_first_hit_rank_rejects_invalid_top_k() -> None:
    """top_k 不是正整数时抛 ValueError。"""
    with pytest.raises(ValueError):
        find_first_hit_rank([], [], top_k=0)


def test_compute_metrics_calculates_top1_top3_mrr() -> None:
    """按首次命中排名计算 Top1、Top3、MRR。"""
    records = [
        {"first_hit_rank": 1},
        {"first_hit_rank": 2},
        {"first_hit_rank": None},
        {"first_hit_rank": 4},
    ]

    metrics = compute_metrics(records, top_k=5)

    assert metrics["top1"] == pytest.approx(0.25)
    assert metrics["top3"] == pytest.approx(0.5)
    assert metrics["mrr"] == pytest.approx((1 + 0.5 + 0 + 0.25) / 4)


def test_compute_metrics_handles_empty_and_invalid_records() -> None:
    """空记录返回零指标，非法/越界排名不贡献分数。"""
    assert compute_metrics([]) == {"top1": 0.0, "top3": 0.0, "mrr": 0.0}

    metrics = compute_metrics(
        [
            "not-a-dict",
            {"first_hit_rank": True},
            {"first_hit_rank": 6},
        ],
        top_k=5,
    )
    assert metrics == {"top1": 0.0, "top3": 0.0, "mrr": 0.0}


def test_compute_metrics_rejects_invalid_top_k() -> None:
    """top_k 非法时抛 ValueError。"""
    with pytest.raises(ValueError):
        compute_metrics([], top_k=True)


def test_find_parent_coverage_rank_uses_parent_pages() -> None:
    """父块 pages 覆盖期望页时命中，否则返回 None。"""
    expected = [{"doc_id": "doc1", "page": 8}]
    backfilled = [
        {"doc_id": "doc1", "parent_pages": [1, 2]},
        {"doc_id": "doc1", "parent_pages": [7, 8, 9]},
        {"doc_id": "doc1", "parent_pages": [8]},
    ]

    assert find_parent_coverage_rank(backfilled, expected, top_k=5) == 2
    assert find_parent_coverage_rank(backfilled, expected, top_k=1) is None
    assert find_parent_coverage_rank(
        backfilled,
        [{"doc_id": "doc2", "page": 8}],
        top_k=5,
    ) is None
    assert find_parent_coverage_rank(backfilled, [], top_k=5) is None


def test_default_paths_point_to_retrieval_subpackage():
    """评测集与默认报告目录位于 app/eval/retrieval 子包下。"""
    assert Path(runner_module.__file__).resolve().parent == runner_module.EVAL_DIR
    assert GOLD_SET_PATH == runner_module.EVAL_DIR / "retrieval_set.json"
    assert REPORTS_DIR == runner_module.EVAL_DIR / "reports"
    assert GOLD_SET_PATH.exists()
    assert REPORTS_DIR.is_dir()


def test_get_next_report_path_increments_version(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """扫描 reports 目录下已有版本报告并返回最大版本号 + 1。"""
    reports_dir = tmp_path / "reports"
    reports_dir.mkdir()
    monkeypatch.setattr(runner_module, "REPORTS_DIR", reports_dir)
    (reports_dir / "retrieval_report_firsteval.md").write_text(
        "old",
        encoding="utf-8",
    )
    (reports_dir / "retrieval_report_v1.md").write_text("old", encoding="utf-8")
    (reports_dir / "retrieval_report_v3.md").write_text("old", encoding="utf-8")

    next_path = get_next_report_path()
    assert next_path.name == "retrieval_report_v4.md"
    assert next_path.parent == reports_dir


def make_fake_eval_result() -> dict:
    """构造 write_report 所需的最小评测结果。"""
    return {
        "query_count": 1,
        "methods": list(METHODS),
        "top_k": 5,
        "candidate_k": 20,
        "code_filter": None,
        "queries": [
            {
                "id": "q01",
                "query": "测试查询",
                "code": "601088",
                "category": "经营数据",
                "expected": [{"doc_id": "doc1", "page": 1}],
            }
        ],
        "metrics": {
            method: {"top1": 1.0, "top3": 1.0, "mrr": 1.0}
            for method in METHODS
        },
        "details": [
            {
                "method": method,
                "query_id": "q01",
                "query": "测试查询",
                "first_hit_rank": 1,
                "top_results": [{"doc_id": "doc1", "page": 1}],
            }
            for method in METHODS
        ],
        "parent_metrics": {
            method: {"top1": 1.0, "top3": 1.0, "mrr": 1.0}
            for method in METHODS
        },
        "parent_details": [
            {
                "method": method,
                "query_id": "q01",
                "query": "测试查询",
                "first_hit_rank": 1,
                "child_first_hit_rank": 1,
                "avg_parent_pages": 1.0,
                "avg_parent_chars": 100.0,
                "top_parent_pages": [[1]],
            }
            for method in METHODS
        ],
        "parent_stats": {
            method: {"avg_parent_pages": 1.0, "avg_parent_chars": 100.0}
            for method in METHODS
        },
        "corpus": {
            "company_count": 20,
            "report_count": 120,
            "year_min": 2020,
            "year_max": 2025,
            "chunk_count": 41546,
        },
    }


def test_write_report_creates_versioned_file_and_refuses_overwrite(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """write_report 在 reports 目录生成新版本文件，且不会覆盖已存在路径。"""
    reports_dir = tmp_path / "reports"
    monkeypatch.setattr(runner_module, "REPORTS_DIR", reports_dir)
    result = make_fake_eval_result()

    first_path = write_report(result)
    assert first_path == reports_dir / "retrieval_report_v1.md"
    assert first_path.exists()
    content = first_path.read_text(encoding="utf-8")
    assert "检索评测报告" in content
    assert "app/eval/retrieval/retrieval_set.json" in content
    assert "| rerank |" in content
    assert "5 家公司" not in content
    assert "20 家公司" in content
    assert "120 份年报" in content
    assert "41546 个 chunk" in content
    assert "压力测试" in content

    with pytest.raises(FileExistsError):
        write_report(result, first_path)

    second_path = write_report(result)
    assert second_path == reports_dir / "retrieval_report_v2.md"
    assert second_path.exists()


def test_collect_corpus_stats_and_format_scope(tmp_path: Path) -> None:
    """语料统计按 chunk 元数据统计公司数、年报数、年份范围和 chunk 数。"""
    chunks_dir = tmp_path / "chunks"
    chunks_dir.mkdir()
    rows = [
        {"code": "601088", "doc_id": "doc-a", "report_year": 2025},
        {"code": "601088", "doc_id": "doc-a", "report_year": 2025},
        {"code": "600519", "doc_id": "doc-b", "report_year": 2023},
        {"code": "600519", "doc_id": "doc-c", "report_year": 2024},
    ]
    (chunks_dir / "a.jsonl").write_text(
        "\n".join(json.dumps(row, ensure_ascii=False) for row in rows) + "\n",
        encoding="utf-8",
    )
    # 空行和坏行应被忽略，不影响统计结果。
    (chunks_dir / "bad.jsonl").write_text("\nnot-json\n", encoding="utf-8")

    stats = collect_corpus_stats(chunks_dir)
    assert stats == {
        "company_count": 2,
        "report_count": 3,
        "year_min": 2023,
        "year_max": 2025,
        "chunk_count": 4,
    }
    scope = format_corpus_scope(stats)
    assert "2 家公司" in scope
    assert "2023~2025 年" in scope
    assert "3 份年报" in scope
    assert "4 个 chunk" in scope
    assert "code=None" in scope
    assert "year=None" in scope


def test_collect_corpus_stats_handles_missing_directory(tmp_path: Path) -> None:
    """语料目录不存在时返回全零统计，供报告兜底展示。"""
    stats = collect_corpus_stats(tmp_path / "not-exists")
    assert stats == {
        "company_count": 0,
        "report_count": 0,
        "year_min": None,
        "year_max": None,
        "chunk_count": 0,
    }
    assert "年份未知" in format_corpus_scope(stats)


def test_retrieve_with_method_rejects_unknown_method() -> None:
    """未知检索方法抛 ValueError。"""
    with pytest.raises(ValueError):
        retrieve_with_method("unknown", "测试查询")


def test_retrieve_with_method_dispatches_arguments(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """四种方法分别调用对应入口，并传入 code / candidate_k 参数。"""
    calls: list[tuple[str, dict]] = []

    def make_fake(method: str):
        def fake(**kwargs: object) -> list[dict]:
            calls.append((method, kwargs))
            return [make_result("doc1", 1)]

        return fake

    import app.rag.bm25 as bm25_module
    import app.rag.hybrid as hybrid_module
    import app.rag.reranker as reranker_module
    import app.rag.retriever as retriever_module

    monkeypatch.setattr(retriever_module, "dense_retrieve", make_fake("dense"))
    monkeypatch.setattr(bm25_module, "bm25_retrieve", make_fake("bm25"))
    monkeypatch.setattr(hybrid_module, "hybrid_retrieve", make_fake("hybrid"))
    monkeypatch.setattr(reranker_module, "rerank_retrieve", make_fake("rerank"))

    for method in METHODS:
        assert len(retrieve_with_method(method, "测试查询", top_k=3, code="601088")) == 1

    assert calls[0] == ("dense", {"query": "测试查询", "top_k": 3, "code": "601088"})
    assert calls[1] == ("bm25", {"query": "测试查询", "top_k": 3, "code": "601088"})
    assert calls[2] == (
        "hybrid",
        {"query": "测试查询", "top_k": 3, "candidate_k": 20, "code": "601088"},
    )
    assert calls[3] == (
        "rerank",
        {"query": "测试查询", "top_k": 3, "candidate_k": 20, "code": "601088"},
    )


def test_evaluate_all_aggregates_metrics_with_mock_retrieve(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """evaluate_all 汇总每条查询、每个方法的 child 与 parent 覆盖指标。"""
    gold_set = [
        {
            "id": "q01",
            "query": "查询一",
            "code": "601088",
            "expected": [{"doc_id": "doc1", "page": 1}],
        },
        {
            "id": "q02",
            "query": "查询二",
            "code": "601088",
            "expected": [{"doc_id": "doc1", "page": 3}],
        },
    ]
    parent_map = {
        "doc1:sec:0": {
            "parent_id": "doc1:sec:0",
            "children": [
                {"chunk_index": 0, "page": 1, "text": "第一页"},
                {"chunk_index": 1, "page": 2, "text": "第二页"},
                {"chunk_index": 2, "page": 3, "text": "第三页"},
            ],
        }
    }

    def fake_retrieve(
        method_name: str,
        query: str,
        top_k: int = 5,
        *,
        code: str | None = None,
        candidate_k: int = 20,
    ) -> list[dict]:
        if method_name == "dense":
            if query == "查询一":
                return [{"doc_id": "doc1", "page": 1, "chunk_index": 0, "parent_id": "doc1:sec:0", "text": "第一页"}]
            return [{"doc_id": "doc1", "page": 2, "chunk_index": 1, "parent_id": "doc1:sec:0", "text": "第二页"}]
        # 其他方法两条都命中第 1 条或第 2 条
        return [
            {"doc_id": "doc1", "page": 1, "chunk_index": 0, "parent_id": "doc1:sec:0", "text": "第一页"},
            {"doc_id": "doc1", "page": 3, "chunk_index": 2, "parent_id": "doc1:sec:0", "text": "第三页"},
        ]

    monkeypatch.setattr(runner_module, "retrieve_with_method", fake_retrieve)

    result = evaluate_all(
        gold_set,
        top_k=5,
        candidate_k=20,
        parent_map=parent_map,
    )

    assert result["query_count"] == 2
    assert result["methods"] == list(METHODS)
    assert len(result["details"]) == 2 * len(METHODS)
    assert len(result["parent_details"]) == 2 * len(METHODS)
    assert result["metrics"]["dense"]["top1"] == pytest.approx(0.5)
    assert result["metrics"]["dense"]["mrr"] == pytest.approx(0.5)
    assert result["parent_metrics"]["dense"]["mrr"] == pytest.approx(1.0)
    assert result["parent_stats"]["dense"]["avg_parent_pages"] > 0
