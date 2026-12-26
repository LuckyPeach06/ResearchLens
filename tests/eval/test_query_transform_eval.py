"""查询改写检索对比评测的离线单元测试。

不访问网络或真实检索服务：

1. 模糊问法评测集读取与结构校验；
2. evaluate_query_transform 的基线/改写后/多查询合并指标与调用参数；
3. 版本化报告写入、版本递增与拒绝覆盖；
4. 命令行参数解析与 main 流程（mock 评测与写入）。
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

import app.eval.retrieval.query_transform_eval as qte_module
from app.eval.retrieval.query_transform_eval import (
    FUZZY_SET_PATH,
    REPORT_PREFIX,
    evaluate_query_transform,
    get_next_report_path,
    load_fuzzy_set,
    main,
    parse_args,
    write_report,
)


def _result(
    doc_id: str,
    page: int,
    *,
    chunk_index: int = 0,
    code: str = "601088",
    score: float = 0.9,
) -> dict:
    """构造一条最小 rerank 检索结果。"""
    return {
        "doc_id": doc_id,
        "code": code,
        "company_name": "中国神华",
        "report_year": 2025,
        "page": page,
        "chunk_index": chunk_index,
        "section": "第三节 管理层讨论与分析",
        "text": f"正文-{doc_id}-{page}",
        "score": score,
    }


# ---------------------------------------------------------------------------
# 评测集
# ---------------------------------------------------------------------------

def test_load_fuzzy_set_reads_builtin_dataset():
    """内置模糊评测集包含 10 条、字段完整且期望页非空。"""
    items = load_fuzzy_set()

    assert len(items) >= 10
    ids = [item["id"] for item in items]
    assert len(ids) == len(set(ids))
    for item in items:
        assert item["query"].strip()
        assert isinstance(item["code"], str) and len(item["code"]) == 6
        assert item["expected"]
        for expected in item["expected"]:
            assert "doc_id" in expected and "page" in expected
    assert FUZZY_SET_PATH.name == "fuzzy_set.json"


def test_load_fuzzy_set_rejects_malformed_files(tmp_path: Path):
    """顶层不是列表或缺少关键字段时抛 ValueError。"""
    not_list = tmp_path / "not_list.json"
    not_list.write_text(json.dumps({"id": "f01"}), encoding="utf-8")
    with pytest.raises(ValueError, match="JSON 列表"):
        load_fuzzy_set(not_list)

    missing_field = tmp_path / "missing.json"
    missing_field.write_text(
        json.dumps([{"id": "f01", "query": "问题"}]),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="缺少字段"):
        load_fuzzy_set(missing_field)


# ---------------------------------------------------------------------------
# 评测逻辑
# ---------------------------------------------------------------------------

def test_evaluate_baseline_vs_rewritten_with_fake_retrieval():
    """原问题未命中而改写后命中时，指标与调用参数正确记录。"""
    item = {
        "id": "f01",
        "query": "神华去年卖了多少煤？",
        "code": "601088",
        "year": 2025,
        "expected": [{"doc_id": "1225064293", "page": 16}],
    }
    calls: list[dict] = []

    def fake_retrieve(**kwargs):
        calls.append(kwargs)
        if kwargs["query"] == item["query"]:
            return [_result("wrong-doc", 1)]
        return [_result("1225064293", 16)]

    result = evaluate_query_transform(
        [item],
        top_k=2,
        candidate_k=7,
        retrieve_fn=fake_retrieve,
    )

    assert result["query_count"] == 1
    assert result["metrics"]["baseline"] == {
        "top1": 0.0,
        "top3": 0.0,
        "mrr": 0.0,
    }
    assert result["metrics"]["rewritten"] == {
        "top1": 1.0,
        "top3": 1.0,
        "mrr": 1.0,
    }
    assert result["metrics"]["merged"] == {
        "top1": 1.0,
        "top3": 1.0,
        "mrr": 1.0,
    }
    detail = result["details"][0]
    assert detail["baseline_rank"] is None
    assert detail["rewritten_rank"] == 1
    assert detail["merged_rank"] == 1
    assert detail["rewrite"]["applied_rules"] == [
        "context_company",
        "relative_time",
        "fuzzy_coal",
        "context_year",
    ]
    assert len(calls) == 2
    assert calls[0]["method_name"] == "rerank"
    assert calls[0]["query"] == item["query"]
    assert calls[0]["top_k"] == 2
    assert calls[0]["code"] == "601088"
    assert calls[0]["candidate_k"] == 7
    assert calls[1]["query"].startswith("中国神华 2025年 ")
    assert calls[1]["top_k"] == 2


def test_evaluate_merges_sub_queries_and_limits_sub_top_k():
    """复合问题拆出的子查询以 Top-S 召回，并合并进 merged 口径。"""
    item = {
        "id": "f-merged",
        "query": "中国神华2025年营收和净利润分别是多少？",
        "code": "601088",
        "year": 2025,
        "expected": [{"doc_id": "doc-answer", "page": 30}],
    }
    calls: list[dict] = []
    sub_query = "中国神华 2025年 净利润"

    def fake_retrieve(**kwargs):
        calls.append(kwargs)
        if kwargs["query"] == sub_query:
            return [_result("doc-answer", 30)]
        return [_result("doc-noise", 1)]

    result = evaluate_query_transform([item], retrieve_fn=fake_retrieve)

    # baseline + 主改写 + 2 条子查询 = 4 次检索。
    assert len(calls) == 4
    assert calls[0]["query"] == item["query"]
    assert calls[1]["query"] == item["query"]
    assert calls[2]["query"] == "中国神华 2025年 营业收入"
    assert calls[2]["top_k"] == 3
    assert calls[3]["query"] == sub_query
    assert calls[3]["top_k"] == 3

    detail = result["details"][0]
    assert detail["rewrite"]["sub_queries"] == [
        "中国神华 2025年 营业收入",
        sub_query,
    ]
    assert detail["baseline_rank"] is None
    assert detail["rewritten_rank"] is None
    # merged：主查询结果第 1 条是噪声，子查询补充结果排在其后。
    assert detail["merged_rank"] == 2
    assert result["metrics"]["baseline"]["top1"] == 0.0
    assert result["metrics"]["rewritten"]["top1"] == 0.0
    assert result["metrics"]["merged"]["mrr"] == pytest.approx(0.5)


def test_evaluate_supports_injected_rewrite_fn_and_llm_flag():
    """可注入假改写函数，并透传 use_llm 标记。"""
    from app.rag.query_transform import QueryRewrite

    captured: dict = {}

    def fake_rewrite(query, *, code=None, year=None, use_llm=False):
        captured.update(
            {"query": query, "code": code, "year": year, "use_llm": use_llm}
        )
        return QueryRewrite(
            original=query,
            rewritten="改写后的查询",
            used_llm=use_llm,
        )

    def fake_retrieve(**kwargs):
        return [_result("doc-a", 1)]

    result = evaluate_query_transform(
        [
            {
                "id": "x",
                "query": "原问题",
                "code": "601088",
                "year": 2025,
                "expected": [{"doc_id": "doc-a", "page": 1}],
            }
        ],
        use_llm=True,
        retrieve_fn=fake_retrieve,
        rewrite_fn=fake_rewrite,
    )

    assert captured == {
        "query": "原问题",
        "code": "601088",
        "year": 2025,
        "use_llm": True,
    }
    assert result["use_llm"] is True
    assert result["details"][0]["rewrite"]["rewritten"] == "改写后的查询"
    assert result["details"][0]["rewrite"]["used_llm"] is True


def test_evaluate_rejects_invalid_items_and_params():
    """items 类型或数量参数不合法时抛 ValueError。"""
    with pytest.raises(ValueError, match="items"):
        evaluate_query_transform("not-a-list")  # type: ignore[arg-type]
    for kwargs in (
        {"top_k": 0},
        {"candidate_k": 0},
        {"sub_query_top_k": 0},
        {"merged_top_k": 0},
    ):
        with pytest.raises(ValueError):
            evaluate_query_transform([], **kwargs)


# ---------------------------------------------------------------------------
# 报告与命令行
# ---------------------------------------------------------------------------

def _sample_result() -> dict:
    """构造一份最小评测结果用于报告测试。"""
    return {
        "query_count": 1,
        "use_llm": False,
        "top_k": 5,
        "candidate_k": 20,
        "sub_query_top_k": 3,
        "merged_top_k": 8,
        "metrics": {
            "baseline": {"top1": 0.0, "top3": 0.5, "mrr": 0.5},
            "rewritten": {"top1": 1.0, "top3": 1.0, "mrr": 1.0},
            "merged": {"top1": 1.0, "top3": 1.0, "mrr": 1.0},
        },
        "details": [
            {
                "id": "f01",
                "query": "神华去年卖了多少煤？",
                "code": "601088",
                "year": 2025,
                "expected": [{"doc_id": "1225064293", "page": 16}],
                "rewrite": {
                    "original": "神华去年卖了多少煤？",
                    "rewritten": "中国神华 2025年 神华去年卖了多少煤？ 商品煤产量 煤炭销售量",
                    "sub_queries": ["中国神华 2025年 商品煤产量"],
                    "applied_rules": ["context_company", "fuzzy_coal"],
                    "used_llm": False,
                    "cache_hit": False,
                },
                "baseline_rank": None,
                "rewritten_rank": 1,
                "merged_rank": 1,
                "baseline_top": [
                    {
                        "doc_id": "wrong",
                        "page": 1,
                        "section": "第一节",
                        "score": 0.4,
                    }
                ],
                "rewritten_top": [
                    {
                        "doc_id": "1225064293",
                        "page": 16,
                        "section": "第三节",
                        "score": 0.9,
                    }
                ],
                "merged_top": [
                    {
                        "doc_id": "1225064293",
                        "page": 16,
                        "section": "第三节",
                        "score": 0.9,
                    }
                ],
            }
        ],
    }


def test_write_report_versions_and_refuses_overwrite(tmp_path: Path):
    """报告自动递增版本号写入新文件；明确路径已存在时拒绝覆盖。"""
    result = _sample_result()

    first = write_report(result, reports_dir=tmp_path)
    assert first.name == f"{REPORT_PREFIX}1.md"
    content = first.read_text(encoding="utf-8")
    assert "# 查询改写检索对比报告" in content
    assert "神华去年卖了多少煤？" in content
    assert "中国神华 2025年 神华去年卖了多少煤？ 商品煤产量 煤炭销售量" in content
    assert "未命中" in content
    assert "第 1 名" in content
    assert "+100.0 个百分点" in content
    assert "baseline" in content and "rewritten" in content and "merged" in content

    assert get_next_report_path(tmp_path).name == f"{REPORT_PREFIX}2.md"
    second = write_report(result, reports_dir=tmp_path)
    assert second.name == f"{REPORT_PREFIX}2.md"
    assert second.exists()

    with pytest.raises(FileExistsError):
        write_report(result, path=first)


def test_parse_args_defaults_and_options():
    """命令行参数默认值与覆盖值解析正确；非法数值退出。"""
    defaults = parse_args([])
    assert defaults.use_llm is False
    assert defaults.top_k == 5
    assert defaults.candidate_k == 20
    assert defaults.sub_query_top_k == 3
    assert defaults.merged_top_k == 8

    custom = parse_args(
        [
            "--use-llm",
            "--top-k",
            "3",
            "--candidate-k",
            "10",
            "--sub-query-top-k",
            "2",
            "--merged-top-k",
            "6",
        ]
    )
    assert custom.use_llm is True
    assert custom.top_k == 3
    assert custom.candidate_k == 10
    assert custom.sub_query_top_k == 2
    assert custom.merged_top_k == 6

    with pytest.raises(SystemExit):
        parse_args(["--top-k", "0"])


def test_main_runs_evaluate_and_writes_report(monkeypatch, capsys, tmp_path: Path):
    """main 串联读取、评测与报告写入，并打印汇总指标。"""
    result = _sample_result()
    captured: dict = {}

    monkeypatch.setattr(qte_module, "load_fuzzy_set", lambda: [{"id": "f01"}])

    def fake_evaluate(items, **kwargs):
        captured["items"] = items
        captured["kwargs"] = kwargs
        return result

    def fake_write(eval_result, path=None, *, reports_dir=None):
        captured["write_result"] = eval_result
        return tmp_path / "report.md"

    monkeypatch.setattr(qte_module, "evaluate_query_transform", fake_evaluate)
    monkeypatch.setattr(qte_module, "write_report", fake_write)

    exit_code = main(["--use-llm", "--top-k", "4", "--merged-top-k", "6"])

    assert exit_code == 0
    assert captured["items"] == [{"id": "f01"}]
    assert captured["kwargs"] == {
        "use_llm": True,
        "top_k": 4,
        "candidate_k": 20,
        "sub_query_top_k": 3,
        "merged_top_k": 6,
    }
    assert captured["write_result"] is result
    output = capsys.readouterr().out
    assert "评测完成：1 条查询" in output
    assert "baseline:" in output
    assert "rewritten:" in output
    assert "merged:" in output
