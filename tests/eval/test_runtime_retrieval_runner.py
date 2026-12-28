"""运行口径检索评测 runner 的离线单元测试。

不访问网络、不调用真实检索接口：
    - 评测集结构与金标页校验；
    - parse_fn / retrieve_fn 注入下单年、多年度、多公司命中口径；
    - 解析失败与检索失败分离统计；
    - 运行口径报告版本化写入与不覆盖；
    - 旧 retrieval_set.json 兼容读取。
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

import app.eval.retrieval.runtime_runner as runtime_module
from app.agent.nodes.params import parse_params
from app.data.pool import STOCK_POOL
from app.eval.retrieval.runner import GOLD_SET_PATH
from app.eval.retrieval.runtime_runner import (
    RUNTIME_SET_PATH,
    compute_runtime_metrics,
    evaluate_runtime,
    get_next_report_path,
    load_doc_meta,
    load_runtime_set,
    run_runtime_case,
    write_report,
)


DOC_META = {
    "d1": {"code": "600519", "report_year": 2022},
    "d2": {"code": "600519", "report_year": 2023},
    "d3": {"code": "601088", "report_year": 2025},
    "d4": {"code": "600900", "report_year": 2025},
    "d5": {"code": "600519", "report_year": 2024},
    "d6": {"code": "000858", "report_year": 2024},
}


def _item(**overrides: object) -> dict:
    """构造一条最小运行口径评测项。"""
    item = {
        "id": "t01",
        "query": "贵州茅台2022年营业收入是多少？",
        "category": "单公司-显式年份",
        "expected_codes": ["600519"],
        "expected_years": [2022],
        "expected": [{"doc_id": "d1", "page": 5}],
    }
    item.update(overrides)
    return item


def _doc(
    doc_id: str,
    page: int,
    code: str,
    year: int,
) -> dict:
    """构造一条最小 retrieve 返回文档。"""
    return {
        "doc_id": doc_id,
        "page": page,
        "code": code,
        "report_year": year,
        "score": 0.9,
    }


def test_run_runtime_case_uses_parsed_result_and_computes_rank() -> None:
    """单公司单年题：按实际解析结果检索，并计算首次命中排名。"""
    captured_states: list[dict] = []

    def fake_parse(state: dict) -> dict:
        return {
            "codes": ["600519"],
            "code": "600519",
            "time_scope": {"years": [2022]},
        }

    def fake_retrieve(state: dict) -> dict:
        captured_states.append(dict(state))
        return {
            "docs": [
                _doc("d1", 99, "600519", 2022),
                _doc("d1", 5, "600519", 2022),
            ],
            "citations": [],
            "notices": [],
        }

    record = run_runtime_case(
        _item(),
        parse_fn=fake_parse,
        retrieve_fn=fake_retrieve,
        doc_meta=DOC_META,
    )

    assert record["parse_ok"] is True
    assert record["parsed_codes"] == ["600519"]
    assert record["parsed_years"] == [2022]
    assert record["mode"] == "single"
    assert record["first_hit_rank"] == 2
    assert record["retrieval_pass"] is True
    assert record["case_pass"] is True
    assert captured_states[0]["question"] == "贵州茅台2022年营业收入是多少？"
    assert captured_states[0]["codes"] == ["600519"]
    assert captured_states[0]["time_scope"] == {"years": [2022]}


def test_run_runtime_case_separates_parse_failure_from_retrieval() -> None:
    """解析错误仍按实际解析结果检索；检索命中但完整通过率为失败。"""
    captured_states: list[dict] = []

    def fake_parse(state: dict) -> dict:
        # 模拟解析缺口：未识别公司、年份解析成 2023。
        return {"time_scope": {"years": [2023]}}

    def fake_retrieve(state: dict) -> dict:
        captured_states.append(dict(state))
        return {
            "docs": [_doc("d1", 5, "600519", 2022)],
            "citations": [],
            "notices": [],
        }

    record = run_runtime_case(
        _item(),
        parse_fn=fake_parse,
        retrieve_fn=fake_retrieve,
        doc_meta=DOC_META,
    )

    assert record["parsed_codes"] == []
    assert record["parsed_years"] == [2023]
    assert record["company_parse_ok"] is False
    assert record["year_parse_ok"] is False
    assert record["parse_ok"] is False
    assert len(record["parse_errors"]) == 2
    # 不能强行注入金标 code/year，retrieve 收到的就是实际解析结果。
    assert "codes" not in captured_states[0]
    assert captured_states[0]["time_scope"] == {"years": [2023]}
    assert record["retrieval_pass"] is True
    assert record["case_pass"] is False


def test_run_runtime_case_multi_year_coverage() -> None:
    """多年度题按年份分别判断覆盖，部分年份缺失时检索不通过。"""
    item = _item(
        id="t02",
        query="贵州茅台2022—2023年营业收入是多少？",
        category="多年度趋势",
        expected_years=[2022, 2023],
        expected=[
            {"doc_id": "d1", "page": 5},
            {"doc_id": "d2", "page": 8},
        ],
    )

    def fake_parse(state: dict) -> dict:
        return {
            "codes": ["600519"],
            "code": "600519",
            "time_scope": {"years": [2022, 2023]},
        }

    def fake_retrieve(state: dict) -> dict:
        # 2022 命中，2023 只返回了错误页。
        return {
            "docs": [
                _doc("d1", 5, "600519", 2022),
                _doc("d2", 99, "600519", 2023),
            ],
            "citations": [],
            "notices": [],
        }

    record = run_runtime_case(
        item,
        parse_fn=fake_parse,
        retrieve_fn=fake_retrieve,
        doc_meta=DOC_META,
    )

    assert record["mode"] == "multi_year"
    assert record["retrieval_pass"] is False
    assert [entry["year"] for entry in record["year_hits"]] == [2022, 2023]
    assert [entry["hit"] for entry in record["year_hits"]] == [True, False]

    metrics = compute_runtime_metrics([record])
    assert metrics["multi_year"]["count"] == 1
    assert metrics["multi_year"]["year_hit_rate"] == pytest.approx(0.5)
    assert metrics["multi_year"]["all_years_pass_rate"] == 0.0

    # 两年都命中时期望通过。
    def fake_retrieve_all(state: dict) -> dict:
        return {
            "docs": [
                _doc("d1", 5, "600519", 2022),
                _doc("d2", 8, "600519", 2023),
            ],
            "citations": [],
            "notices": [],
        }

    all_record = run_runtime_case(
        item,
        parse_fn=fake_parse,
        retrieve_fn=fake_retrieve_all,
        doc_meta=DOC_META,
    )
    assert all_record["retrieval_pass"] is True
    assert all_record["case_pass"] is True


def test_run_runtime_case_multi_company_coverage() -> None:
    """多公司题逐家公司判断覆盖，全部公司命中才算检索通过。"""
    item = _item(
        id="t03",
        query="中国神华和长江电力2025年营业收入对比",
        category="多公司对比",
        expected_codes=["601088", "600900"],
        expected_years=[2025],
        expected=[
            {"doc_id": "d3", "page": 8},
            {"doc_id": "d4", "page": 6},
        ],
    )

    def fake_parse(state: dict) -> dict:
        return {
            "codes": ["601088", "600900"],
            "time_scope": {"years": [2025]},
        }

    def fake_retrieve(state: dict) -> dict:
        return {
            "docs": [
                _doc("d3", 8, "601088", 2025),
                _doc("d4", 99, "600900", 2025),
            ],
            "citations": [],
            "notices": [],
        }

    record = run_runtime_case(
        item,
        parse_fn=fake_parse,
        retrieve_fn=fake_retrieve,
        doc_meta=DOC_META,
    )

    assert record["mode"] == "multi_company"
    assert record["parse_ok"] is True
    assert record["retrieval_pass"] is False
    by_code = {entry["code"]: entry for entry in record["company_hits"]}
    assert by_code["601088"]["hit"] is True
    assert by_code["600900"]["hit"] is False

    metrics = compute_runtime_metrics([record])
    assert metrics["multi_company"]["count"] == 1
    assert metrics["multi_company"]["company_hit_rate"] == pytest.approx(0.5)
    assert metrics["multi_company"]["all_companies_pass_rate"] == 0.0

    def fake_retrieve_all(state: dict) -> dict:
        return {
            "docs": [
                _doc("d3", 8, "601088", 2025),
                _doc("d4", 6, "600900", 2025),
            ],
            "citations": [],
            "notices": [],
        }

    all_record = run_runtime_case(
        item,
        parse_fn=fake_parse,
        retrieve_fn=fake_retrieve_all,
        doc_meta=DOC_META,
    )
    assert all_record["retrieval_pass"] is True
    assert all_record["case_pass"] is True


def test_compute_runtime_metrics_aggregates_parse_hits_and_categories() -> None:
    """汇总指标同时包含解析正确率、单年排名、分类指标与总体通过率。"""
    records = [
        {
            "category": "单公司",
            "mode": "single",
            "company_parse_ok": True,
            "year_parse_ok": True,
            "parse_ok": True,
            "first_hit_rank": 1,
            "retrieval_pass": True,
            "case_pass": True,
        },
        {
            "category": "单公司",
            "mode": "single",
            "company_parse_ok": False,
            "year_parse_ok": True,
            "parse_ok": False,
            "first_hit_rank": None,
            "retrieval_pass": False,
            "case_pass": False,
        },
        {
            "category": "多年度",
            "mode": "multi_year",
            "company_parse_ok": True,
            "year_parse_ok": True,
            "parse_ok": True,
            "year_hits": [
                {"year": 2022, "hit": True},
                {"year": 2023, "hit": False},
            ],
            "retrieval_pass": False,
            "case_pass": False,
        },
        {
            "category": "多公司",
            "mode": "multi_company",
            "company_parse_ok": True,
            "year_parse_ok": True,
            "parse_ok": True,
            "company_hits": [
                {"code": "601088", "hit": True},
                {"code": "600900", "hit": True},
            ],
            "retrieval_pass": True,
            "case_pass": True,
        },
    ]

    metrics = compute_runtime_metrics(records)

    assert metrics["query_count"] == 4
    assert metrics["parse"]["company_accuracy"] == pytest.approx(0.75)
    assert metrics["parse"]["year_accuracy"] == pytest.approx(1.0)
    assert metrics["parse"]["both_accuracy"] == pytest.approx(0.75)
    assert metrics["single_year"]["count"] == 2
    assert metrics["single_year"]["top1"] == pytest.approx(0.5)
    assert metrics["single_year"]["top3"] == pytest.approx(0.5)
    assert metrics["single_year"]["mrr"] == pytest.approx(0.5)
    assert metrics["multi_year"]["year_hit_rate"] == pytest.approx(0.5)
    assert metrics["multi_company"]["company_hit_rate"] == pytest.approx(1.0)
    assert metrics["overall"]["retrieval_pass_rate"] == pytest.approx(0.5)
    assert metrics["overall"]["full_pass_rate"] == pytest.approx(0.5)
    assert metrics["by_category"]["单公司"]["count"] == 2
    assert metrics["by_category"]["单公司"]["parse_accuracy"] == pytest.approx(0.5)
    assert metrics["by_category"]["多公司"]["full_pass_rate"] == pytest.approx(1.0)


def _make_eval_result() -> dict:
    """用假函数构造 write_report 所需的最小运行口径结果。"""
    passed_item = _item()
    failed_item = _item(
        id="t02",
        query="宁德时代2022年营业收入是多少？",
        expected_codes=["300750"],
        expected_years=[2022],
        expected=[{"doc_id": "dx", "page": 1}],
    )

    def fake_parse(state: dict) -> dict:
        if "宁德时代" in state.get("question", ""):
            return {"codes": ["300750"], "time_scope": {"years": [2022]}}
        return {"codes": ["600519"], "code": "600519", "time_scope": {"years": [2022]}}

    def fake_retrieve(state: dict) -> dict:
        if "宁德时代" in state.get("question", ""):
            return {"docs": [_doc("dy", 2, "300750", 2022)], "citations": [], "notices": []}
        return {"docs": [_doc("d1", 5, "600519", 2022)], "citations": [], "notices": []}

    meta = dict(DOC_META)
    meta["dx"] = {"code": "300750", "report_year": 2022}
    meta["dy"] = {"code": "300750", "report_year": 2022}
    result = evaluate_runtime(
        [passed_item, failed_item],
        parse_fn=fake_parse,
        retrieve_fn=fake_retrieve,
        doc_meta=meta,
        dataset_path="app/eval/retrieval/runtime_set.json",
    )
    result["corpus"] = {
        "company_count": 20,
        "report_count": 120,
        "year_min": 2020,
        "year_max": 2025,
        "chunk_count": 41546,
    }
    return result


def test_write_report_versioning_and_content(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """报告版本递增、不覆盖已有文件，并包含运行口径指标与失败案例。"""
    reports_dir = tmp_path / "reports"
    reports_dir.mkdir()
    monkeypatch.setattr(runtime_module, "REPORTS_DIR", reports_dir)
    result = _make_eval_result()

    first_path = write_report(result)
    assert first_path == reports_dir / "retrieval_report_runtime_v1.md"
    assert first_path.exists()
    content = first_path.read_text(encoding="utf-8")
    assert "# 检索评测报告（运行口径）" in content
    assert "运行口径" in content
    assert "解析正确率" in content
    assert "检索未通过" in content
    assert "20 家公司" in content
    assert "120 份年报" in content
    assert "41546 个 chunk" in content
    assert "t02" in content

    with pytest.raises(FileExistsError):
        write_report(result, first_path)

    second_path = write_report(result)
    assert second_path == reports_dir / "retrieval_report_runtime_v2.md"
    assert get_next_report_path(reports_dir).name == "retrieval_report_runtime_v3.md"


def test_load_runtime_set_rejects_duplicate_ids(tmp_path: Path) -> None:
    """评测集 ID 重复或字段缺失时 load_runtime_set 抛 ValueError。"""
    path = tmp_path / "bad.json"
    path.write_text(
        json.dumps(
            [
                {"id": "r1", "query": "问题一", "expected": [{"doc_id": "d1", "page": 1}]},
                {"id": "r1", "query": "问题二", "expected": [{"doc_id": "d1", "page": 1}]},
            ],
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="重复"):
        load_runtime_set(path)

    path.write_text(
        json.dumps([{"id": "r1", "query": "问题一", "expected": []}], ensure_ascii=False),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="expected"):
        load_runtime_set(path)


def test_load_runtime_set_supports_legacy_code_field() -> None:
    """旧 retrieval_set.json 只有 code 字段时兼容读取为 expected_codes。"""
    items = load_runtime_set(GOLD_SET_PATH)
    assert len(items) == 10
    first = items[0]
    assert first["id"] == "q01"
    assert first["expected_codes"] == ["601088"]
    assert "expected_years" not in first


def test_load_doc_meta_reads_first_valid_line(tmp_path: Path) -> None:
    """load_doc_meta 从每个 JSONL 文件首个合法行读取文档级元数据。"""
    chunks_dir = tmp_path / "chunks"
    chunks_dir.mkdir()
    (chunks_dir / "a.jsonl").write_text(
        "\n".join(
            [
                json.dumps({"doc_id": "d1", "code": "600519", "report_year": 2024}),
                json.dumps({"doc_id": "d1", "code": "600519", "report_year": 2024}),
            ]
        ),
        encoding="utf-8",
    )
    (chunks_dir / "bad.jsonl").write_text("not-json\n", encoding="utf-8")

    meta = load_doc_meta(chunks_dir)
    assert meta == {"d1": {"code": "600519", "report_year": 2024}}


def test_runtime_set_covers_pool_and_years_and_expected_pages_exist() -> None:
    """校验实际运行口径评测集：公司、年份、类别覆盖与金标页都存在。"""
    items = load_runtime_set(RUNTIME_SET_PATH)
    assert len(items) == 28

    expected_categories = {
        "单公司-显式年份",
        "单公司-默认最新年报",
        "多年度趋势",
        "模糊问法",
        "多公司对比",
    }
    assert {item.get("category") for item in items} == expected_categories

    covered_codes: set[str] = set()
    covered_years: set[int] = set()
    for item in items:
        covered_codes.update(item.get("expected_codes") or [])
        covered_years.update(item.get("expected_years") or [])
    assert covered_codes == {item["code"] for item in STOCK_POOL}
    assert covered_years == {2020, 2021, 2022, 2023, 2024, 2025}

    doc_meta = load_doc_meta()
    chunks_dir = runtime_module.DEFAULT_CHUNKS_DIR
    pages_by_doc: dict[str, set[int]] = {}
    for item in items:
        for expected in item["expected"]:
            doc_id = expected["doc_id"]
            meta = doc_meta.get(doc_id)
            assert meta is not None, f"{item['id']} 引用了不存在的文档 {doc_id}"
            assert meta["code"] in item["expected_codes"]
            assert meta["report_year"] in item["expected_years"]
            if doc_id not in pages_by_doc:
                pages: set[int] = set()
                for path in chunks_dir.glob(f"*_{doc_id}.jsonl"):
                    for line in path.read_text(encoding="utf-8").splitlines():
                        if not line.strip():
                            continue
                        chunk = json.loads(line)
                        if str(chunk.get("doc_id")) == doc_id:
                            pages.add(int(chunk.get("page")))
                pages_by_doc[doc_id] = pages
            assert expected["page"] in pages_by_doc[doc_id], (
                f"{item['id']} 期望页 {doc_id}/{expected['page']} 不存在"
            )


def test_runtime_set_parse_expectations() -> None:
    """所有题目经 parse_params 应解析出金标公司与年份（含简称别名）。"""
    items = load_runtime_set(RUNTIME_SET_PATH)
    for item in items:
        parsed = parse_params(
            {"question": item["query"], "intent": "analyze"}
        )
        codes = parsed.get("codes") or (
            [parsed["code"]] if parsed.get("code") else []
        )
        years = (parsed.get("time_scope") or {}).get("years") or []
        assert set(codes) == set(item["expected_codes"]), item["id"]
        assert years == item["expected_years"], item["id"]
