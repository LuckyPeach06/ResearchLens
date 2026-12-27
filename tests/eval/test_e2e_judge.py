"""端到端评测 LLM Judge 的离线单元测试。

全部使用假 LLM 调用函数，不访问真实模型、数据库或检索服务。覆盖：

1. 端到端结果读取与版本化 Judge 结果文件路径/写入；
2. 确定性引用检查（引用标记、越界、金标引用交集、硬门槛）；
3. 三维加权总分计算；
4. Judge JSON 响应解析与严格校验；
5. 单题 Judge：成功记录、引用硬门槛覆盖、跳过、LLM 异常与解析异常；
6. 批量 Judge：金标顺序、缺失结果跳过、单题失败隔离、进度回调与汇总；
7. 命令行参数与入口：输出文件、进度/汇总输出、返回码、输出冲突前置检查；
8. Judge Prompt 模板变量契约与渲染。
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

import app.eval.e2e.judge as judge_module
from app.eval.e2e.judge import (
    DIMENSIONS,
    JUDGE_V1,
    build_citation_check,
    compute_weighted_total,
    get_latest_results_path,
    get_next_judge_path,
    judge_all,
    judge_case,
    load_e2e_results,
    main,
    parse_args,
    parse_judge_response,
    summarize_judgments,
    write_judge_results,
)
from app.llm import LLMResponse


def make_gold(case_id: str = "e01", **overrides: Any) -> dict[str, Any]:
    """构造一条最小金标题目（包含 Judge 所需字段）。"""
    gold: dict[str, Any] = {
        "id": case_id,
        "category": "公告",
        "subcategory": "经营数据",
        "difficulty": "easy",
        "question": "中国神华 2025 年商品煤产量是多少？",
        "expected_intent": "fact",
        "expected_codes": ["601088"],
        "expected_periods": ["2025-12-31"],
        "reference_answer": "中国神华 2025 年商品煤产量为 3.321 亿吨。",
        "key_points": ["商品煤产量 3.321 亿吨"],
        "expected_numbers": [
            {
                "label": "商品煤产量",
                "value": 3.321,
                "unit": "亿吨",
                "tolerance_relative": 0.01,
            }
        ],
        "reference_citations": [{"doc_id": "doc-1", "page": 9}],
        "citation_required": True,
        "known_gap": False,
        "expected_behavior": "answer",
        "notes": "SECRET_CHAIN_NOTE",
    }
    gold.update(overrides)
    return gold


def make_result(case_id: str = "e01", **overrides: Any) -> dict[str, Any]:
    """构造一条最小端到端结果记录。"""
    result: dict[str, Any] = {
        "id": case_id,
        "category": "公告",
        "question": "中国神华 2025 年商品煤产量是多少？",
        "status": "ok",
        "error": None,
        "intent": "fact",
        "answer": "中国神华 2025 年商品煤产量为 3.321 亿吨 [1]。",
        "citations": [
            {
                "doc_id": "doc-1",
                "page": 9,
                "company_name": "中国神华",
                "report_year": 2025,
            }
        ],
        "verify_passed": True,
        "verify_errors": [],
        "retry_count": 0,
        "notices": [],
        "usage": {
            "prompt_tokens": 100,
            "completion_tokens": 20,
            "total_tokens": 120,
        },
        "elapsed_ms": 1000.0,
    }
    result.update(overrides)
    return result


def make_scores_json(
    correctness: int = 4,
    completeness: int = 5,
    citation: int = 4,
) -> str:
    """构造合法 Judge JSON 响应文本。"""
    payload = {
        "correctness": {"score": correctness, "reason": "核心数字正确"},
        "completeness": {"score": completeness, "reason": "覆盖关键要点"},
        "citation": {"score": citation, "reason": "引用与结论对应"},
    }
    return json.dumps(payload, ensure_ascii=False)


def make_response(
    correctness: int = 4,
    completeness: int = 5,
    citation: int = 4,
    *,
    model: str = "fake-judge",
    usage: dict[str, int] | None = None,
) -> LLMResponse:
    """构造假 LLMResponse。"""
    return LLMResponse(
        content=make_scores_json(correctness, completeness, citation),
        model=model,
        usage=usage
        if usage is not None
        else {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
        latency_ms=1.0,
    )


class FakeCaller:
    """按调用顺序返回预置响应的假 LLM 调用函数。"""

    def __init__(self, responses: list[Any] | None = None) -> None:
        self.responses = list(responses or [])
        self.prompts: list[str] = []

    def __call__(self, prompt: str) -> Any:
        self.prompts.append(prompt)
        index = len(self.prompts) - 1
        if index < len(self.responses):
            response = self.responses[index]
        elif self.responses:
            response = self.responses[-1]
        else:
            raise AssertionError("FakeCaller 没有预置响应")
        if isinstance(response, Exception):
            raise response
        return response


def write_json(path: Path, data: Any) -> Path:
    """把 JSON 对象写入临时文件。"""
    path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    return path


# ---------------------------------------------------------------------------
# 读取与路径
# ---------------------------------------------------------------------------


def test_display_path_uses_project_relative_path() -> None:
    """仓库内路径展示为 app/... 相对路径，避免元数据路径缺少 app 前缀。"""
    assert (
        judge_module._display_path(judge_module.GOLD_SET_PATH)
        == "app/eval/e2e/gold_set.json"
    )
    assert (
        judge_module._display_path(judge_module.RESULTS_DIR / "metrics_v1.json")
        == "app/eval/e2e/results/metrics_v1.json"
    )


def test_load_e2e_results_valid(tmp_path: Path) -> None:
    """合法的端到端结果可以读取。"""
    path = write_json(tmp_path / "results.json", {"results": [make_result()]})

    data = load_e2e_results(path)

    assert data["results"][0]["id"] == "e01"


@pytest.mark.parametrize(
    ("payload", "message"),
    [
        (["not-a-dict"], "顶层必须是对象"),
        ({"results": {}}, "results 必须是列表"),
        ({"results": ["not-a-dict"]}, "第 1 条必须是对象"),
        ({"results": [{"answer": "缺少 id"}]}, "缺少非空字符串 id"),
        (
            {"results": [{"id": "e01"}, {"id": "e01"}]},
            "id 重复",
        ),
    ],
)
def test_load_e2e_results_rejects_invalid_payload(
    tmp_path: Path,
    payload: Any,
    message: str,
) -> None:
    """非法端到端结果结构抛出带原因的 ValueError。"""
    path = write_json(tmp_path / "results.json", payload)

    with pytest.raises(ValueError, match=message):
        load_e2e_results(path)


def test_latest_and_next_judge_paths(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """最新端到端结果按数字版本号选取，Judge 结果路径版本递增。"""
    results_dir = tmp_path / "results"
    monkeypatch.setattr(judge_module, "RESULTS_DIR", results_dir)

    with pytest.raises(FileNotFoundError):
        get_latest_results_path()

    assert get_next_judge_path() == results_dir / "judge_results_v1.json"

    results_dir.mkdir()
    (results_dir / "e2e_results_v1.json").write_text("{}", encoding="utf-8")
    (results_dir / "e2e_results_v2.json").write_text("{}", encoding="utf-8")
    (results_dir / "e2e_results_v10.txt").write_text("ignore", encoding="utf-8")
    (results_dir / "judge_results_v1.json").write_text("{}", encoding="utf-8")
    (results_dir / "judge_results_v3.json").write_text("{}", encoding="utf-8")

    assert get_latest_results_path() == results_dir / "e2e_results_v2.json"
    assert get_next_judge_path() == results_dir / "judge_results_v4.json"

    (results_dir / "e2e_results_v10.json").write_text("{}", encoding="utf-8")
    assert get_latest_results_path() == results_dir / "e2e_results_v10.json"


def test_write_judge_results_versioned_and_refuses_overwrite(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """默认版本化写入保留中文，显式已存在路径拒绝覆盖。"""
    results_dir = tmp_path / "results"
    monkeypatch.setattr(judge_module, "RESULTS_DIR", results_dir)
    payload = {"records": [{"id": "e01", "reason": "中文内容"}]}

    first_path = write_judge_results(payload)

    assert first_path == results_dir / "judge_results_v1.json"
    text = first_path.read_text(encoding="utf-8")
    assert "中文内容" in text
    assert "\\u4e2d" not in text
    assert json.loads(text) == payload

    second_path = write_judge_results(payload)
    assert second_path == results_dir / "judge_results_v2.json"

    existing = tmp_path / "existing.json"
    existing.write_text("keep", encoding="utf-8")
    with pytest.raises(FileExistsError, match="拒绝覆盖"):
        write_judge_results(payload, existing)
    assert existing.read_text(encoding="utf-8") == "keep"

    nested = tmp_path / "nested" / "judge.json"
    assert write_judge_results(payload, nested) == nested
    assert nested.exists()


def test_write_judge_results_rejects_non_dict() -> None:
    """judge_result 不是字典时抛出 ValueError。"""
    with pytest.raises(ValueError, match="judge_result 必须是字典"):
        write_judge_results([], None)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# 加权分与引用检查
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("scores", "expected"),
    [
        ({"correctness": 5, "completeness": 5, "citation": 5}, 100.0),
        ({"correctness": 4, "completeness": 4, "citation": 4}, 80.0),
        ({"correctness": 4, "completeness": 5, "citation": 4}, 86.0),
        ({"correctness": 5, "completeness": 5, "citation": 0}, 80.0),
        ({"correctness": 0, "completeness": 0, "citation": 0}, 0.0),
        ({"correctness": 3, "completeness": 2, "citation": 1}, 46.0),
    ],
)
def test_compute_weighted_total(scores: dict[str, int], expected: float) -> None:
    """三维按 50/30/20 权重换算为 0-100 分。"""
    assert compute_weighted_total(scores) == pytest.approx(expected)


@pytest.mark.parametrize(
    "scores",
    [
        {"correctness": 4, "completeness": 4},
        {"correctness": 6, "completeness": 4, "citation": 4},
        {"correctness": -1, "completeness": 4, "citation": 4},
        {"correctness": True, "completeness": 4, "citation": 4},
        {"correctness": 4.0, "completeness": 4, "citation": 4},
        {"correctness": "4", "completeness": 4, "citation": 4},
    ],
)
def test_compute_weighted_total_rejects_invalid_scores(scores: Any) -> None:
    """缺失维度或非法分数抛 ValueError。"""
    with pytest.raises(ValueError):
        compute_weighted_total(scores)


def test_build_citation_check_passes_with_valid_marker_and_overlap() -> None:
    """强制引用题：有效标记 + 金标参考页交集 → 不触发硬门槛。"""
    gold = make_gold(
        reference_citations=[
            {"doc_id": "doc-2", "page": 20},
            {"doc_id": "doc-1", "page": 9},
        ]
    )
    result = make_result(
        answer="结论 [1]。",
        citations=[
            {"doc_id": "doc-2", "page": 20},
            {"doc_id": "doc-1", "page": 9},
        ],
    )

    check = build_citation_check(gold, result)

    assert check["citation_required"] is True
    assert check["answer_marker_indices"] == [1]
    assert check["out_of_range_indices"] == []
    assert check["valid_marker_present"] is True
    assert check["reference_overlap"] == [
        {"doc_id": "doc-1", "page": 9},
        {"doc_id": "doc-2", "page": 20},
    ]
    assert check["reference_overlap_count"] == 2
    assert check["result_citation_count"] == 2
    assert check["hard_zero"] is False
    assert check["hard_zero_reason"] == ""


def test_build_citation_check_hard_zero_when_no_marker() -> None:
    """强制引用题答案没有 [n] 标记时触发硬门槛。"""
    check = build_citation_check(make_gold(), make_result(answer="没有引用标记"))

    assert check["answer_marker_indices"] == []
    assert check["valid_marker_present"] is False
    assert check["hard_zero"] is True
    assert "引用标记" in check["hard_zero_reason"]


def test_build_citation_check_hard_zero_when_marker_out_of_range() -> None:
    """强制引用题引用标记全部越界时触发硬门槛。"""
    check = build_citation_check(
        make_gold(),
        make_result(answer="结论 [5]", citations=[{"doc_id": "doc-1", "page": 9}]),
    )

    assert check["answer_marker_indices"] == [5]
    assert check["out_of_range_indices"] == [5]
    assert check["valid_marker_present"] is False
    assert check["hard_zero"] is True
    assert "引用标记" in check["hard_zero_reason"]


def test_build_citation_check_hard_zero_when_no_reference_overlap() -> None:
    """强制引用题结果引用与金标参考页无交集时触发硬门槛。"""
    check = build_citation_check(
        make_gold(),
        make_result(
            answer="结论 [1]",
            citations=[{"doc_id": "doc-9", "page": 1}],
        ),
    )

    assert check["valid_marker_present"] is True
    assert check["reference_overlap"] == []
    assert check["reference_overlap_count"] == 0
    assert check["hard_zero"] is True
    assert "无交集" in check["hard_zero_reason"]


def test_build_citation_check_not_required_never_hard_zero() -> None:
    """非强制引用题即使无引用也不触发硬门槛。"""
    gold = make_gold(citation_required=False, reference_citations=[])
    result = make_result(answer="答案没有引用", citations=[])

    check = build_citation_check(gold, result)

    assert check["citation_required"] is False
    assert check["hard_zero"] is False
    assert check["hard_zero_reason"] == ""


def test_build_citation_check_normalizes_string_page() -> None:
    """doc_id/page 字符串页码也能正确归一化并匹配。"""
    gold = make_gold(reference_citations=[{"doc_id": 1225064293, "page": "9"}])
    result = make_result(
        answer="结论 [1]",
        citations=[{"doc_id": "1225064293", "page": 9}],
    )

    check = build_citation_check(gold, result)

    assert check["reference_overlap"] == [
        {"doc_id": "1225064293", "page": 9}
    ]
    assert check["hard_zero"] is False


# ---------------------------------------------------------------------------
# Judge 响应解析
# ---------------------------------------------------------------------------


def test_parse_judge_response_pure_json_and_fenced() -> None:
    """纯 JSON 与 ```json 代码块包裹的合法响应均可解析。"""
    pure = parse_judge_response(make_scores_json(4, 5, 3))
    fenced = parse_judge_response("```json\n" + make_scores_json(2, 3, 4) + "\n```")

    assert pure == {
        "correctness": {"score": 4, "reason": "核心数字正确"},
        "completeness": {"score": 5, "reason": "覆盖关键要点"},
        "citation": {"score": 3, "reason": "引用与结论对应"},
    }
    assert fenced["correctness"]["score"] == 2
    assert fenced["citation"]["score"] == 4


@pytest.mark.parametrize(
    ("payload", "message"),
    [
        (
            {
                "correctness": {"score": 4, "reason": "ok"},
                "completeness": {"score": 4, "reason": "ok"},
            },
            "缺少维度：citation",
        ),
        (
            {
                "correctness": {"score": 6, "reason": "ok"},
                "completeness": {"score": 4, "reason": "ok"},
                "citation": {"score": 4, "reason": "ok"},
            },
            "0-5",
        ),
        (
            {
                "correctness": {"score": True, "reason": "ok"},
                "completeness": {"score": 4, "reason": "ok"},
                "citation": {"score": 4, "reason": "ok"},
            },
            "0-5 的整数",
        ),
        (
            {
                "correctness": {"score": 4.0, "reason": "ok"},
                "completeness": {"score": 4, "reason": "ok"},
                "citation": {"score": 4, "reason": "ok"},
            },
            "0-5 的整数",
        ),
        (
            {
                "correctness": {"score": "4", "reason": "ok"},
                "completeness": {"score": 4, "reason": "ok"},
                "citation": {"score": 4, "reason": "ok"},
            },
            "0-5 的整数",
        ),
        (
            {
                "correctness": {"score": 4, "reason": "  "},
                "completeness": {"score": 4, "reason": "ok"},
                "citation": {"score": 4, "reason": "ok"},
            },
            "非空字符串",
        ),
    ],
)
def test_parse_judge_response_rejects_invalid_payload(
    payload: dict[str, Any],
    message: str,
) -> None:
    """缺少维度、越界/非整数分、空理由均抛 ValueError。"""
    with pytest.raises(ValueError, match=message):
        parse_judge_response(json.dumps(payload, ensure_ascii=False))


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("", "响应为空"),
        ("not json", "不是 JSON 对象"),
        ("[]", "不是 JSON 对象"),
        ("{not-json}", "JSON 解析失败"),
    ],
)
def test_parse_judge_response_rejects_invalid_text(text: str, message: str) -> None:
    """空文本、非 JSON 对象、JSON 语法错误抛 ValueError。"""
    with pytest.raises(ValueError, match=message):
        parse_judge_response(text)


# ---------------------------------------------------------------------------
# 单题 Judge
# ---------------------------------------------------------------------------


def test_judge_case_success_extracts_scores_usage_and_prompt() -> None:
    """成功路径完整记录分数、理由、引用检查、模型、usage 与原始响应。"""
    caller = FakeCaller([make_response(4, 5, 4)])
    gold = make_gold()

    record = judge_case(gold, make_result(), llm_caller=caller)

    assert record["id"] == "e01"
    assert record["judge_status"] == "ok"
    assert record["error"] is None
    assert record["scores"] == {
        "correctness": 4,
        "completeness": 5,
        "citation": 4,
        "weighted_total": 86.0,
    }
    assert record["reasons"] == {
        "correctness": "核心数字正确",
        "completeness": "覆盖关键要点",
        "citation": "引用与结论对应",
    }
    assert record["citation_check"]["hard_zero"] is False
    assert record["citation_check"]["llm_citation_score"] == 4
    assert record["model"] == "fake-judge"
    assert record["usage"]["total_tokens"] == 15
    assert record["elapsed_ms"] >= 0.0
    assert record["raw_response"] == make_scores_json(4, 5, 4)

    prompt = caller.prompts[0]
    assert gold["question"] in prompt
    assert gold["reference_answer"] in prompt
    assert "3.321 亿吨" in prompt
    assert "2025-12-31" in prompt
    assert "单轮问答" in prompt
    assert '"hard_zero": false' in prompt
    assert '"answer_marker_indices": [' in prompt
    # 链路内部诊断字段不传给 Judge，避免影响评分。
    assert "verify_passed" not in prompt
    assert "retry_count" not in prompt
    assert "SECRET_CHAIN_NOTE" not in prompt


def test_judge_case_prompt_includes_multi_turn_questions() -> None:
    """多轮题 Judge Prompt 包含每一轮问题，供正确理解最终轮答案。"""
    caller = FakeCaller([make_response(4, 5, 4)])
    gold = make_gold(question="分析中国神华 2025 年的 ROE 和毛利率。")
    result = make_result(
        question=gold["question"],
        answer="第二轮答案：中国神华 2020-2025 年 ROE 趋势下降。",
        turns=[
            {"turn": 1, "question": "分析中国神华 2025 年的 ROE 和毛利率。"},
            {"turn": 2, "question": "那它 2020-2025 年的 ROE 趋势呢？"},
        ],
    )

    judge_case(gold, result, llm_caller=caller)

    prompt = caller.prompts[0]
    assert "第1轮：分析中国神华 2025 年的 ROE 和毛利率。" in prompt
    assert "第2轮：那它 2020-2025 年的 ROE 趋势呢？" in prompt


def test_judge_case_hard_zero_overrides_citation_score() -> None:
    """引用硬门槛触发时强制引用分 0，并保留 LLM 原始引用分。"""
    caller = FakeCaller([make_response(4, 4, 5)])
    gold = make_gold(citation_required=True)
    result = make_result(answer="结论没有引用标记")  # citations 有交集但无标记

    record = judge_case(gold, result, llm_caller=caller)

    assert record["judge_status"] == "ok"
    assert record["scores"]["citation"] == 0
    assert record["scores"]["correctness"] == 4
    assert record["scores"]["completeness"] == 4
    assert record["scores"]["weighted_total"] == 64.0
    assert record["citation_check"]["hard_zero"] is True
    assert record["citation_check"]["llm_citation_score"] == 5
    assert record["reasons"]["citation"].startswith("[代码硬门槛]")
    assert "引用标记" in record["reasons"]["citation"]


def test_judge_case_citation_not_required_keeps_llm_citation_score() -> None:
    """非强制引用题不触发硬门槛，引用分保留 LLM 评分。"""
    caller = FakeCaller([make_response(4, 4, 5)])
    gold = make_gold(citation_required=False, reference_citations=[])
    result = make_result(answer="结论没有引用", citations=[])

    record = judge_case(gold, result, llm_caller=caller)

    assert record["scores"]["citation"] == 5
    assert record["scores"]["weighted_total"] == 84.0
    assert record["citation_check"]["hard_zero"] is False
    assert record["citation_check"]["llm_citation_score"] == 5


@pytest.mark.parametrize(
    ("result_overrides", "expected_error"),
    [
        (
            {"status": "error", "error": "LLM 调用失败", "answer": ""},
            "LLM 调用失败",
        ),
        ({"status": "ok", "answer": "   "}, "缺失或为空"),
    ],
    ids=["result-error", "empty-answer"],
)
def test_judge_case_skips_without_calling_llm(
    result_overrides: dict[str, Any],
    expected_error: str,
) -> None:
    """端到端失败或答案为空时跳过 Judge 且不调用 LLM。"""
    caller = FakeCaller([make_response()])
    record = judge_case(
        make_gold(),
        make_result(**result_overrides),
        llm_caller=caller,
    )

    assert record["judge_status"] == "skipped"
    assert expected_error in record["error"]
    assert record["scores"] is None
    assert record["reasons"] is None
    assert record["citation_check"]["hard_zero"] in (True, False)
    assert caller.prompts == []


def test_judge_case_captures_llm_exception() -> None:
    """LLM 调用异常记录为 error，不向上抛出。"""

    def broken_caller(prompt: str) -> Any:
        raise RuntimeError("boom")

    record = judge_case(make_gold(), make_result(), llm_caller=broken_caller)

    assert record["judge_status"] == "error"
    assert record["error"] == "RuntimeError: boom"
    assert record["scores"] is None
    assert record["reasons"] is None
    assert record["usage"] == {}
    assert record["raw_response"] == ""
    assert record["elapsed_ms"] >= 0.0


def test_judge_case_captures_parse_error_and_keeps_raw_response() -> None:
    """LLM 返回非法 JSON 时记录 error，并保留原始响应、模型与 usage。"""
    caller = FakeCaller(
        [
            LLMResponse(
                content="not json",
                model="fake-model",
                usage={"prompt_tokens": 4, "completion_tokens": 2, "total_tokens": 6},
                latency_ms=1.0,
            )
        ]
    )

    record = judge_case(make_gold(), make_result(), llm_caller=caller)

    assert record["judge_status"] == "error"
    assert "Judge 响应解析失败" in record["error"]
    assert record["scores"] is None
    assert record["raw_response"] == "not json"
    assert record["model"] == "fake-model"
    assert record["usage"]["total_tokens"] == 6
    assert record["elapsed_ms"] >= 0.0


# ---------------------------------------------------------------------------
# 批量 Judge 与汇总
# ---------------------------------------------------------------------------


def test_judge_all_runs_in_order_isolates_failures_and_summarizes() -> None:
    """按金标顺序执行，缺失结果跳过、单题失败不中断，汇总正确。"""
    gold_cases = [make_gold("e01"), make_gold("e02"), make_gold("e03")]
    e2e_result = {"results": [make_result("e01"), make_result("e02")]}
    caller = FakeCaller(
        [
            make_response(
                5,
                5,
                5,
                usage={"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
            ),
            LLMResponse(
                content="not json",
                model="fake-judge",
                usage={"prompt_tokens": 4, "completion_tokens": 2, "total_tokens": 6},
                latency_ms=1.0,
            ),
        ]
    )
    progress_ids: list[str] = []

    result = judge_all(
        gold_cases,
        e2e_result,
        gold_set_label="app/eval/e2e/gold_set.json",
        results_label="app/eval/e2e/results/e2e_results_v4.json",
        llm_caller=caller,
        progress=lambda record: progress_ids.append(record["id"]),
    )

    assert result["gold_set"] == "app/eval/e2e/gold_set.json"
    assert result["results_file"] == "app/eval/e2e/results/e2e_results_v4.json"
    assert result["created_at"]
    assert result["judge"] == {
        "prompt_name": "judge",
        "prompt_version": "v1",
        "temperature": 0.0,
        "rubric": {
            "dimensions": list(DIMENSIONS),
            "weights": {
                "correctness": 0.5,
                "completeness": 0.3,
                "citation": 0.2,
            },
            "max_score": 5,
            "total_scale": 100,
        },
    }

    records = result["records"]
    assert [record["id"] for record in records] == ["e01", "e02", "e03"]
    assert [record["judge_status"] for record in records] == [
        "ok",
        "error",
        "skipped",
    ]
    assert records[1]["error"]
    assert records[2]["error"] == "结果文件中缺少该题结果"
    assert len(caller.prompts) == 2
    assert progress_ids == ["e01", "e02", "e03"]

    summary = result["summary"]
    assert summary["total"] == 3
    assert summary["judged"] == 1
    assert summary["skipped"] == 1
    assert summary["failed"] == 1
    assert summary["average_scores"] == {
        "correctness": 5.0,
        "completeness": 5.0,
        "citation": 5.0,
        "weighted_total": 100.0,
    }
    assert summary["total_tokens"] == 21
    expected_elapsed = round(sum(r["elapsed_ms"] for r in records), 3)
    assert summary["total_elapsed_ms"] == expected_elapsed


def test_summarize_judgments_empty_list() -> None:
    """空记录列表返回全 0 与 None 均值。"""
    assert summarize_judgments([]) == {
        "total": 0,
        "judged": 0,
        "skipped": 0,
        "failed": 0,
        "average_scores": {
            "correctness": None,
            "completeness": None,
            "citation": None,
            "weighted_total": None,
        },
        "total_tokens": 0,
        "total_elapsed_ms": 0.0,
    }


def test_summarize_judgments_rejects_non_list() -> None:
    """records 不是列表时抛出 ValueError。"""
    with pytest.raises(ValueError, match="records 必须是列表"):
        summarize_judgments({})  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# 命令行入口
# ---------------------------------------------------------------------------


def test_parse_args_defaults_and_custom() -> None:
    """命令行参数默认全为 None，自定义参数正确解析。"""
    defaults = parse_args([])
    assert defaults.gold_set is None
    assert defaults.results is None
    assert defaults.ids is None
    assert defaults.output is None

    custom = parse_args(
        [
            "--gold-set",
            "gold.json",
            "--results",
            "e2e_results_v4.json",
            "--ids",
            "e01,e03",
            "--output",
            "judge.json",
        ]
    )
    assert custom.gold_set == "gold.json"
    assert custom.results == "e2e_results_v4.json"
    assert custom.ids == "e01,e03"
    assert custom.output == "judge.json"


def test_main_runs_subset_writes_output_and_prints_summary(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """命令行入口用假 LLM 跑子集：写结果文件、打印进度与汇总、返回 0。"""
    gold_path = write_json(
        tmp_path / "gold_set.json",
        [make_gold("e01"), make_gold("e02")],
    )
    results_path = write_json(
        tmp_path / "e2e_results_v4.json",
        {"results": [make_result("e01"), make_result("e02")]},
    )
    output_path = tmp_path / "out" / "judge.json"
    caller = FakeCaller([make_response(4, 5, 4), make_response(5, 4, 5)])

    exit_code = main(
        [
            "--gold-set",
            str(gold_path),
            "--results",
            str(results_path),
            "--ids",
            "e02,e01",
            "--output",
            str(output_path),
        ],
        llm_caller=caller,
    )

    assert exit_code == 0
    assert output_path.exists()
    payload = json.loads(output_path.read_text(encoding="utf-8"))
    assert payload["gold_set"].endswith("gold_set.json")
    assert payload["results_file"].endswith("e2e_results_v4.json")
    assert payload["summary"]["total"] == 2
    assert payload["summary"]["judged"] == 2
    assert payload["summary"]["average_scores"]["weighted_total"] == 90.0
    assert [record["id"] for record in payload["records"]] == ["e01", "e02"]
    assert len(caller.prompts) == 2

    captured = capsys.readouterr().out
    assert (
        "[e01] ok correctness=4 completeness=5 citation=4 total=86.0"
        in captured
    )
    assert (
        "[e02] ok correctness=5 completeness=4 citation=5 total=94.0"
        in captured
    )
    assert "Judge 完成：2 题，成功 2，跳过 0，失败 0" in captured
    assert "平均总分 90.00" in captured
    assert f"结果已写入：{output_path}" in captured


def test_main_returns_non_zero_when_result_missing(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """存在跳过题时仍写结果文件，但返回退出码 1。"""
    gold_path = write_json(
        tmp_path / "gold_set.json",
        [make_gold("e01"), make_gold("e02")],
    )
    results_path = write_json(
        tmp_path / "e2e_results_v4.json",
        {"results": [make_result("e01")]},
    )
    output_path = tmp_path / "judge.json"
    caller = FakeCaller([make_response()])

    exit_code = main(
        [
            "--gold-set",
            str(gold_path),
            "--results",
            str(results_path),
            "--output",
            str(output_path),
        ],
        llm_caller=caller,
    )

    assert exit_code == 1
    assert len(caller.prompts) == 1
    payload = json.loads(output_path.read_text(encoding="utf-8"))
    assert payload["summary"]["skipped"] == 1
    assert payload["records"][1]["judge_status"] == "skipped"
    captured = capsys.readouterr().out
    assert "[e02] skipped" in captured
    assert "成功 1，跳过 1，失败 0" in captured


def test_main_checks_explicit_output_before_calling_llm(
    tmp_path: Path,
) -> None:
    """显式输出文件已存在时在调用 LLM 之前失败。"""
    gold_path = write_json(tmp_path / "gold_set.json", [make_gold("e01")])
    results_path = write_json(
        tmp_path / "e2e_results_v4.json",
        {"results": [make_result("e01")]},
    )
    existing_output = tmp_path / "existing.json"
    existing_output.write_text("keep", encoding="utf-8")
    caller = FakeCaller([make_response()])

    with pytest.raises(FileExistsError, match="拒绝覆盖"):
        main(
            [
                "--gold-set",
                str(gold_path),
                "--results",
                str(results_path),
                "--output",
                str(existing_output),
            ],
            llm_caller=caller,
        )

    assert caller.prompts == []
    assert existing_output.read_text(encoding="utf-8") == "keep"


def test_main_defaults_to_latest_results_and_versioned_output(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """不传 --results/--output 时读取最新结果并写入下一个 Judge 版本。"""
    results_dir = tmp_path / "results"
    results_dir.mkdir()
    write_json(
        results_dir / "e2e_results_v1.json",
        {"results": [make_result("e01", answer="旧结果")]},
    )
    write_json(
        results_dir / "e2e_results_v2.json",
        {"results": [make_result("e01")]},
    )
    monkeypatch.setattr(judge_module, "RESULTS_DIR", results_dir)

    gold_path = write_json(tmp_path / "gold_set.json", [make_gold("e01")])
    caller = FakeCaller([make_response()])

    exit_code = main(
        ["--gold-set", str(gold_path)],
        llm_caller=caller,
    )

    assert exit_code == 0
    saved_path = results_dir / "judge_results_v1.json"
    assert saved_path.exists()
    payload = json.loads(saved_path.read_text(encoding="utf-8"))
    assert payload["results_file"].endswith("e2e_results_v2.json")
    assert payload["summary"]["judged"] == 1


# ---------------------------------------------------------------------------
# Judge Prompt 模板
# ---------------------------------------------------------------------------


def test_judge_prompt_template_contract_and_render() -> None:
    """Judge Prompt 变量契约、量规关键词与渲染结果正确。"""
    assert JUDGE_V1.name == "judge"
    assert JUDGE_V1.version == "v1"
    assert JUDGE_V1.variables == (
        "question",
        "turns_context",
        "category",
        "difficulty",
        "reference_answer",
        "key_points",
        "expected_numbers",
        "expected_codes",
        "expected_periods",
        "reference_citations",
        "citation_required",
        "answer",
        "result_citations",
        "citation_check",
    )
    template = JUDGE_V1.template
    assert "correctness（正确性，权重 50%）" in template
    assert "completeness（完整性，权重 30%）" in template
    assert "citation（引用，权重 20%）" in template
    assert "hard_zero" in template
    assert "只输出一个 JSON 对象" in template

    prompt = JUDGE_V1.render(
        question="中国神华 2025 年商品煤产量是多少？",
        turns_context="单轮问答",
        category="公告",
        difficulty="easy",
        reference_answer="3.321 亿吨",
        key_points="[]",
        expected_numbers="[]",
        expected_codes='["601088"]',
        expected_periods='["2025-12-31"]',
        reference_citations='[{"doc_id":"doc-1","page":9}]',
        citation_required="true",
        answer="商品煤产量为 3.321 亿吨 [1]。",
        result_citations='[{"doc_id":"doc-1","page":9}]',
        citation_check='{"hard_zero": false}',
    )
    assert "中国神华 2025 年商品煤产量是多少？" in prompt
    assert "商品煤产量为 3.321 亿吨 [1]。" in prompt
    assert '"2025-12-31"' in prompt
    assert "单轮问答" in prompt
    assert '{"hard_zero": false}' in prompt
    assert '"correctness": {"score": 0, "reason": "评分理由"}' in prompt
    for placeholder in (
        "{question}",
        "{reference_answer}",
        "{answer}",
        "{citation_check}",
    ):
        assert placeholder not in prompt
