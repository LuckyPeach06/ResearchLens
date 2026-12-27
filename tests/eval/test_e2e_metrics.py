"""端到端评测指标汇总的离线单元测试。

全部使用合成数据或本地结果文件，不访问 LLM、网络或数据库。覆盖：

1. 分位数与 usage 拆分的边界口径；
2. 四项核心指标（质量/延迟/Token/幻觉率）与辅助指标计算；
3. 结果与 Judge 题目 ID 配对校验；
4. 扁平可比指标抽取与基线 delta；
5. Judge 结果文件校验、版本化路径与写入；
6. 命令行首版基线、第二版基线对比、显式基线、输出冲突与默认最新文件；
7. 真实 v4 结果 + judge_results_v1 的只读口径校验。
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

import app.eval.e2e.metrics as metrics_module
from app.eval.e2e.metrics import (
    compare_with_baseline,
    compute_metrics,
    extract_comparable_metrics,
    get_latest_judge_path,
    get_latest_metrics_path,
    get_latest_results_path,
    get_next_metrics_path,
    load_judge_results,
    load_metrics,
    main,
    parse_args,
    write_metrics,
)
from app.eval.e2e.metrics import _percentile, _usage_parts


def make_result(
    case_id: str,
    *,
    status: str = "ok",
    answer: str | None = None,
    elapsed_ms: float = 1000.0,
    usage: dict[str, Any] | None = None,
    verify_passed: bool = True,
    verify_errors: list[str] | None = None,
) -> dict[str, Any]:
    """构造一条最小端到端结果记录。"""
    if answer is None:
        answer = f"{case_id} 的答案" if status == "ok" else ""
    return {
        "id": case_id,
        "status": status,
        "error": None if status == "ok" else "exec error",
        "answer": answer,
        "verify_passed": verify_passed,
        "verify_errors": list(verify_errors or []),
        "elapsed_ms": elapsed_ms,
        "usage": usage if usage is not None else {},
    }


def make_judge_record(
    case_id: str,
    *,
    judge_status: str = "ok",
    correctness: int | None = 5,
    completeness: int | None = 5,
    citation: int | None = 5,
    weighted_total: float | None = 100.0,
    hard_zero: bool = False,
) -> dict[str, Any]:
    """构造一条最小 Judge 记录。"""
    if judge_status != "ok":
        scores = None
    else:
        scores = {
            "correctness": correctness,
            "completeness": completeness,
            "citation": citation,
            "weighted_total": weighted_total,
        }
    return {
        "id": case_id,
        "judge_status": judge_status,
        "scores": scores,
        "citation_check": {"hard_zero": hard_zero},
    }


def synthetic_data() -> tuple[dict[str, Any], dict[str, Any]]:
    """构造 4 题合成结果与 Judge 数据（e04 为执行失败题）。"""
    results = {
        "results": [
            make_result(
                "e01",
                elapsed_ms=1000.0,
                usage={
                    "prompt_tokens": 100,
                    "completion_tokens": 20,
                    "total_tokens": 120,
                },
            ),
            make_result(
                "e02",
                elapsed_ms=2000.0,
                usage={"prompt_tokens": 50, "completion_tokens": 10},
                verify_passed=False,
                verify_errors=["数字未找到依据"],
            ),
            make_result(
                "e03",
                elapsed_ms=3000.0,
                usage={
                    "prompt_tokens": 30,
                    "completion_tokens": 10,
                    "total_tokens": 35,
                },
                verify_passed=False,
            ),
            make_result(
                "e04",
                status="error",
                elapsed_ms=4000.0,
                usage={},
                verify_passed=False,
            ),
        ]
    }
    judges = {
        "records": [
            make_judge_record(
                "e01",
                correctness=5,
                completeness=5,
                citation=5,
                weighted_total=100.0,
            ),
            make_judge_record(
                "e02",
                correctness=4,
                completeness=4,
                citation=4,
                weighted_total=80.0,
            ),
            make_judge_record(
                "e03",
                correctness=2,
                completeness=3,
                citation=2,
                weighted_total=46.0,
            ),
            make_judge_record(
                "e04",
                judge_status="skipped",
                correctness=None,
                completeness=None,
                citation=None,
                weighted_total=None,
                hard_zero=True,
            ),
        ]
    }
    return results, judges


def write_json(path: Path, payload: Any) -> Path:
    """写入临时 JSON 文件。"""
    path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    return path


# ---------------------------------------------------------------------------
# 基础统计工具
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("values", "percentile", "expected"),
    [
        ([], 50, None),
        ([10], 50, 10.0),
        ([10, 20], 50, 15.0),
        ([1, 2, 3, 4], 50, 2.5),
        ([1, 2, 3, 4], 95, 3.85),
        ([1, 2, 3, 4], 0, 1.0),
        ([1, 2, 3, 4], 100, 4.0),
        ([10, 20, 30], 50, 20.0),
        ([10, 20, 30], 95, 29.0),
        ([1, True, "bad", float("nan"), 3], 50, 2.0),
    ],
)
def test_percentile_linear_interpolation(
    values: list[Any],
    percentile: float,
    expected: float | None,
) -> None:
    """线性插值分位数与非法值过滤符合口径。"""
    assert _percentile(values, percentile) == expected


@pytest.mark.parametrize("percentile", [-1, 101, float("nan"), float("inf")])
def test_percentile_rejects_invalid_percentile(percentile: float) -> None:
    """percentile 不在 0-100 或非有限数时抛 ValueError。"""
    with pytest.raises(ValueError, match="percentile"):
        _percentile([1, 2], percentile)


@pytest.mark.parametrize(
    ("usage", "expected"),
    [
        (
            {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 30},
            (10, 5, 30),
        ),
        ({"prompt_tokens": 10, "completion_tokens": 5}, (10, 5, 15)),
        (
            {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 0},
            (10, 5, 15),
        ),
        (
            {"prompt_tokens": True, "completion_tokens": -2, "total_tokens": "x"},
            (0, 0, 0),
        ),
        (None, (0, 0, 0)),
        ("bad", (0, 0, 0)),
    ],
)
def test_usage_parts_prefers_total_and_falls_back(
    usage: Any,
    expected: tuple[int, int, int],
) -> None:
    """token 解析优先 total_tokens，缺失/为 0 用 prompt+completion 兜底。"""
    assert _usage_parts(usage) == expected


# ---------------------------------------------------------------------------
# 指标计算
# ---------------------------------------------------------------------------


def test_compute_metrics_calculates_four_core_and_auxiliary_metrics() -> None:
    """合成 4 题数据的四项核心指标与辅助指标计算准确。"""
    results_data, judge_data = synthetic_data()

    computed = compute_metrics(results_data, judge_data)

    quality = computed["metrics"]["quality"]
    assert quality["average_weighted_total"] == 75.33
    assert quality["pass_rate"] == 0.5
    assert quality["pass_count"] == 2
    assert quality["total"] == 4
    assert quality["pass_threshold"] == {
        "weighted_total": 80,
        "correctness": 4,
    }
    assert quality["average_correctness"] == 3.67
    assert quality["average_completeness"] == 4.0
    assert quality["average_citation"] == 3.67
    assert computed["quality_passed_ids"] == ["e01", "e02"]
    assert computed["quality_failed_ids"] == ["e03", "e04"]

    latency = computed["metrics"]["latency"]
    assert latency == {
        "average_ms": 2500.0,
        "p50_ms": 2500.0,
        "p95_ms": 3850.0,
        "count": 4,
    }

    token = computed["metrics"]["token"]
    assert token["total_tokens"] == 215
    assert token["total_prompt_tokens"] == 180
    assert token["total_completion_tokens"] == 40
    assert token["average_tokens"] == 53.75
    assert token["average_prompt_tokens"] == 45.0
    assert token["average_completion_tokens"] == 10.0
    assert token["p95_tokens"] == 111.0
    assert token["count"] == 4

    hallucination = computed["metrics"]["hallucination"]
    assert hallucination == {
        "hallucination_rate": 0.6667,
        "hallucination_count": 2,
        "evaluable_count": 3,
        "failed_ids": ["e02", "e03"],
    }
    assert computed["verify_failed_ids"] == ["e02", "e03"]

    auxiliary = computed["auxiliary"]
    assert auxiliary["execution_success_count"] == 3
    assert auxiliary["execution_success_rate"] == 0.75
    assert auxiliary["judge_ok_count"] == 3
    assert auxiliary["judge_coverage"] == 0.75
    assert auxiliary["citation_hard_zero_count"] == 1
    assert auxiliary["citation_hard_zero_rate"] == 0.25
    assert auxiliary["low_correctness_count"] == 1
    assert auxiliary["low_correctness_rate"] == 0.25

    definitions = computed["definitions"]
    assert set(definitions) == {
        "quality",
        "latency",
        "token",
        "hallucination",
    }
    assert "80" in definitions["quality"]["pass_rule"]
    assert definitions["latency"]["percentile_method"].startswith(
        "linear_interpolation"
    )


def test_compute_metrics_handles_empty_records() -> None:
    """0 题输入返回 0 值、None 均值，不抛除零异常。"""
    computed = compute_metrics({"results": []}, {"records": []})

    quality = computed["metrics"]["quality"]
    assert quality["average_weighted_total"] is None
    assert quality["pass_rate"] == 0.0
    assert quality["total"] == 0
    assert computed["metrics"]["latency"]["average_ms"] is None
    assert computed["metrics"]["token"]["average_tokens"] is None
    assert computed["metrics"]["hallucination"]["hallucination_rate"] == 0.0
    assert computed["metrics"]["hallucination"]["evaluable_count"] == 0


@pytest.mark.parametrize(
    ("results_data", "judge_data", "message"),
    [
        (
            {"results": [make_result("e01")]},
            {"records": [make_judge_record("e02")]},
            "id 不一致",
        ),
        (
            {"results": [make_result("e01")]},
            {"records": []},
            "id 不一致",
        ),
        (
            {"results": [make_result("e01"), make_result("e01")]},
            {"records": [make_judge_record("e01")]},
            "端到端结果 id 重复",
        ),
        (
            {"results": [make_result("e01")]},
            {
                "records": [
                    make_judge_record("e01"),
                    make_judge_record("e01"),
                ]
            },
            "Judge 结果 id 重复",
        ),
        ({"results": {}}, {"records": []}, "results 列表"),
        ({"results": []}, {"records": {}}, "records 列表"),
        ("bad", {"records": []}, "results_data 必须是字典"),
        ({"results": []}, "bad", "judge_data 必须是字典"),
    ],
)
def test_compute_metrics_validates_inputs(
    results_data: Any,
    judge_data: Any,
    message: str,
) -> None:
    """结构非法或结果与 Judge 题目集不一致时抛 ValueError。"""
    with pytest.raises(ValueError, match=message):
        compute_metrics(results_data, judge_data)


# ---------------------------------------------------------------------------
# 基线比较
# ---------------------------------------------------------------------------


def test_extract_comparable_metrics_and_compare_with_baseline() -> None:
    """扁平可比指标抽取与 delta 计算（当前 − 基线）。"""
    results_data, judge_data = synthetic_data()
    computed = compute_metrics(results_data, judge_data)

    flat = extract_comparable_metrics(computed)
    assert flat == {
        "quality_average_weighted_total": 75.33,
        "quality_pass_rate": 0.5,
        "latency_average_ms": 2500.0,
        "latency_p50_ms": 2500.0,
        "latency_p95_ms": 3850.0,
        "token_total_tokens": 215.0,
        "token_average_tokens": 53.75,
        "token_p95_tokens": 111.0,
        "hallucination_rate": 0.6667,
    }

    baseline = {
        "quality_average_weighted_total": 70.0,
        "quality_pass_rate": 0.25,
        "latency_average_ms": 2000.0,
        "latency_p50_ms": None,
        "latency_p95_ms": 3000.0,
        "token_total_tokens": 100.0,
        "token_average_tokens": 25.0,
        "token_p95_tokens": 50.0,
        "hallucination_rate": 0.5,
    }
    deltas = compare_with_baseline(flat, baseline)

    assert deltas["quality_average_weighted_total"] == 5.33
    assert deltas["quality_pass_rate"] == 0.25
    assert deltas["latency_average_ms"] == 500.0
    assert deltas["latency_p50_ms"] is None
    assert deltas["latency_p95_ms"] == 850.0
    assert deltas["token_total_tokens"] == 115.0
    assert deltas["token_average_tokens"] == 28.75
    assert deltas["token_p95_tokens"] == 61.0
    assert deltas["hallucination_rate"] == 0.17


def test_extract_comparable_metrics_rejects_invalid_input() -> None:
    """缺少 metrics 字段的输入抛 ValueError。"""
    with pytest.raises(ValueError, match="缺少 metrics"):
        extract_comparable_metrics({})
    with pytest.raises(ValueError, match="必须是字典"):
        extract_comparable_metrics([])  # type: ignore[arg-type]


def test_compare_with_baseline_rejects_non_mapping() -> None:
    """入参不是映射时抛 ValueError。"""
    with pytest.raises(ValueError, match="必须是字典"):
        compare_with_baseline([], {})  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="必须是字典"):
        compare_with_baseline({}, [])  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# 读取、路径与写入
# ---------------------------------------------------------------------------


def test_load_judge_results_valid(tmp_path: Path) -> None:
    """合法 Judge 结果可以读取。"""
    path = write_json(tmp_path / "judge.json", {"records": [{"id": "e01"}]})

    assert load_judge_results(path)["records"][0]["id"] == "e01"


@pytest.mark.parametrize(
    ("payload", "message"),
    [
        (["bad"], "顶层必须是对象"),
        ({"records": {}}, "records 必须是列表"),
        ({"records": ["bad"]}, "第 1 条必须是对象"),
        ({"records": [{"judge_status": "ok"}]}, "缺少非空字符串 id"),
        (
            {"records": [{"id": "e01"}, {"id": "e01"}]},
            "id 重复",
        ),
    ],
)
def test_load_judge_results_rejects_invalid_payload(
    tmp_path: Path,
    payload: Any,
    message: str,
) -> None:
    """非法 Judge 结果结构抛 ValueError。"""
    path = write_json(tmp_path / "judge.json", payload)
    with pytest.raises(ValueError, match=message):
        load_judge_results(path)


def test_load_metrics_requires_metrics_dict(tmp_path: Path) -> None:
    """指标基线文件必须包含 metrics 字典。"""
    with pytest.raises(ValueError, match="顶层必须是对象"):
        load_metrics(write_json(tmp_path / "m.json", []))
    with pytest.raises(ValueError, match="缺少 metrics"):
        load_metrics(write_json(tmp_path / "m.json", {"baseline": {}}))
    assert load_metrics(write_json(tmp_path / "m.json", {"metrics": {}})) == {
        "metrics": {}
    }


def test_versioned_paths_and_write_metrics(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """版本化路径扫描、递增与写入不覆盖行为正确。"""
    results_dir = tmp_path / "results"
    monkeypatch.setattr(metrics_module, "RESULTS_DIR", results_dir)

    assert get_latest_results_path() is None
    assert get_latest_judge_path() is None
    assert get_latest_metrics_path() is None
    assert get_next_metrics_path() == results_dir / "metrics_v1.json"

    results_dir.mkdir()
    (results_dir / "e2e_results_v1.json").write_text("{}", encoding="utf-8")
    (results_dir / "e2e_results_v2.json").write_text("{}", encoding="utf-8")
    (results_dir / "judge_results_v3.json").write_text("{}", encoding="utf-8")
    (results_dir / "metrics_v1.json").write_text("{}", encoding="utf-8")
    (results_dir / "metrics_v3.json").write_text("{}", encoding="utf-8")
    (results_dir / "metrics_v10.txt").write_text("ignore", encoding="utf-8")

    assert get_latest_results_path() == results_dir / "e2e_results_v2.json"
    assert get_latest_judge_path() == results_dir / "judge_results_v3.json"
    assert get_latest_metrics_path() == results_dir / "metrics_v3.json"
    assert get_next_metrics_path() == results_dir / "metrics_v4.json"

    payload = {"metrics": {"quality": {"note": "中文内容"}}}
    saved = write_metrics(payload)
    assert saved == results_dir / "metrics_v4.json"
    text = saved.read_text(encoding="utf-8")
    assert "中文内容" in text
    assert "\\u4e2d" not in text
    assert json.loads(text) == payload

    existing = tmp_path / "existing.json"
    existing.write_text("keep", encoding="utf-8")
    with pytest.raises(FileExistsError, match="拒绝覆盖"):
        write_metrics(payload, existing)
    assert existing.read_text(encoding="utf-8") == "keep"

    nested = tmp_path / "nested" / "metrics.json"
    assert write_metrics(payload, nested) == nested

    with pytest.raises(ValueError, match="metrics_result 必须是字典"):
        write_metrics([], None)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# 命令行入口
# ---------------------------------------------------------------------------


def test_parse_args_defaults_and_custom() -> None:
    """参数默认全为 None，自定义参数可解析。"""
    defaults = parse_args([])
    assert defaults.results is None
    assert defaults.judge is None
    assert defaults.baseline is None
    assert defaults.output is None

    custom = parse_args(
        [
            "--results",
            "e2e.json",
            "--judge",
            "judge.json",
            "--baseline",
            "base.json",
            "--output",
            "metrics.json",
        ]
    )
    assert custom.results == "e2e.json"
    assert custom.judge == "judge.json"
    assert custom.baseline == "base.json"
    assert custom.output == "metrics.json"


def test_main_first_run_creates_self_baseline(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """首次运行生成 metrics_v1.json，并把自身作为基线。"""
    results_dir = tmp_path / "results"
    monkeypatch.setattr(metrics_module, "RESULTS_DIR", results_dir)
    results_data, judge_data = synthetic_data()
    results_path = write_json(tmp_path / "e2e_results_v4.json", results_data)
    judge_path = write_json(tmp_path / "judge_results_v1.json", judge_data)

    exit_code = main(
        ["--results", str(results_path), "--judge", str(judge_path)]
    )

    assert exit_code == 0
    saved_path = results_dir / "metrics_v1.json"
    assert saved_path.exists()
    payload = json.loads(saved_path.read_text(encoding="utf-8"))
    assert payload["results_file"].endswith("e2e_results_v4.json")
    assert payload["judge_results_file"].endswith("judge_results_v1.json")
    assert payload["metrics"]["quality"]["average_weighted_total"] == 75.33
    assert payload["baseline"]["is_baseline"] is True
    assert payload["baseline"]["source"] == "self"
    assert payload["baseline"]["metrics"] == extract_comparable_metrics(payload)
    assert payload["comparison_to_baseline"] is None

    output = capsys.readouterr().out
    assert "指标计算完成：4 题" in output
    assert "质量：平均加权总分 75.33 / 100，合格率 50.0%（2/4）" in output
    assert "延迟：平均 2500.00ms，P50 2500.00ms，P95 3850.00ms" in output
    assert "Token：总计 215，每题平均 53.75（prompt 180 / completion 40）" in output
    assert "幻觉率：66.7%（2/3）" in output
    assert "基线：本次结果作为首个基线（source=self）" in output
    assert f"结果已写入：{saved_path}" in output


def test_main_second_run_compares_with_previous_metrics(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """存在已有 metrics_v1 时生成 metrics_v2 并输出正确 delta。"""
    results_dir = tmp_path / "results"
    results_dir.mkdir()
    monkeypatch.setattr(metrics_module, "RESULTS_DIR", results_dir)
    baseline_payload = {
        "created_at": "2026-12-25T00:00:00+00:00",
        "metrics": {
            "quality": {
                "average_weighted_total": 70.0,
                "pass_rate": 0.25,
            },
            "latency": {
                "average_ms": 2000.0,
                "p50_ms": 1500.0,
                "p95_ms": 3000.0,
            },
            "token": {
                "total_tokens": 100,
                "average_tokens": 25.0,
                "p95_tokens": 50.0,
            },
            "hallucination": {"hallucination_rate": 0.5},
        },
    }
    write_json(results_dir / "metrics_v1.json", baseline_payload)
    results_data, judge_data = synthetic_data()
    results_path = write_json(tmp_path / "e2e_results_v5.json", results_data)
    judge_path = write_json(tmp_path / "judge_results_v2.json", judge_data)

    exit_code = main(
        ["--results", str(results_path), "--judge", str(judge_path)]
    )

    assert exit_code == 0
    saved_path = results_dir / "metrics_v2.json"
    assert saved_path.exists()
    payload = json.loads(saved_path.read_text(encoding="utf-8"))
    baseline = payload["baseline"]
    assert baseline["is_baseline"] is False
    assert baseline["source"].endswith("metrics_v1.json")
    assert baseline["metrics"]["quality_average_weighted_total"] == 70.0
    assert payload["comparison_to_baseline"]["baseline_source"] == baseline["source"]
    deltas = payload["comparison_to_baseline"]["deltas"]
    assert deltas["quality_average_weighted_total"] == 5.33
    assert deltas["quality_pass_rate"] == 0.25
    assert deltas["latency_average_ms"] == 500.0
    assert deltas["latency_p50_ms"] == 1000.0
    assert deltas["latency_p95_ms"] == 850.0
    assert deltas["token_total_tokens"] == 115.0
    assert deltas["token_average_tokens"] == 28.75
    assert deltas["token_p95_tokens"] == 61.0
    assert deltas["hallucination_rate"] == 0.17

    output = capsys.readouterr().out
    assert "基线对比：" in output
    assert "Δ质量均分=5.33" in output
    assert "Δ平均Token=28.75" in output
    assert "Δ幻觉率=+17.0pp" in output


def test_main_explicit_baseline_and_output_conflict(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """显式 --baseline 生效；显式 --output 已存在时拒绝覆盖。"""
    results_dir = tmp_path / "results"
    monkeypatch.setattr(metrics_module, "RESULTS_DIR", results_dir)
    results_data, judge_data = synthetic_data()
    results_path = write_json(tmp_path / "e2e_results_v4.json", results_data)
    judge_path = write_json(tmp_path / "judge_results_v1.json", judge_data)
    baseline_path = write_json(
        tmp_path / "custom_baseline.json",
        {
            "metrics": {
                "quality": {"average_weighted_total": 75.33},
                "latency": {"average_ms": 2500.0},
            }
        },
    )
    output_path = tmp_path / "out.json"

    exit_code = main(
        [
            "--results",
            str(results_path),
            "--judge",
            str(judge_path),
            "--baseline",
            str(baseline_path),
            "--output",
            str(output_path),
        ]
    )

    assert exit_code == 0
    payload = json.loads(output_path.read_text(encoding="utf-8"))
    assert payload["baseline"]["source"].endswith("custom_baseline.json")
    assert payload["comparison_to_baseline"]["deltas"][
        "quality_average_weighted_total"
    ] == 0.0

    existing = tmp_path / "existing_metrics.json"
    existing.write_text("keep", encoding="utf-8")
    with pytest.raises(FileExistsError, match="拒绝覆盖"):
        main(
            [
                "--results",
                str(results_path),
                "--judge",
                str(judge_path),
                "--output",
                str(existing),
            ]
        )
    assert existing.read_text(encoding="utf-8") == "keep"


def test_main_defaults_to_latest_results_and_judge(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """不传 --results/--judge 时读取目录下最新版本文件并写 metrics_v1。"""
    results_dir = tmp_path / "results"
    results_dir.mkdir()
    monkeypatch.setattr(metrics_module, "RESULTS_DIR", results_dir)
    results_data, judge_data = synthetic_data()
    write_json(results_dir / "e2e_results_v1.json", results_data)
    write_json(results_dir / "e2e_results_v2.json", results_data)
    write_json(results_dir / "judge_results_v1.json", judge_data)
    write_json(results_dir / "judge_results_v2.json", judge_data)

    exit_code = main([])

    assert exit_code == 0
    saved_path = results_dir / "metrics_v1.json"
    assert saved_path.exists()
    payload = json.loads(saved_path.read_text(encoding="utf-8"))
    assert payload["results_file"].endswith("e2e_results_v2.json")
    assert payload["judge_results_file"].endswith("judge_results_v2.json")


def test_main_raises_when_no_results_or_judge_files(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """目录下没有结果或 Judge 文件时抛 FileNotFoundError。"""
    results_dir = tmp_path / "results"
    monkeypatch.setattr(metrics_module, "RESULTS_DIR", results_dir)

    with pytest.raises(FileNotFoundError, match="端到端结果"):
        main([])

    results_data, _ = synthetic_data()
    results_path = write_json(tmp_path / "e2e_results_v4.json", results_data)
    with pytest.raises(FileNotFoundError, match="未找到与"):
        main(["--results", str(results_path)])


def test_main_rejects_explicit_mismatched_judge_results_file(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """显式指定的 Judge 元数据 results_file 与实际结果不一致时拒绝计算。"""
    results_dir = tmp_path / "results"
    monkeypatch.setattr(metrics_module, "RESULTS_DIR", results_dir)
    results_data, judge_data = synthetic_data()
    results_path = write_json(tmp_path / "e2e_results_v5.json", results_data)
    judge_data["results_file"] = "app/eval/e2e/results/e2e_results_v4.json"
    judge_path = write_json(tmp_path / "judge_results_v2.json", judge_data)

    with pytest.raises(ValueError, match="不匹配"):
        main(["--results", str(results_path), "--judge", str(judge_path)])


def test_main_default_judge_selection_matches_results_file(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """未显式传 --judge 时选择与 results_file 匹配的最新 Judge 文件。"""
    results_dir = tmp_path / "results"
    results_dir.mkdir()
    monkeypatch.setattr(metrics_module, "RESULTS_DIR", results_dir)
    results_data, judge_data = synthetic_data()

    results_v5 = write_json(
        results_dir / "e2e_results_v5.json",
        results_data,
    )
    results_v6 = write_json(
        results_dir / "e2e_results_v6.json",
        results_data,
    )
    judge_v1_data = dict(judge_data)
    judge_v1_data["results_file"] = metrics_module._display_path(results_v5)
    write_json(results_dir / "judge_results_v1.json", judge_v1_data)
    judge_v2_data = dict(judge_data)
    judge_v2_data["results_file"] = metrics_module._display_path(results_v6)
    write_json(results_dir / "judge_results_v2.json", judge_v2_data)

    exit_code = main(["--results", str(results_v5)])

    assert exit_code == 0
    payload = json.loads(
        (results_dir / "metrics_v1.json").read_text(encoding="utf-8")
    )
    assert payload["results_file"].endswith("e2e_results_v5.json")
    assert payload["judge_results_file"].endswith("judge_results_v1.json")


def test_main_rejects_when_no_judge_matches_results_file(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """默认扫描所有 Judge 文件都没有匹配 results_file 时给出明确异常。"""
    results_dir = tmp_path / "results"
    results_dir.mkdir()
    monkeypatch.setattr(metrics_module, "RESULTS_DIR", results_dir)
    results_data, judge_data = synthetic_data()
    results_v5 = write_json(
        results_dir / "e2e_results_v5.json",
        results_data,
    )
    judge_v1_data = dict(judge_data)
    judge_v1_data["results_file"] = "app/eval/e2e/results/e2e_results_v4.json"
    write_json(results_dir / "judge_results_v1.json", judge_v1_data)

    with pytest.raises(FileNotFoundError, match="未找到与"):
        main(["--results", str(results_v5)])


# ---------------------------------------------------------------------------
# 真实结果只读口径校验
# ---------------------------------------------------------------------------


def test_real_v4_and_judge_v1_metrics_match_expected_baseline() -> None:
    """若本地 v4 与 judge_results_v1 存在，校验首版基线口径。"""
    results_path = metrics_module.RESULTS_DIR / "e2e_results_v4.json"
    judge_path = metrics_module.RESULTS_DIR / "judge_results_v1.json"
    if not results_path.exists() or not judge_path.exists():
        pytest.skip("本地 v4 结果或 judge_results_v1.json 不存在")

    results_data = json.loads(results_path.read_text(encoding="utf-8"))
    judge_data = load_judge_results(judge_path)
    computed = compute_metrics(results_data, judge_data)

    quality = computed["metrics"]["quality"]
    assert quality["average_weighted_total"] == 82.4
    assert quality["pass_count"] == 16
    assert quality["total"] == 20
    assert quality["pass_rate"] == 0.8
    assert set(computed["quality_failed_ids"]) == {
        "e05",
        "e14",
        "e19",
        "e20",
    }

    token = computed["metrics"]["token"]
    assert token["total_tokens"] == 98978
    assert token["average_tokens"] == 4948.9

    hallucination = computed["metrics"]["hallucination"]
    assert hallucination["hallucination_count"] == 0
    assert hallucination["evaluable_count"] == 20
    assert hallucination["hallucination_rate"] == 0.0
    assert computed["auxiliary"]["execution_success_rate"] == 1.0
    assert computed["auxiliary"]["judge_coverage"] == 1.0
    assert computed["auxiliary"]["citation_hard_zero_count"] == 0
    assert computed["auxiliary"]["low_correctness_count"] == 2
    assert computed["auxiliary"]["low_correctness_rate"] == 0.1


def test_compute_metrics_breaks_down_auxiliary_metrics_by_category() -> None:
    """auxiliary.by_category 按类别统计执行成功率、质量均值、合格率与幻觉率。"""
    results = {
        "results": [
            {
                **make_result("e01", usage={"prompt_tokens": 20, "completion_tokens": 10}),
                "category": "诊股",
            },
            {
                **make_result("e02", verify_passed=False, verify_errors=["bad"]),
                "category": "诊股",
            },
            {
                **make_result("e03"),
                "category": "选股",
            },
        ]
    }
    judges = {
        "records": [
            make_judge_record(
                "e01", correctness=5, completeness=5, citation=5, weighted_total=100.0
            ),
            make_judge_record(
                "e02", correctness=3, completeness=3, citation=3, weighted_total=60.0
            ),
            make_judge_record(
                "e03", correctness=4, completeness=5, citation=4, weighted_total=86.0
            ),
        ]
    }

    computed = compute_metrics(results, judges)
    by_category = computed["auxiliary"]["by_category"]

    assert list(by_category) == ["诊股", "选股"]
    assert by_category["诊股"] == {
        "total": 2,
        "execution_success_rate": 1.0,
        "judge_coverage": 1.0,
        "average_weighted_total": 80.0,
        "pass_rate": 0.5,
        "hallucination_rate": 0.5,
        "average_tokens": 15.0,
        "average_elapsed_ms": 1000.0,
    }
    assert by_category["选股"]["total"] == 1
    assert by_category["选股"]["average_weighted_total"] == 86.0
    assert by_category["选股"]["pass_rate"] == 1.0
    assert by_category["选股"]["hallucination_rate"] == 0.0


def test_compute_metrics_category_breakdown_empty_and_fallback() -> None:
    """空记录时 by_category 为空字典；记录缺 category 时归入未分类。"""
    empty = compute_metrics({"results": []}, {"records": []})
    assert empty["auxiliary"]["by_category"] == {}

    results = {"results": [make_result("e01")]}
    judges = {"records": [make_judge_record("e01")]}
    computed = compute_metrics(results, judges)
    assert list(computed["auxiliary"]["by_category"]) == ["未分类"]
