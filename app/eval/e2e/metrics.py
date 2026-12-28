"""端到端评测四项核心指标汇总：质量、延迟、Token 与幻觉率。

模块职责：
    1. 读取一次端到端结果文件（``e2e_results_v{N}.json``）与对应 LLM Judge
       结果文件（``judge_results_v{N}.json``）；
    2. 校验两份结果的题目 ID 集合一致，避免错配；
    3. 计算四项核心指标：
       - 质量：Judge 加权总分均值 + 合格率（加权总分 ≥ 80 且正确性 ≥ 4）；
       - 延迟：elapsed_ms 的平均值、P50、P95（线性插值分位数）；
       - Token：用量总量、每题均值、P95 及 prompt/completion 拆分；
       - 幻觉率：有效答案中 verify_passed 非 True 或 verify_errors 非空的占比；
    4. 输出辅助指标（执行成功率、Judge 覆盖率、引用硬门槛、低正确性比例等），
       不混入幻觉率；
    5. 版本化写入 ``metrics_v{N}.json``，首版作为基线，后续版本与基线比较并
       输出核心指标 delta。

口径说明：
    - 质量均值只在 ``judge_status == "ok"`` 且分数齐全的记录上计算；合格率分母
      为全部配对题目，跳过/失败题计为不合格；
    - 幻觉率只统计有效答案（端到端 ``status == "ok"`` 且答案非空）；执行失败
      不计入有效答案分母，但会体现在辅助指标执行成功率中；
    - 延迟统计全部结果记录的实际耗时；Token 统计全部结果记录；
    - 不新增第三方依赖，不访问网络、LLM 或数据库。
"""

from __future__ import annotations

import argparse
import math
from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from app.eval.e2e.storage import (
    PROJECT_ROOT,
    display_path as _display_path,
    latest_versioned_path,
    load_e2e_results,
    load_judge_results,
    load_metrics,
    next_versioned_path,
    versioned_paths,
    write_versioned_json,
)


EVAL_DIR = Path(__file__).resolve().parent
RESULTS_DIR = EVAL_DIR / "results"

E2E_PREFIX = "e2e_results_v"
JUDGE_PREFIX = "judge_results_v"
METRICS_PREFIX = "metrics_v"
RESULT_SUFFIX = ".json"

# 质量合格阈值：单题加权总分 ≥ 80 且正确性 ≥ 4。
QUALITY_PASS_SCORE = 80
QUALITY_PASS_CORRECTNESS = 4

__all__ = [
    "E2E_PREFIX",
    "EVAL_DIR",
    "JUDGE_PREFIX",
    "METRICS_PREFIX",
    "QUALITY_PASS_CORRECTNESS",
    "QUALITY_PASS_SCORE",
    "RESULTS_DIR",
    "RESULT_SUFFIX",
    "compare_with_baseline",
    "compute_metrics",
    "extract_comparable_metrics",
    "get_latest_judge_path",
    "get_latest_metrics_path",
    "get_latest_results_path",
    "get_next_metrics_path",
    "load_judge_results",
    "load_metrics",
    "main",
    "parse_args",
    "write_metrics",
]


# ---------------------------------------------------------------------------
# 路径、读取与写入
# ---------------------------------------------------------------------------

def get_latest_results_path() -> Path | None:
    """返回版本号最大的端到端结果文件路径；没有时返回 None。"""
    return latest_versioned_path(RESULTS_DIR, E2E_PREFIX, RESULT_SUFFIX)


def get_latest_judge_path() -> Path | None:
    """返回版本号最大的 Judge 结果文件路径；没有时返回 None。"""
    return latest_versioned_path(RESULTS_DIR, JUDGE_PREFIX, RESULT_SUFFIX)


def get_latest_metrics_path() -> Path | None:
    """返回版本号最大的指标文件路径；没有时返回 None（首次建立基线）。"""
    return latest_versioned_path(RESULTS_DIR, METRICS_PREFIX, RESULT_SUFFIX)


def get_next_metrics_path() -> Path:
    """返回下一个可用的版本化指标文件路径，不创建目录、不写文件。"""
    return next_versioned_path(
        RESULTS_DIR,
        METRICS_PREFIX,
        RESULT_SUFFIX,
    )


def write_metrics(
    metrics_result: dict[str, Any],
    path: Path | None = None,
) -> Path:
    """把指标结果写入新的 JSON 文件，不覆盖已有文件。

    参数
    ----
    metrics_result:
        待写出的指标结果字典；必须可被 JSON 序列化。
    path:
        可选输出路径；为 None 时自动生成下一个版本文件
        ``metrics_v{N}.json``。显式路径已存在时拒绝覆盖。

    返回
    ----
    Path
        实际写入的结果文件路径。

    异常
    ----
    ValueError
        ``metrics_result`` 不是字典或无法序列化为 JSON 时抛出。
    FileExistsError
        目标文件已存在（含并发创建场景）时抛出。
    OSError
        目录创建或写入失败时抛出。

    说明
    ----
    序列化与独占写入复用 ``app.eval.e2e.storage.write_versioned_json``。
    """
    if not isinstance(metrics_result, dict):
        raise ValueError("metrics_result 必须是字典")
    return write_versioned_json(
        metrics_result,
        prefix=METRICS_PREFIX,
        label="指标结果文件",
        path=path,
        results_dir=RESULTS_DIR,
        suffix=RESULT_SUFFIX,
    )


# ---------------------------------------------------------------------------
# 基础统计工具
# ---------------------------------------------------------------------------

def _is_finite_number(value: object) -> bool:
    """判断值是否为非 bool 的有限数字。"""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    return math.isfinite(float(value))


def _percentile(values: Sequence[float], percentile: float) -> float | None:
    """计算线性插值分位数。

    参数
    ----
    values:
        数值序列；非数值、bool、NaN/Inf 会被忽略。
    percentile:
        百分位，范围 0-100（例如 50 表示 P50、95 表示 P95）。

    返回
    ----
    float | None
        线性插值分位数，保留 2 位小数；没有有效数值时返回 None。

    异常
    ----
    ValueError
        ``percentile`` 不是有限数或不在 0-100 范围内时抛出。

    说明
    ----
    采用 ``rank = (n - 1) * p / 100``，在相邻排序值之间线性插值，
    与常见统计库默认分位数口径一致。
    """
    if not _is_finite_number(percentile) or not 0 <= float(percentile) <= 100:
        raise ValueError("percentile 必须是 0-100 之间的有限数值")

    numbers = sorted(
        float(value)
        for value in values
        if _is_finite_number(value)
    )
    if not numbers:
        return None
    if len(numbers) == 1:
        return round(numbers[0], 2)

    p = float(percentile)
    if p <= 0:
        return round(numbers[0], 2)
    if p >= 100:
        return round(numbers[-1], 2)

    rank = (len(numbers) - 1) * p / 100.0
    lower = math.floor(rank)
    upper = math.ceil(rank)
    if lower == upper:
        return round(numbers[lower], 2)

    fraction = rank - lower
    interpolated = (
        numbers[lower] * (1.0 - fraction) + numbers[upper] * fraction
    )
    return round(interpolated, 2)


def _non_negative_int(value: object) -> int:
    """把 token 字段规范化为非负整数，bool/负数/非整数返回 0。"""
    if isinstance(value, bool) or not isinstance(value, int):
        return 0
    return value if value >= 0 else 0


def _usage_parts(usage: object) -> tuple[int, int, int]:
    """提取单题 usage 的 (prompt_tokens, completion_tokens, total_tokens)。

    参数
    ----
    usage:
        端到端结果中的 ``usage`` 字段，通常为字典。

    返回
    ----
    tuple[int, int, int]
        优先使用 ``total_tokens``；当其为 0 或缺失且 prompt/completion
        有值时，用两者之和兜底；非法字段按 0 处理。
    """
    if not isinstance(usage, Mapping):
        return 0, 0, 0

    prompt_tokens = _non_negative_int(usage.get("prompt_tokens"))
    completion_tokens = _non_negative_int(usage.get("completion_tokens"))
    total_tokens = _non_negative_int(usage.get("total_tokens"))
    if total_tokens == 0 and (prompt_tokens or completion_tokens):
        total_tokens = prompt_tokens + completion_tokens
    return prompt_tokens, completion_tokens, total_tokens


def _score_value(scores: object, key: str) -> float | None:
    """安全读取 Judge 分数中的某个维度数值。"""
    if not isinstance(scores, Mapping):
        return None
    value = scores.get(key)
    if not _is_finite_number(value):
        return None
    return float(value)


# ---------------------------------------------------------------------------
# 指标计算
# ---------------------------------------------------------------------------

def _metric_definitions() -> dict[str, Any]:
    """返回四项核心指标的口径说明，写入输出文件供审计与报告引用。"""
    return {
        "quality": {
            "source": "judge_results(records[].scores)",
            "average": "judge_status=ok 记录的 weighted_total 均值（0-100）",
            "pass_rule": (
                f"weighted_total >= {QUALITY_PASS_SCORE} 且 "
                f"correctness >= {QUALITY_PASS_CORRECTNESS}"
            ),
            "pass_rate_denominator": "全部配对题目（skip/error 记不合格）",
        },
        "latency": {
            "source": "e2e_results(records[].elapsed_ms)",
            "unit": "ms",
            "statistics": ["average_ms", "p50_ms", "p95_ms"],
            "percentile_method": "linear_interpolation: rank=(n-1)*p/100",
        },
        "token": {
            "source": "e2e_results(records[].usage)",
            "unit": "tokens",
            "per_question_rule": (
                "total_tokens；缺失或为 0 时用 prompt_tokens + completion_tokens 兜底"
            ),
        },
        "hallucination": {
            "source": "e2e_results(records[].verify_passed / verify_errors)",
            "evaluable_rule": "status == ok 且答案为非空字符串",
            "definition": (
                "有效答案中 verify_passed 非 True 或 verify_errors 非空的题目占比"
            ),
        },
    }


def _metric_quality(
    ordered_ids: list[str],
    judge_by_id: dict[str, dict[str, Any]],
) -> tuple[dict[str, Any], dict[str, Any], list[str], list[str]]:
    """计算质量指标与 Judge 覆盖率辅助指标。"""
    total = len(ordered_ids)
    judged_ok = 0
    pass_ids: list[str] = []
    failed_ids: list[str] = []
    low_correctness_count = 0

    sum_weighted = 0.0
    sum_correctness = 0.0
    sum_completeness = 0.0
    sum_citation = 0.0

    for case_id in ordered_ids:
        record = judge_by_id.get(case_id, {})
        status = record.get("judge_status")
        scores = record.get("scores")
        weighted = _score_value(scores, "weighted_total")
        correctness = _score_value(scores, "correctness")
        completeness = _score_value(scores, "completeness")
        citation = _score_value(scores, "citation")

        valid = (
            status == "ok"
            and weighted is not None
            and correctness is not None
            and completeness is not None
            and citation is not None
        )
        passed = (
            valid
            and weighted >= QUALITY_PASS_SCORE
            and correctness >= QUALITY_PASS_CORRECTNESS
        )
        if valid:
            judged_ok += 1
            sum_weighted += weighted
            sum_correctness += correctness
            sum_completeness += completeness
            sum_citation += citation
            if correctness <= 2:
                low_correctness_count += 1

        if passed:
            pass_ids.append(case_id)
        else:
            failed_ids.append(case_id)

    if judged_ok:
        average_weighted_total: float | None = round(
            sum_weighted / judged_ok, 2
        )
        average_correctness: float | None = round(
            sum_correctness / judged_ok, 2
        )
        average_completeness: float | None = round(
            sum_completeness / judged_ok, 2
        )
        average_citation: float | None = round(
            sum_citation / judged_ok, 2
        )
    else:
        average_weighted_total = None
        average_correctness = None
        average_completeness = None
        average_citation = None

    quality = {
        "average_weighted_total": average_weighted_total,
        "pass_rate": round(len(pass_ids) / total, 4) if total else 0.0,
        "pass_count": len(pass_ids),
        "total": total,
        "pass_threshold": {
            "weighted_total": QUALITY_PASS_SCORE,
            "correctness": QUALITY_PASS_CORRECTNESS,
        },
        "average_correctness": average_correctness,
        "average_completeness": average_completeness,
        "average_citation": average_citation,
    }
    aux = {
        "judge_ok_count": judged_ok,
        "judge_coverage": round(judged_ok / total, 4) if total else 0.0,
        "low_correctness_count": low_correctness_count,
        "low_correctness_rate": (
            round(low_correctness_count / total, 4) if total else 0.0
        ),
    }
    return quality, aux, pass_ids, failed_ids


def _metric_latency(result_records: list[dict[str, Any]]) -> dict[str, Any]:
    """计算延迟指标：所有结果记录 elapsed_ms 的均值与 P50/P95。"""
    elapsed_values: list[float] = []
    for record in result_records:
        raw = record.get("elapsed_ms")
        if _is_finite_number(raw) and float(raw) >= 0:
            elapsed_values.append(float(raw))

    count = len(elapsed_values)
    return {
        "average_ms": (
            round(sum(elapsed_values) / count, 2) if count else None
        ),
        "p50_ms": _percentile(elapsed_values, 50),
        "p95_ms": _percentile(elapsed_values, 95),
        "count": count,
    }


def _metric_token(result_records: list[dict[str, Any]]) -> dict[str, Any]:
    """计算 Token 指标：总量、每题均值、P95 与 prompt/completion 拆分。"""
    count = len(result_records)
    total_prompt = 0
    total_completion = 0
    total_tokens = 0
    per_question: list[float] = []

    for record in result_records:
        prompt, completion, total = _usage_parts(record.get("usage"))
        total_prompt += prompt
        total_completion += completion
        total_tokens += total
        per_question.append(float(total))

    return {
        "total_tokens": total_tokens,
        "total_prompt_tokens": total_prompt,
        "total_completion_tokens": total_completion,
        "average_tokens": (
            round(total_tokens / count, 2) if count else None
        ),
        "average_prompt_tokens": (
            round(total_prompt / count, 2) if count else None
        ),
        "average_completion_tokens": (
            round(total_completion / count, 2) if count else None
        ),
        "p95_tokens": _percentile(per_question, 95),
        "count": count,
    }


def _metric_hallucination(
    result_records: list[dict[str, Any]],
) -> tuple[dict[str, Any], list[str]]:
    """计算幻觉率：有效答案中 verify 未通过题目的比例。"""
    evaluable_count = 0
    failed_ids: list[str] = []

    for record in result_records:
        answer = record.get("answer")
        is_evaluable = (
            record.get("status") == "ok"
            and isinstance(answer, str)
            and bool(answer.strip())
        )
        if not is_evaluable:
            continue
        evaluable_count += 1
        verify_passed = record.get("verify_passed")
        verify_errors = record.get("verify_errors")
        if verify_passed is not True or bool(verify_errors):
            failed_ids.append(str(record.get("id") or ""))

    return {
        "hallucination_rate": (
            round(len(failed_ids) / evaluable_count, 4)
            if evaluable_count
            else 0.0
        ),
        "hallucination_count": len(failed_ids),
        "evaluable_count": evaluable_count,
        "failed_ids": failed_ids,
    }, failed_ids


def _auxiliary(
    result_records: list[dict[str, Any]],
    judge_by_id: dict[str, dict[str, Any]],
    ordered_ids: list[str],
    quality_aux: dict[str, Any],
) -> dict[str, Any]:
    """汇总辅助指标（不混入四项核心指标）。"""
    total = len(ordered_ids)
    execution_success_count = sum(
        1
        for record in result_records
        if record.get("status") == "ok"
    )
    citation_hard_zero_count = 0
    for case_id in ordered_ids:
        record = judge_by_id.get(case_id, {})
        citation_check = record.get("citation_check")
        if (
            isinstance(citation_check, Mapping)
            and citation_check.get("hard_zero") is True
        ):
            citation_hard_zero_count += 1

    return {
        "execution_success_count": execution_success_count,
        "execution_success_rate": (
            round(execution_success_count / total, 4) if total else 0.0
        ),
        "judge_ok_count": quality_aux["judge_ok_count"],
        "judge_coverage": quality_aux["judge_coverage"],
        "citation_hard_zero_count": citation_hard_zero_count,
        "citation_hard_zero_rate": (
            round(citation_hard_zero_count / total, 4) if total else 0.0
        ),
        "low_correctness_count": quality_aux["low_correctness_count"],
        "low_correctness_rate": quality_aux["low_correctness_rate"],
    }


def _category_breakdown(
    result_records: list[dict[str, Any]],
    judge_by_id: dict[str, dict[str, Any]],
) -> dict[str, dict[str, Any]]:
    """按题目类别统计执行、质量、延迟、Token 与幻觉率辅助指标。

    参数
    ----
    result_records:
        端到端结果记录列表；优先读取记录中的 ``category``，缺失时从对应
        Judge 记录读取，仍缺失归入 ``"未分类"``。
    judge_by_id:
        题目 id 到 Judge 记录的映射。

    返回
    ----
    dict[str, dict[str, Any]]
        类别名到统计块的映射，类别按名称排序；每个统计块包含
        ``total / execution_success_rate / judge_coverage /
        average_weighted_total / pass_rate / hallucination_rate /
        average_tokens / average_elapsed_ms``。

    说明
    ----
    计算口径与整体四项指标一致：质量均值只在 judge_status=ok 且分数齐全
    的记录上求平均；合格率分母为该类别全部题目；幻觉率只在有效答案
    （status=ok 且非空答案）上统计；无数据的类别返回 None/0。
    """
    # 结果记录缺少 category 时回退到 Judge 记录分类，最后归入“未分类”。
    buckets: dict[str, list[dict[str, Any]]] = {}
    for record in result_records:
        if not isinstance(record, Mapping):
            continue
        raw_category = record.get("category")
        category = (
            raw_category.strip()
            if isinstance(raw_category, str) and raw_category.strip()
            else ""
        )
        if not category:
            case_id = str(record.get("id") or "")
            judge_record = judge_by_id.get(case_id, {})
            raw_judge_category = judge_record.get("category")
            if isinstance(raw_judge_category, str) and raw_judge_category.strip():
                category = raw_judge_category.strip()
        category = category or "未分类"
        buckets.setdefault(category, []).append(dict(record))

    breakdown: dict[str, dict[str, Any]] = {}
    for category in sorted(buckets):
        records = buckets[category]
        total = len(records)
        execution_success = 0
        evaluable = 0
        hallucination_failed = 0
        total_tokens = 0
        elapsed_values: list[float] = []
        judged_ok = 0
        pass_count = 0
        weighted_sum = 0.0

        for record in records:
            if record.get("status") == "ok":
                execution_success += 1
            answer = record.get("answer")
            # 只有有效非空答案才纳入幻觉率分母；verify 未通过或存在错误计数一次。
            if (
                record.get("status") == "ok"
                and isinstance(answer, str)
                and answer.strip()
            ):
                evaluable += 1
                if (
                    record.get("verify_passed") is not True
                    or bool(record.get("verify_errors"))
                ):
                    hallucination_failed += 1

            _, _, record_tokens = _usage_parts(record.get("usage"))
            total_tokens += record_tokens
            raw_elapsed = record.get("elapsed_ms")
            if _is_finite_number(raw_elapsed) and float(raw_elapsed) >= 0:
                elapsed_values.append(float(raw_elapsed))

            case_id = record.get("id")
            judge_record = (
                judge_by_id.get(case_id, {})
                if isinstance(case_id, str)
                else {}
            )
            scores = judge_record.get("scores")
            weighted = _score_value(scores, "weighted_total")
            correctness = _score_value(scores, "correctness")
            completeness = _score_value(scores, "completeness")
            citation = _score_value(scores, "citation")
            # 四项分数齐全才视为有效 Judge；加权和质量双门槛决定是否合格。
            valid = (
                judge_record.get("judge_status") == "ok"
                and weighted is not None
                and correctness is not None
                and completeness is not None
                and citation is not None
            )
            if valid:
                judged_ok += 1
                weighted_sum += weighted
                if (
                    weighted >= QUALITY_PASS_SCORE
                    and correctness >= QUALITY_PASS_CORRECTNESS
                ):
                    pass_count += 1

        breakdown[category] = {
            "total": total,
            "execution_success_rate": (
                round(execution_success / total, 4) if total else 0.0
            ),
            "judge_coverage": (
                round(judged_ok / total, 4) if total else 0.0
            ),
            "average_weighted_total": (
                round(weighted_sum / judged_ok, 2) if judged_ok else None
            ),
            "pass_rate": (
                round(pass_count / total, 4) if total else 0.0
            ),
            "hallucination_rate": (
                round(hallucination_failed / evaluable, 4)
                if evaluable
                else 0.0
            ),
            "average_tokens": (
                round(total_tokens / total, 2) if total else None
            ),
            "average_elapsed_ms": (
                round(sum(elapsed_values) / len(elapsed_values), 2)
                if elapsed_values
                else None
            ),
        }
    return breakdown


def compute_metrics(
    results_data: dict[str, Any],
    judge_data: dict[str, Any],
) -> dict[str, Any]:
    """根据端到端结果与 Judge 结果计算四项核心指标与辅助指标。

    参数
    ----
    results_data:
        端到端结果顶层字典，必须包含 ``results`` 列表。
    judge_data:
        Judge 结果顶层字典，必须包含 ``records`` 列表。

    返回
    ----
    dict[str, Any]
        包含 ``definitions``、``metrics``（quality / latency / token /
        hallucination）、``auxiliary``、``quality_passed_ids``、
        ``quality_failed_ids`` 与 ``verify_failed_ids``。

    异常
    ----
    ValueError
        入参结构非法、条目缺少非空唯一 ``id``、或两份结果的题目 ID 集合
        不一致时抛出。
    """
    if not isinstance(results_data, Mapping):
        raise ValueError("results_data 必须是字典")
    if not isinstance(judge_data, Mapping):
        raise ValueError("judge_data 必须是字典")

    raw_results = results_data.get("results")
    if not isinstance(raw_results, list):
        raise ValueError("results_data 必须包含 results 列表")
    raw_records = judge_data.get("records")
    if not isinstance(raw_records, list):
        raise ValueError("judge_data 必须包含 records 列表")

    # 先校验两端记录 id 唯一且一一对应，避免错配导致整体指标失真。
    result_records: list[dict[str, Any]] = []
    result_by_id: dict[str, dict[str, Any]] = {}
    for index, item in enumerate(raw_results, start=1):
        if not isinstance(item, dict):
            raise ValueError(f"端到端结果第 {index} 条必须是对象")
        case_id = item.get("id")
        if not isinstance(case_id, str) or not case_id.strip():
            raise ValueError(f"端到端结果第 {index} 条缺少非空字符串 id")
        if case_id in result_by_id:
            raise ValueError(f"端到端结果 id 重复：{case_id}")
        result_by_id[case_id] = item
        result_records.append(item)

    judge_by_id: dict[str, dict[str, Any]] = {}
    for index, item in enumerate(raw_records, start=1):
        if not isinstance(item, dict):
            raise ValueError(f"Judge 结果第 {index} 条必须是对象")
        case_id = item.get("id")
        if not isinstance(case_id, str) or not case_id.strip():
            raise ValueError(f"Judge 结果第 {index} 条缺少非空字符串 id")
        if case_id in judge_by_id:
            raise ValueError(f"Judge 结果 id 重复：{case_id}")
        judge_by_id[case_id] = item

    only_in_results = sorted(set(result_by_id) - set(judge_by_id))
    only_in_judge = sorted(set(judge_by_id) - set(result_by_id))
    if only_in_results or only_in_judge:
        raise ValueError(
            "端到端结果与 Judge 结果的题目 id 不一致："
            f"仅结果={only_in_results}；仅 Judge={only_in_judge}"
        )

    ordered_ids = [item["id"] for item in result_records]
    # 四项核心指标分别独立计算：质量看 Judge、延迟看结果耗时、Token 看 usage、幻觉看 verify。
    quality, quality_aux, passed_ids, failed_ids = _metric_quality(
        ordered_ids, judge_by_id
    )
    latency = _metric_latency(result_records)
    token = _metric_token(result_records)
    hallucination, verify_failed_ids = _metric_hallucination(result_records)
    auxiliary = _auxiliary(
        result_records,
        judge_by_id,
        ordered_ids,
        quality_aux,
    )
    auxiliary["by_category"] = _category_breakdown(
        result_records,
        judge_by_id,
    )

    return {
        "definitions": _metric_definitions(),
        "metrics": {
            "quality": quality,
            "latency": latency,
            "token": token,
            "hallucination": hallucination,
        },
        "auxiliary": auxiliary,
        "quality_passed_ids": passed_ids,
        "quality_failed_ids": failed_ids,
        "verify_failed_ids": verify_failed_ids,
    }


# ---------------------------------------------------------------------------
# 基线比较
# ---------------------------------------------------------------------------

def extract_comparable_metrics(
    metrics_result: Mapping[str, Any],
) -> dict[str, float | None]:
    """从指标结果或指标文件中抽取用于基线比较的扁平核心数值。

    参数
    ----
    metrics_result:
        包含 ``metrics`` 字典的指标结果（``compute_metrics`` 返回结构或
        已写出的指标文件内容）。

    返回
    ----
    dict[str, float | None]
        固定键集合：

        - ``quality_average_weighted_total``、``quality_pass_rate``；
        - ``latency_average_ms``、``latency_p50_ms``、``latency_p95_ms``；
        - ``token_total_tokens``、``token_average_tokens``、``token_p95_tokens``；
        - ``hallucination_rate``。

        缺失数值为 None。

    异常
    ----
    ValueError
        ``metrics_result`` 不是映射或缺少 ``metrics`` 字典时抛出。
    """
    if not isinstance(metrics_result, Mapping):
        raise ValueError("metrics_result 必须是字典")
    metrics = metrics_result.get("metrics")
    if not isinstance(metrics, Mapping):
        raise ValueError("metrics_result 缺少 metrics 字典")

    def _get(section: str, key: str) -> float | None:
        block = metrics.get(section)
        if not isinstance(block, Mapping):
            return None
        value = block.get(key)
        if not _is_finite_number(value):
            return None
        return float(value)

    return {
        "quality_average_weighted_total": _get(
            "quality", "average_weighted_total"
        ),
        "quality_pass_rate": _get("quality", "pass_rate"),
        "latency_average_ms": _get("latency", "average_ms"),
        "latency_p50_ms": _get("latency", "p50_ms"),
        "latency_p95_ms": _get("latency", "p95_ms"),
        "token_total_tokens": _get("token", "total_tokens"),
        "token_average_tokens": _get("token", "average_tokens"),
        "token_p95_tokens": _get("token", "p95_tokens"),
        "hallucination_rate": _get("hallucination", "hallucination_rate"),
    }


def compare_with_baseline(
    current_metrics: Mapping[str, Any],
    baseline_metrics: Mapping[str, Any],
) -> dict[str, float | None]:
    """计算当前核心指标相对基线的差值（当前 − 基线）。

    参数
    ----
    current_metrics:
        当前扁平核心指标映射（通常来自 ``extract_comparable_metrics``）。
    baseline_metrics:
        基线扁平核心指标映射。

    返回
    ----
    dict[str, float | None]
        与 ``extract_comparable_metrics`` 相同的键集合；当前或基线缺少
        有效数值时该键为 None；否则为保留 2 位小数的差值。

    异常
    ----
    ValueError
        任一入参不是映射时抛出。
    """
    if not isinstance(current_metrics, Mapping):
        raise ValueError("current_metrics 必须是字典")
    if not isinstance(baseline_metrics, Mapping):
        raise ValueError("baseline_metrics 必须是字典")

    keys = (
        "quality_average_weighted_total",
        "quality_pass_rate",
        "latency_average_ms",
        "latency_p50_ms",
        "latency_p95_ms",
        "token_total_tokens",
        "token_average_tokens",
        "token_p95_tokens",
        "hallucination_rate",
    )
    deltas: dict[str, float | None] = {}
    for key in keys:
        current_value = current_metrics.get(key)
        baseline_value = baseline_metrics.get(key)
        if _is_finite_number(current_value) and _is_finite_number(
            baseline_value
        ):
            deltas[key] = round(
                float(current_value) - float(baseline_value),
                2,
            )
        else:
            deltas[key] = None
    return deltas


# ---------------------------------------------------------------------------
# 命令行入口
# ---------------------------------------------------------------------------

def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """解析指标汇总命令行参数。

    参数
    ----
    argv:
        命令行参数列表（不含程序名）；为 None 时使用 ``sys.argv``。

    返回
    ----
    argparse.Namespace
        包含 ``results``、``judge``、``baseline``、``output`` 四个可选参数，
        未传时均为 None。
    """
    parser = argparse.ArgumentParser(
        description=(
            "ResearchLens 端到端评测指标汇总：质量 / 延迟 / Token / 幻觉率"
        )
    )
    parser.add_argument(
        "--results",
        default=None,
        metavar="PATH",
        help="端到端结果 JSON 路径；默认取 results 目录下最新 e2e_results_v{N}.json",
    )
    parser.add_argument(
        "--judge",
        default=None,
        metavar="PATH",
        help="Judge 结果 JSON 路径；默认取 results 目录下最新 judge_results_v{N}.json",
    )
    parser.add_argument(
        "--baseline",
        default=None,
        metavar="PATH",
        help="显式指定基线指标文件；默认取 results 目录下最新 metrics_v{N}.json",
    )
    parser.add_argument(
        "--output",
        default=None,
        metavar="PATH",
        help=(
            "自定义指标结果 JSON 路径；默认自动写入 "
            "app/eval/e2e/results/metrics_v{N}.json"
        ),
    )
    return parser.parse_args(argv)


def _format_number(value: object, digits: int = 2) -> str:
    """格式化可为 None 的数值，None 显示为 ``-``。"""
    if not _is_finite_number(value):
        return "-"
    return f"{float(value):.{digits}f}"


def _format_percent(value: object) -> str:
    """把 0~1 比例格式化为百分比文本，None 显示为 ``-``。"""
    if not _is_finite_number(value):
        return "-"
    return f"{float(value) * 100:.1f}%"


def _results_label_matches(
    recorded_label: object,
    results_path: Path,
) -> bool:
    """判断 Judge 元数据记录的 results_file 是否指向实际 results 文件。

    参数
    ----
    recorded_label:
        Judge 结果文件 ``results_file`` 字段的原始值。
    results_path:
        本次实际读取的端到端结果文件路径。

    返回
    ----
    bool
        当记录值是字符串且按绝对路径、项目根相对路径、当前目录相对路径或
        兼容旧路径（项目根下 ``app/`` 子目录）解析后与实际文件一致时返回
        True；否则返回 False。
    """
    if not isinstance(recorded_label, str) or not recorded_label.strip():
        return False

    label = recorded_label.strip()
    actual = Path(results_path).resolve()
    raw_label = Path(label)
    candidates: list[Path] = [raw_label]
    if not raw_label.is_absolute():
        candidates.extend(
            [
                PROJECT_ROOT / label,
                Path.cwd() / label,
                # 兼容早期元数据中缺少 app/ 前缀的相对路径（eval/e2e/...）。
                PROJECT_ROOT / "app" / label,
            ]
        )

    for candidate in candidates:
        try:
            if candidate.resolve() == actual:
                return True
        except OSError:
            continue
    return False


def _validate_judge_results_pairing(
    judge_data: Mapping[str, Any],
    results_path: Path,
) -> None:
    """校验 Judge 元数据中的 results_file 与实际结果文件一致。

    参数
    ----
    judge_data:
        已读取的 Judge 结果字典。
    results_path:
        实际端到端结果文件路径。

    异常
    ----
    ValueError
        Judge 记录的非空 ``results_file`` 与实际 results 文件不匹配时抛出。

    说明
    ----
    - 没有 ``results_file`` 字段或字段为空时视为旧版/手写 Judge 结果，兼容
      放行，后续仍由题目 ID 集合一致性校验兜底；
    - 有明确元数据时必须指向同一文件，防止 v6 结果误配 v2 评分。
    """
    recorded = judge_data.get("results_file")
    if recorded is None:
        return
    if isinstance(recorded, str) and not recorded.strip():
        return
    if not _results_label_matches(recorded, results_path):
        raise ValueError(
            "Judge 结果与端到端结果不匹配："
            f"judge.results_file={recorded!r}，"
            f"实际 results={_display_path(results_path)!r}"
        )


def _find_judge_for_results(
    results_path: Path,
) -> tuple[Path, dict[str, Any]]:
    """按 results_file 元数据选择与结果匹配的最新 Judge 结果文件。

    参数
    ----
    results_path:
        本次实际使用的端到端结果文件路径。

    返回
    ----
    tuple[Path, dict[str, Any]]
        匹配到的 Judge 文件路径及其内容；优先选择版本号最大的匹配项。

    异常
    ----
    FileNotFoundError
        没有与结果文件匹配的 Judge 文件时抛出，并提示显式使用 ``--judge``。

    说明
    ----
    从最新 Judge 文件向前扫描：带 ``results_file`` 的优先按路径匹配；
    缺少元数据的旧版 Judge 文件作为兜底候选（仍由题目 ID 校验兜底）。
    """
    fallback: tuple[Path, dict[str, Any]] | None = None
    judge_files = versioned_paths(
        RESULTS_DIR,
        JUDGE_PREFIX,
        RESULT_SUFFIX,
    )
    for _, judge_path in reversed(judge_files):
        judge_data = load_judge_results(judge_path)
        recorded = judge_data.get("results_file")
        if isinstance(recorded, str) and recorded.strip():
            if _results_label_matches(recorded, results_path):
                return judge_path, judge_data
        elif fallback is None:
            fallback = (judge_path, judge_data)

    if fallback is not None:
        return fallback
    raise FileNotFoundError(
        f"未找到与 {_display_path(results_path)} 匹配的 Judge 结果文件，"
        "请通过 --judge 显式指定"
    )


def main(argv: Sequence[str] | None = None) -> int:
    """指标汇总命令行入口：读取结果与 Judge、计算四项指标、写版本化结果。

    参数
    ----
    argv:
        命令行参数列表；为 None 时使用 ``sys.argv``。

    返回
    ----
    int
        计算并写出成功后返回 0。

    异常
    ----
    FileNotFoundError
        未显式指定且默认目录下没有端到端结果或 Judge 结果文件时抛出。
    FileExistsError
        显式 ``--output`` 目标文件已存在时抛出。
    ValueError
        输入结构非法、Judge 的 ``results_file`` 与实际结果不匹配、结果与
        Judge 题目 ID 不一致或基线文件非法时抛出。
    """
    args = parse_args(argv)

    results_path = (
        Path(args.results)
        if args.results
        else get_latest_results_path()
    )
    if results_path is None:
        raise FileNotFoundError(
            f"未找到端到端结果文件：{RESULTS_DIR / (E2E_PREFIX + '*')}"
        )

    if args.judge:
        judge_path = Path(args.judge)
        judge_data = load_judge_results(judge_path)
        _validate_judge_results_pairing(judge_data, results_path)
    else:
        judge_path, judge_data = _find_judge_for_results(results_path)

    if args.output:
        output_path = Path(args.output)
        if output_path.exists():
            raise FileExistsError(
                f"指标结果文件已存在，拒绝覆盖：{output_path}"
            )
    else:
        output_path = get_next_metrics_path()

    results_data = load_e2e_results(results_path)
    computed = compute_metrics(results_data, judge_data)

    current_flat = extract_comparable_metrics(computed)
    baseline_path = (
        Path(args.baseline)
        if args.baseline
        else get_latest_metrics_path()
    )

    if baseline_path is not None:
        baseline_data = load_metrics(baseline_path)
        baseline_flat = extract_comparable_metrics(baseline_data)
        baseline_source = _display_path(baseline_path)
        baseline_block = {
            "is_baseline": False,
            "source": baseline_source,
            "metrics": baseline_flat,
        }
        comparison: dict[str, Any] | None = {
            "baseline_source": baseline_source,
            "deltas": compare_with_baseline(current_flat, baseline_flat),
        }
    else:
        baseline_block = {
            "is_baseline": True,
            "source": "self",
            "metrics": current_flat,
        }
        comparison = None

    metrics_result = {
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "results_file": _display_path(results_path),
        "judge_results_file": _display_path(judge_path),
        "definitions": computed["definitions"],
        "metrics": computed["metrics"],
        "auxiliary": computed["auxiliary"],
        "quality_passed_ids": computed["quality_passed_ids"],
        "quality_failed_ids": computed["quality_failed_ids"],
        "verify_failed_ids": computed["verify_failed_ids"],
        "baseline": baseline_block,
        "comparison_to_baseline": comparison,
    }

    saved_path = write_metrics(metrics_result, output_path)

    metrics = metrics_result["metrics"]
    quality = metrics["quality"]
    latency = metrics["latency"]
    token = metrics["token"]
    hallucination = metrics["hallucination"]

    print(f"指标计算完成：{quality['total']} 题")
    print(
        "质量：平均加权总分 "
        f"{_format_number(quality['average_weighted_total'])} / 100，"
        f"合格率 {_format_percent(quality['pass_rate'])}"
        f"（{quality['pass_count']}/{quality['total']}）"
    )
    print(
        "延迟：平均 "
        f"{_format_number(latency['average_ms'])}ms，"
        f"P50 {_format_number(latency['p50_ms'])}ms，"
        f"P95 {_format_number(latency['p95_ms'])}ms"
    )
    print(
        f"Token：总计 {token['total_tokens']}，"
        f"每题平均 {_format_number(token['average_tokens'])}"
        f"（prompt {token['total_prompt_tokens']} / "
        f"completion {token['total_completion_tokens']}）"
    )
    print(
        f"幻觉率：{_format_percent(hallucination['hallucination_rate'])}"
        f"（{hallucination['hallucination_count']}/"
        f"{hallucination['evaluable_count']}）"
    )
    if comparison is not None:
        deltas = comparison["deltas"]
        print(
            f"基线对比：{comparison['baseline_source']}；"
            f"Δ质量均分={_format_number(deltas.get('quality_average_weighted_total'))}，"
            f"Δ合格率={_format_ratio_delta(deltas.get('quality_pass_rate'))}，"
            f"ΔP95延迟={_format_number(deltas.get('latency_p95_ms'))}ms，"
            f"Δ平均Token={_format_number(deltas.get('token_average_tokens'))}，"
            f"Δ幻觉率={_format_ratio_delta(deltas.get('hallucination_rate'))}"
        )
    else:
        print("基线：本次结果作为首个基线（source=self）")
    print(f"结果已写入：{saved_path}")
    return 0


def _format_ratio_delta(value: object) -> str:
    """格式化比例型 delta 为百分点文本（例如 +0.05 → +5.0pp）。"""
    if not _is_finite_number(value):
        return "-"
    return f"{float(value) * 100:+.1f}pp"


if __name__ == "__main__":
    raise SystemExit(main())
