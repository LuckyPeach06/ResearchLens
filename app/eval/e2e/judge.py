"""端到端评测 LLM Judge：按正确性、完整性和引用三个维度给答案打分。

模块职责：
    1. 读取 20 题金标集与一次端到端评测结果文件（默认取版本号最大的
       ``e2e_results_v{N}.json``）；
    2. 对每道题构造 Judge Prompt，调用 LLM 输出三维 0-5 整数分与理由；
    3. 用确定性代码检查引用标记与金标参考引用重叠情况，触发引用硬门槛；
    4. 按正确性 50%、完整性 30%、引用 20% 计算 0-100 加权总分；
    5. 把逐题记录与汇总写入版本化文件 ``judge_results_v{N}.json``。

评分与可复现口径：
    - 三维量规与锚点固定写在 ``app.eval.e2e.judge_prompt.JUDGE_V1`` 中；
    - Judge 只读取题目、金标参考、待评答案、结果引用和自动引用检查信息，
      不读取端到端链路内部诊断字段（如 verify_passed、intent、retry_count、
      known_gap、notes 等），避免链路信号影响评分；
    - 默认使用 ``app.llm.invoke_llm``（``.env`` 中的模型，默认温度 0）；
      结果记录 prompt 版本、实际模型、token 用量与原始响应，便于复核；
    - 单题 LLM 异常或响应非法不会中断批量流程，按题记录 ``judge_status="error"``；
      端到端执行失败或答案缺失的题不调用 LLM，记录 ``judge_status="skipped"``。
"""

from __future__ import annotations

import argparse
import json
import math
import re
import time
from collections.abc import Callable, Mapping, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from app.agent.nodes.verify_citations import _extract_citation_indices
from app.eval.e2e.judge_prompt import JUDGE_V1
from app.eval.e2e.runner import load_gold_set, select_cases
from app.llm import DEFAULT_TEMPERATURE, invoke_llm


EVAL_DIR = Path(__file__).resolve().parent
GOLD_SET_PATH = EVAL_DIR / "gold_set.json"
RESULTS_DIR = EVAL_DIR / "results"

# 端到端结果与 Judge 结果共用 results 目录，用不同前缀区分版本序列。
E2E_PREFIX = "e2e_results_v"
JUDGE_PREFIX = "judge_results_v"
RESULT_SUFFIX = ".json"

# 项目根目录（app/eval/e2e/judge.py 向上 4 层为仓库根），用于把仓库内路径
# 展示成相对路径写入结果元数据。
PROJECT_ROOT = Path(__file__).resolve().parents[3]

# 默认金标集展示路径。
DEFAULT_GOLD_SET_LABEL = "app/eval/e2e/gold_set.json"

# 评分维度、满分与权重：加权总分 = Σ(维度分 × 权重) / 5 × 100。
DIMENSIONS = ("correctness", "completeness", "citation")
SCORE_MAX = 5
SCORE_WEIGHTS: dict[str, float] = {
    "correctness": 0.5,
    "completeness": 0.3,
    "citation": 0.2,
}
TOTAL_SCALE = 100

__all__ = [
    "DIMENSIONS",
    "DEFAULT_GOLD_SET_LABEL",
    "E2E_PREFIX",
    "EVAL_DIR",
    "GOLD_SET_PATH",
    "JUDGE_PREFIX",
    "JUDGE_V1",
    "RESULTS_DIR",
    "RESULT_SUFFIX",
    "SCORE_MAX",
    "SCORE_WEIGHTS",
    "TOTAL_SCALE",
    "build_citation_check",
    "compute_weighted_total",
    "get_latest_results_path",
    "get_next_judge_path",
    "judge_all",
    "judge_case",
    "load_e2e_results",
    "main",
    "parse_args",
    "parse_judge_response",
    "summarize_judgments",
    "write_judge_results",
]


# ---------------------------------------------------------------------------
# 路径、读取与写入
# ---------------------------------------------------------------------------

def _display_path(path: Path) -> str:
    """把路径规范化为便于写入元数据的展示字符串。

    参数
    ----
    path:
        文件路径。

    返回
    ----
    str
        位于项目根目录内时返回 POSIX 风格相对路径（例如
        ``app/eval/e2e/gold_set.json``）；项目外路径返回原字符串。

    说明
    ----
    只用于结果元数据展示，不参与文件定位。
    """
    resolved = Path(path).resolve()
    try:
        return resolved.relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        return str(path)


def load_e2e_results(path: Path) -> dict[str, Any]:
    """读取并做最小校验后返回一次端到端评测结果文件内容。

    参数
    ----
    path:
        ``e2e_results_v{N}.json`` 路径。

    返回
    ----
    dict[str, Any]
        顶层结果字典，包含 ``results`` 列表等字段。

    异常
    ----
    OSError
        文件不存在或读取失败时透传。
    ValueError
        JSON 顶层不是对象、``results`` 不是列表、结果条目不是对象、
        缺少非空字符串 ``id`` 或 ``id`` 重复时抛出。

    说明
    ----
    只校验 Judge 配对所需的最小结构；待评答案、引用等字段在 ``judge_case``
    中按缺失或非法值做安全跳过处理。
    """
    resolved_path = Path(path)
    data = json.loads(resolved_path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"端到端结果顶层必须是对象：{resolved_path}")

    results = data.get("results")
    if not isinstance(results, list):
        raise ValueError(f"端到端结果 results 必须是列表：{resolved_path}")

    seen_ids: set[str] = set()
    for index, item in enumerate(results, start=1):
        if not isinstance(item, dict):
            raise ValueError(
                f"端到端结果第 {index} 条必须是对象：{resolved_path}"
            )
        case_id = item.get("id")
        if not isinstance(case_id, str) or not case_id.strip():
            raise ValueError(
                f"端到端结果第 {index} 条缺少非空字符串 id：{resolved_path}"
            )
        if case_id in seen_ids:
            raise ValueError(f"端到端结果 id 重复：{case_id}")
        seen_ids.add(case_id)

    return data


def get_latest_results_path() -> Path:
    """返回 ``RESULTS_DIR`` 下版本号最大的端到端结果文件路径。

    返回
    ----
    Path
        ``e2e_results_v{N}.json`` 中 N 最大的文件路径。

    异常
    ----
    FileNotFoundError
        目录不存在或没有任何 ``e2e_results_v{N}.json`` 文件时抛出。

    说明
    ----
    只扫描，不修改任何文件；版本号按数字比较，避免 ``v10`` 被字符串排序
    误排在 ``v2`` 之前。
    """
    pattern = re.compile(
        rf"^{re.escape(E2E_PREFIX)}(\d+){re.escape(RESULT_SUFFIX)}$"
    )
    best_path: Path | None = None
    best_version = -1
    if RESULTS_DIR.exists():
        for existing_path in RESULTS_DIR.glob(f"{E2E_PREFIX}*{RESULT_SUFFIX}"):
            match = pattern.match(existing_path.name)
            if not match:
                continue
            version = int(match.group(1))
            if version > best_version:
                best_version = version
                best_path = existing_path

    if best_path is None:
        raise FileNotFoundError(
            f"未找到端到端结果文件：{RESULTS_DIR / (E2E_PREFIX + '*')}"
        )
    return best_path


def get_next_judge_path() -> Path:
    """返回下一个可用的版本化 Judge 结果文件路径。

    返回
    ----
    Path
        扫描 ``RESULTS_DIR`` 下已有的 ``judge_results_v{N}.json``，取最大版本
        号加 1；目录不存在或没有历史文件时返回 ``judge_results_v1.json``。

    说明
    ----
    只计算路径，不创建目录、不写文件、不修改已有结果。
    """
    pattern = re.compile(
        rf"^{re.escape(JUDGE_PREFIX)}(\d+){re.escape(RESULT_SUFFIX)}$"
    )
    max_version = 0
    if RESULTS_DIR.exists():
        for existing_path in RESULTS_DIR.glob(
            f"{JUDGE_PREFIX}*{RESULT_SUFFIX}"
        ):
            match = pattern.match(existing_path.name)
            if match:
                max_version = max(max_version, int(match.group(1)))

    return RESULTS_DIR / f"{JUDGE_PREFIX}{max_version + 1}{RESULT_SUFFIX}"


def write_judge_results(
    judge_result: dict[str, Any],
    path: Path | None = None,
) -> Path:
    """把 Judge 评测结果写入新的 JSON 文件，不覆盖已有文件。

    参数
    ----
    judge_result:
        ``judge_all`` 返回的结果字典；必须可被 JSON 序列化。
    path:
        可选输出路径；为 None 时自动生成下一个版本文件
        ``judge_results_v{N}.json``。显式路径已存在时拒绝覆盖。

    返回
    ----
    Path
        实际写入的结果文件路径。

    异常
    ----
    ValueError
        ``judge_result`` 不是字典，或无法序列化为 JSON 时抛出。
    FileExistsError
        目标文件已存在（含并发创建场景）时抛出。
    OSError
        目录创建或写入失败时抛出。

    说明
    ----
    先序列化 JSON 再打开文件，避免序列化失败留下空文件；使用独占创建模式
    ``"x"``，确保不会覆盖历史版本。
    """
    if not isinstance(judge_result, dict):
        raise ValueError("judge_result 必须是字典")

    if path is None:
        result_path = get_next_judge_path()
    else:
        result_path = Path(path)
        if result_path.exists():
            raise FileExistsError(
                f"Judge 结果文件已存在，拒绝覆盖：{result_path}"
            )

    payload = json.dumps(judge_result, ensure_ascii=False, indent=2) + "\n"
    result_path.parent.mkdir(parents=True, exist_ok=True)

    try:
        with result_path.open("x", encoding="utf-8") as handle:
            handle.write(payload)
    except FileExistsError as exc:
        raise FileExistsError(
            f"Judge 结果文件已存在，拒绝覆盖：{result_path}"
        ) from exc

    return result_path


# ---------------------------------------------------------------------------
# 确定性引用检查与加权分
# ---------------------------------------------------------------------------

def _normalize_citation_key(item: object) -> tuple[str, int] | None:
    """把引用记录规范化为可比较的 ``(doc_id, page)`` 键。

    参数
    ----
    item:
        引用记录，通常为包含 ``doc_id`` 和 ``page`` 的字典。

    返回
    ----
    tuple[str, int] | None
        ``(doc_id 字符串, page 整数)``；非映射、任一字段缺失、page 为 bool
        或无法转换为整数时返回 None。
    """
    if not isinstance(item, Mapping):
        return None
    doc_id = item.get("doc_id")
    page = item.get("page")
    if doc_id is None or page is None:
        return None
    if isinstance(page, bool):
        return None
    try:
        page_int = int(page)
    except (TypeError, ValueError):
        return None
    return str(doc_id), page_int


def _normalize_citation_keys(items: object) -> set[tuple[str, int]]:
    """把引用列表规范化为 ``(doc_id, page)`` 集合。"""
    if not isinstance(items, (list, tuple)):
        return set()
    keys: set[tuple[str, int]] = set()
    for item in items:
        key = _normalize_citation_key(item)
        if key is not None:
            keys.add(key)
    return keys


def build_citation_check(
    gold_case: dict[str, Any],
    result_record: dict[str, Any],
) -> dict[str, Any]:
    """根据答案引用标记与金标/结果引用计算确定性引用检查结果。

    参数
    ----
    gold_case:
        单条金标题目；使用 ``citation_required`` 与 ``reference_citations``。
    result_record:
        单题端到端结果；使用 ``answer`` 与 ``citations``。

    返回
    ----
    dict[str, Any]
        包含：

        - ``citation_required``：金标是否强制要求引用；
        - ``answer_marker_indices``：答案中提取到的 ``[n]`` 引用编号列表；
        - ``out_of_range_indices``：超出结果 citations 范围的引用编号；
        - ``valid_marker_present``：是否存在至少一个范围有效的引用标记；
        - ``reference_overlap``：结果 citations 与金标 reference_citations 的
          交集列表（``{"doc_id": ..., "page": ...}``，按 doc_id/page 排序）；
        - ``reference_overlap_count``：交集数量；
        - ``result_citation_count``：结果 citations 列表长度；
        - ``hard_zero``：是否触发引用硬门槛；
        - ``hard_zero_reason``：硬门槛原因（未触发为空字符串）。

    异常
    ----
    ValueError
        ``gold_case`` 或 ``result_record`` 不是字典时抛出。

    说明
    ----
    当且仅当 ``citation_required=True`` 且（缺少有效范围内引用标记或结果
    citations 与金标 reference_citations 无交集）时触发硬门槛；触发后
    ``judge_case`` 会把最终引用分强制为 0。
    """
    if not isinstance(gold_case, dict):
        raise ValueError("gold_case 必须是字典")
    if not isinstance(result_record, dict):
        raise ValueError("result_record 必须是字典")

    answer = result_record.get("answer")
    answer_text = answer if isinstance(answer, str) else ""
    markers = _extract_citation_indices(answer_text)

    raw_result_citations = result_record.get("citations")
    result_citations = (
        raw_result_citations
        if isinstance(raw_result_citations, (list, tuple))
        else []
    )
    result_citation_count = len(result_citations)
    result_keys = _normalize_citation_keys(result_citations)

    reference_keys = _normalize_citation_keys(
        gold_case.get("reference_citations")
    )
    overlap_keys = sorted(result_keys & reference_keys)
    overlap = [
        {"doc_id": doc_id, "page": page}
        for doc_id, page in overlap_keys
    ]

    out_of_range = [
        index
        for index in markers
        if index < 1 or index > result_citation_count
    ]
    valid_marker_present = any(
        1 <= index <= result_citation_count for index in markers
    )
    citation_required = bool(gold_case.get("citation_required"))

    hard_zero = citation_required and (
        not valid_marker_present or len(overlap_keys) == 0
    )
    hard_zero_reason = ""
    if hard_zero:
        reasons: list[str] = []
        if not valid_marker_present:
            reasons.append("答案缺少有效的 [n] 引用标记")
        if len(overlap_keys) == 0:
            reasons.append("结果 citations 与金标 reference_citations 无交集")
        hard_zero_reason = "；".join(reasons)

    return {
        "citation_required": citation_required,
        "answer_marker_indices": markers,
        "out_of_range_indices": out_of_range,
        "valid_marker_present": valid_marker_present,
        "reference_overlap": overlap,
        "reference_overlap_count": len(overlap_keys),
        "result_citation_count": result_citation_count,
        "hard_zero": hard_zero,
        "hard_zero_reason": hard_zero_reason,
    }


def compute_weighted_total(scores: Mapping[str, Any]) -> float:
    """按权重把三维 0-5 分数换算为 0-100 加权总分。

    参数
    ----
    scores:
        包含 ``correctness``、``completeness``、``citation`` 的字典；
        三个维度值必须是非 bool 的整数且在 0-5 之间，其他额外字段忽略。

    返回
    ----
    float
        ``round((correctness*0.5 + completeness*0.3 + citation*0.2) / 5 * 100, 2)``。

    异常
    ----
    ValueError
        scores 不是映射、缺少维度或任一维度不是 0-5 整数时抛出。
    """
    if not isinstance(scores, Mapping):
        raise ValueError("scores 必须是字典或映射")

    weighted = 0.0
    for dimension in DIMENSIONS:
        value = scores.get(dimension)
        if isinstance(value, bool) or not isinstance(value, int):
            raise ValueError(
                f"{dimension} 分数必须是 0-{SCORE_MAX} 的整数"
            )
        if value < 0 or value > SCORE_MAX:
            raise ValueError(
                f"{dimension} 分数必须是 0-{SCORE_MAX} 的整数，实际为 {value}"
            )
        weighted += float(value) * SCORE_WEIGHTS[dimension]

    return round(weighted / SCORE_MAX * TOTAL_SCALE, 2)


# ---------------------------------------------------------------------------
# Judge 响应解析
# ---------------------------------------------------------------------------

def parse_judge_response(text: str) -> dict[str, dict[str, Any]]:
    """解析并校验 LLM Judge 返回的 JSON 评分文本。

    参数
    ----
    text:
        LLM 原始响应文本；允许纯 JSON 或被 ```json 代码块包裹。

    返回
    ----
    dict[str, dict[str, Any]]
        按 ``DIMENSIONS`` 顺序包含 ``{"score": 整数, "reason": 字符串}`` 的
        字典；reason 会去除首尾空白。

    异常
    ----
    ValueError
        响应为空、不是合法 JSON 对象、缺少维度、score 非法或 reason 为空时抛出。
    """
    if not isinstance(text, str) or not text.strip():
        raise ValueError("Judge 响应为空")

    cleaned = text.strip()
    fenced = re.search(
        r"```(?:json)?\s*(.*?)\s*```",
        cleaned,
        flags=re.IGNORECASE | re.DOTALL,
    )
    if fenced is not None:
        cleaned = fenced.group(1).strip()

    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start == -1 or end == -1 or end <= start:
        raise ValueError("Judge 响应不是 JSON 对象")
    cleaned = cleaned[start:end + 1]

    try:
        data = json.loads(cleaned)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Judge 响应 JSON 解析失败：{exc}") from exc

    if not isinstance(data, dict):
        raise ValueError("Judge 响应顶层必须是 JSON 对象")

    parsed: dict[str, dict[str, Any]] = {}
    for dimension in DIMENSIONS:
        entry = data.get(dimension)
        if not isinstance(entry, dict):
            raise ValueError(f"Judge 响应缺少维度：{dimension}")

        score = entry.get("score")
        if isinstance(score, bool) or not isinstance(score, int):
            raise ValueError(
                f"{dimension}.score 必须是 0-{SCORE_MAX} 的整数"
            )
        if score < 0 or score > SCORE_MAX:
            raise ValueError(
                f"{dimension}.score 必须在 0-{SCORE_MAX} 之间，实际为 {score}"
            )

        reason = entry.get("reason")
        if not isinstance(reason, str) or not reason.strip():
            raise ValueError(f"{dimension}.reason 必须是非空字符串")

        parsed[dimension] = {"score": score, "reason": reason.strip()}

    return parsed


# ---------------------------------------------------------------------------
# 单题 Judge 与批量执行
# ---------------------------------------------------------------------------

def _case_text(
    gold_case: Mapping[str, Any],
    result_record: Mapping[str, Any],
    key: str,
) -> str:
    """优先从金标题目、再从结果记录读取文本字段，缺失返回空字符串。"""
    value = gold_case.get(key)
    if not isinstance(value, str) or not value:
        value = result_record.get(key)
    return value if isinstance(value, str) else ""


def _json_text(value: object) -> str:
    """把列表/字典等变量序列化为 Prompt 中可读的 JSON 文本。"""
    return json.dumps(value, ensure_ascii=False, indent=2)


def _render_judge_prompt(
    gold_case: Mapping[str, Any],
    result_record: Mapping[str, Any],
    citation_check: Mapping[str, Any],
) -> str:
    """根据金标题目、结果记录与引用检查构造 Judge Prompt。"""
    answer = result_record.get("answer")
    answer_text = answer if isinstance(answer, str) else ""
    result_citations = result_record.get("citations")
    if not isinstance(result_citations, (list, tuple)):
        result_citations = []

    return JUDGE_V1.render(
        question=_case_text(gold_case, result_record, "question"),
        category=_case_text(gold_case, result_record, "category") or "未分类",
        difficulty=gold_case.get("difficulty") or "未知",
        reference_answer=gold_case.get("reference_answer") or "",
        key_points=_json_text(gold_case.get("key_points") or []),
        expected_numbers=_json_text(gold_case.get("expected_numbers") or []),
        expected_codes=_json_text(gold_case.get("expected_codes") or []),
        reference_citations=_json_text(
            gold_case.get("reference_citations") or []
        ),
        citation_required="true"
        if gold_case.get("citation_required")
        else "false",
        answer=answer_text,
        result_citations=_json_text(list(result_citations)),
        citation_check=_json_text(dict(citation_check)),
    )


def _extract_response_parts(
    response: Any,
) -> tuple[str, str, dict[str, Any]]:
    """从 LLM 响应对象/字典中提取原始文本、模型名和 usage。

    参数
    ----
    response:
        ``app.llm.LLMResponse`` 或具有相同字段的对象/字典。

    返回
    ----
    tuple[str, str, dict[str, Any]]
        ``(raw_content, model, usage)``；非法字段按空字符串/空字典兜底。
    """
    if isinstance(response, Mapping):
        raw_content = response.get("content", "")
        model = response.get("model", "")
        usage = response.get("usage")
    else:
        raw_content = getattr(response, "content", "")
        model = getattr(response, "model", "")
        usage = getattr(response, "usage", None)

    if raw_content is None:
        content_text = ""
    elif isinstance(raw_content, str):
        content_text = raw_content
    else:
        content_text = str(raw_content)

    if model is None:
        model_text = ""
    elif isinstance(model, str):
        model_text = model
    else:
        model_text = str(model)

    usage_dict = dict(usage) if isinstance(usage, Mapping) else {}
    return content_text, model_text, usage_dict


def _build_base_record(
    gold_case: Mapping[str, Any],
    result_record: Mapping[str, Any],
    citation_check: Mapping[str, Any],
) -> dict[str, Any]:
    """构造单题记录的公共字段（id、类别、问题与引用检查）。"""
    case_id = gold_case.get("id")
    if not isinstance(case_id, str) or not case_id:
        case_id = result_record.get("id")
    return {
        "id": case_id if isinstance(case_id, str) else "",
        "category": _case_text(gold_case, result_record, "category"),
        "question": _case_text(gold_case, result_record, "question"),
        "judge_status": "error",
        "error": None,
        "scores": None,
        "reasons": None,
        "citation_check": dict(citation_check),
        "model": "",
        "usage": {},
        "elapsed_ms": 0.0,
        "raw_response": "",
    }


def _skip_reason(result_record: Mapping[str, Any]) -> str:
    """判断端到端结果是否需要跳过 Judge 并返回原因；无需跳过返回空串。"""
    status = result_record.get("status")
    if status != "ok":
        raw_error = result_record.get("error")
        if isinstance(raw_error, str) and raw_error.strip():
            return (
                f"端到端执行状态不是 ok（status={status!r}）："
                f"{raw_error.strip()}"
            )
        return f"端到端执行状态不是 ok（status={status!r}）"

    answer = result_record.get("answer")
    if not isinstance(answer, str) or not answer.strip():
        return "待评答案缺失或为空"
    return ""


def judge_case(
    gold_case: dict[str, Any],
    result_record: dict[str, Any],
    *,
    llm_caller: Callable[[str], Any] | None = None,
) -> dict[str, Any]:
    """对单道题调用 LLM Judge 并按引用硬门槛计算最终评分记录。

    参数
    ----
    gold_case:
        单条金标题目。
    result_record:
        单题端到端结果；缺失时可由调用方传入 ``{}`` 或 status 非 ok 的记录。
    llm_caller:
        可选的 LLM 调用函数，接收 Prompt 字符串并返回
        ``app.llm.LLMResponse`` 或兼容对象；为 None 时使用
        ``app.llm.invoke_llm``。测试用假函数可离线验证。

    返回
    ----
    dict[str, Any]
        单题 Judge 记录，包含 ``id / category / question / judge_status /
        error / scores / reasons / citation_check / model / usage /
        elapsed_ms / raw_response``。

    异常
    ----
    ValueError
        ``gold_case`` 或 ``result_record`` 不是字典时抛出。

    说明
    ----
    - 端到端执行失败或答案缺失时不调用 LLM，记录 ``judge_status="skipped"``；
    - LLM 调用异常或响应非法不向上抛，记录 ``judge_status="error"``；
    - ``citation_check.hard_zero=True`` 时，最终引用分强制为 0，LLM 原始引用
      分保存在 ``citation_check["llm_citation_score"]``，最终理由前追加
      ``[代码硬门槛]`` 说明；
    - 成功记录包含加权总分 ``scores["weighted_total"]``（0-100）。
    """
    if not isinstance(gold_case, dict):
        raise ValueError("gold_case 必须是字典")
    if not isinstance(result_record, dict):
        raise ValueError("result_record 必须是字典")

    citation_check = build_citation_check(gold_case, result_record)
    base = _build_base_record(gold_case, result_record, citation_check)

    skip_reason = _skip_reason(result_record)
    if skip_reason:
        base.update(
            {
                "judge_status": "skipped",
                "error": skip_reason,
            }
        )
        return base

    prompt = _render_judge_prompt(gold_case, result_record, citation_check)
    caller = llm_caller if llm_caller is not None else invoke_llm

    started = time.perf_counter()
    try:
        response = caller(prompt)
    except Exception as exc:
        elapsed_ms = round((time.perf_counter() - started) * 1000.0, 3)
        message = str(exc).strip()
        error_text = (
            f"{type(exc).__name__}: {message}"
            if message
            else type(exc).__name__
        )
        base.update(
            {
                "judge_status": "error",
                "error": error_text,
                "elapsed_ms": elapsed_ms,
            }
        )
        return base

    elapsed_ms = round((time.perf_counter() - started) * 1000.0, 3)
    raw_response, model, usage = _extract_response_parts(response)

    try:
        parsed = parse_judge_response(raw_response)
    except ValueError as exc:
        base.update(
            {
                "judge_status": "error",
                "error": f"Judge 响应解析失败：{exc}",
                "model": model,
                "usage": usage,
                "elapsed_ms": elapsed_ms,
                "raw_response": raw_response,
            }
        )
        return base

    scores: dict[str, Any] = {
        dimension: parsed[dimension]["score"]
        for dimension in DIMENSIONS
    }
    reasons: dict[str, Any] = {
        dimension: parsed[dimension]["reason"]
        for dimension in DIMENSIONS
    }

    citation_check["llm_citation_score"] = scores["citation"]
    if citation_check["hard_zero"]:
        scores["citation"] = 0
        reasons["citation"] = (
            f"[代码硬门槛] {citation_check['hard_zero_reason']}。"
            f"{reasons['citation']}"
        )

    scores["weighted_total"] = compute_weighted_total(scores)

    base.update(
        {
            "judge_status": "ok",
            "error": None,
            "scores": scores,
            "reasons": reasons,
            "citation_check": citation_check,
            "model": model,
            "usage": usage,
            "elapsed_ms": elapsed_ms,
            "raw_response": raw_response,
        }
    )
    return base


def judge_all(
    gold_cases: list[dict[str, Any]],
    e2e_result: dict[str, Any],
    *,
    gold_set_label: str = DEFAULT_GOLD_SET_LABEL,
    results_label: str = "",
    llm_caller: Callable[[str], Any] | None = None,
    progress: Callable[[dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    """按金标顺序批量执行 Judge 并返回可落盘的结果结构。

    参数
    ----
    gold_cases:
        已选中的金标题目列表。
    e2e_result:
        ``load_e2e_results`` 返回的端到端结果字典，必须包含 ``results`` 列表。
    gold_set_label:
        结果元数据中记录的金标集路径。
    results_label:
        结果元数据中记录的端到端结果文件路径。
    llm_caller:
        可选 LLM 调用函数，透传给 ``judge_case``；为 None 时使用真实 LLM。
    progress:
        可选单题完成回调，每完成一题调用一次；CLI 用它实时打印进度。

    返回
    ----
    dict[str, Any]
        顶层结构：``gold_set``、``results_file``、``created_at``、
        ``judge``（prompt 版本、temperature、rubric 权重等元数据）、
        ``summary`` 与 ``records``。

    异常
    ----
    ValueError
        ``gold_cases`` 不是列表，或 ``e2e_result`` 不是包含 ``results`` 列表的
        字典时抛出。
    Exception
        仅可能由 ``progress`` 回调自身抛出；单题 LLM/解析异常已在
        ``judge_case`` 内捕获。

    说明
    ----
    - 按 ``gold_cases`` 顺序执行；结果文件中按 ``id`` 匹配，缺失的题目记录为
      ``judge_status="skipped"`` 并说明原因；
    - 单题失败不中断后续题目，每个记录都带引用自动检查信息。
    """
    if not isinstance(gold_cases, list):
        raise ValueError("gold_cases 必须是列表")
    if not isinstance(e2e_result, Mapping):
        raise ValueError("e2e_result 必须是字典")
    raw_results = e2e_result.get("results")
    if not isinstance(raw_results, list):
        raise ValueError("e2e_result 必须包含 results 列表")

    results_by_id: dict[str, dict[str, Any]] = {}
    for item in raw_results:
        if isinstance(item, dict) and isinstance(item.get("id"), str):
            results_by_id[item["id"]] = item

    records: list[dict[str, Any]] = []
    for gold_case in gold_cases:
        if not isinstance(gold_case, dict):
            continue
        case_id = gold_case.get("id")
        result_record = (
            results_by_id.get(case_id)
            if isinstance(case_id, str)
            else None
        )
        if result_record is None:
            missing_record = {
                "id": case_id if isinstance(case_id, str) else "",
                "status": "missing",
                "answer": "",
            }
            citation_check = build_citation_check(gold_case, missing_record)
            base = _build_base_record(
                gold_case,
                missing_record,
                citation_check,
            )
            base.update(
                {
                    "judge_status": "skipped",
                    "error": "结果文件中缺少该题结果",
                }
            )
            record = base
        else:
            record = judge_case(
                gold_case,
                result_record,
                llm_caller=llm_caller,
            )
        records.append(record)
        if progress is not None:
            progress(record)

    return {
        "gold_set": gold_set_label,
        "results_file": results_label,
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "judge": {
            "prompt_name": JUDGE_V1.name,
            "prompt_version": JUDGE_V1.version,
            "temperature": DEFAULT_TEMPERATURE,
            "rubric": {
                "dimensions": list(DIMENSIONS),
                "weights": dict(SCORE_WEIGHTS),
                "max_score": SCORE_MAX,
                "total_scale": TOTAL_SCALE,
            },
        },
        "summary": summarize_judgments(records),
        "records": records,
    }


# ---------------------------------------------------------------------------
# 汇总
# ---------------------------------------------------------------------------

def _non_negative_int(value: object) -> int:
    """把 usage 字段规范化为非负整数，非法值返回 0。"""
    if isinstance(value, bool) or not isinstance(value, int):
        return 0
    return value if value >= 0 else 0


def _usage_total(usage: object) -> int:
    """计算单条记录 token 总量：优先 total_tokens，缺失时用 prompt+completion。"""
    if not isinstance(usage, Mapping):
        return 0
    total_tokens = _non_negative_int(usage.get("total_tokens"))
    prompt_tokens = _non_negative_int(usage.get("prompt_tokens"))
    completion_tokens = _non_negative_int(usage.get("completion_tokens"))
    if total_tokens == 0 and (prompt_tokens or completion_tokens):
        return prompt_tokens + completion_tokens
    return total_tokens


def summarize_judgments(records: list[dict[str, Any]]) -> dict[str, Any]:
    """汇总 Judge 记录的数量、均分、token 与耗时。

    参数
    ----
    records:
        ``judge_case`` / ``judge_all`` 返回的单题记录列表。

    返回
    ----
    dict[str, Any]
        包含：

        - ``total`` / ``judged`` / ``skipped`` / ``failed``：总题数、成功数、
          跳过数、失败数（failed = total - judged - skipped）；
        - ``average_scores``：``judge_status="ok"`` 记录的正确性/完整性/引用/
          加权总分均值（保留 2 位小数），无有效记录时各值为 None；
        - ``total_tokens``：所有记录 usage 的 token 总量；
        - ``total_elapsed_ms``：所有记录耗时之和（毫秒，3 位小数）。

    异常
    ----
    ValueError
        ``records`` 不是列表时抛出。
    """
    if not isinstance(records, list):
        raise ValueError("records 必须是列表")

    judged = 0
    skipped = 0
    failed = 0
    sums: dict[str, float] = {
        "correctness": 0.0,
        "completeness": 0.0,
        "citation": 0.0,
        "weighted_total": 0.0,
    }
    total_tokens = 0
    total_elapsed_ms = 0.0

    for record in records:
        if not isinstance(record, Mapping):
            failed += 1
            continue

        status = record.get("judge_status")
        if status == "ok":
            judged += 1
            scores = record.get("scores")
            if isinstance(scores, Mapping):
                for key in sums:
                    value = scores.get(key)
                    if (
                        isinstance(value, (int, float))
                        and not isinstance(value, bool)
                        and math.isfinite(float(value))
                    ):
                        sums[key] += float(value)
        elif status == "skipped":
            skipped += 1
        else:
            failed += 1

        total_tokens += _usage_total(record.get("usage"))

        raw_elapsed = record.get("elapsed_ms")
        if (
            isinstance(raw_elapsed, (int, float))
            and not isinstance(raw_elapsed, bool)
            and math.isfinite(float(raw_elapsed))
            and raw_elapsed >= 0
        ):
            total_elapsed_ms += float(raw_elapsed)

    if judged:
        average_scores = {
            key: round(value / judged, 2) for key, value in sums.items()
        }
    else:
        average_scores = {key: None for key in sums}

    return {
        "total": len(records),
        "judged": judged,
        "skipped": skipped,
        "failed": failed,
        "average_scores": average_scores,
        "total_tokens": total_tokens,
        "total_elapsed_ms": round(total_elapsed_ms, 3),
    }


# ---------------------------------------------------------------------------
# 命令行入口
# ---------------------------------------------------------------------------

def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """解析 Judge 命令行参数。

    参数
    ----
    argv:
        命令行参数列表（不含程序名）；为 None 时使用 ``sys.argv``。

    返回
    ----
    argparse.Namespace
        包含 ``gold_set``、``results``、``ids``、``output`` 四个可选参数，
        未传时均为 None。
    """
    parser = argparse.ArgumentParser(
        description=(
            "ResearchLens 端到端评测 LLM Judge：按正确性/完整性/引用"
            "三维 0-5 加权打分"
        )
    )
    parser.add_argument(
        "--gold-set",
        dest="gold_set",
        default=None,
        metavar="PATH",
        help="自定义金标集 JSON 路径，默认 app/eval/e2e/gold_set.json",
    )
    parser.add_argument(
        "--results",
        default=None,
        metavar="PATH",
        help=(
            "待打分的端到端结果 JSON 路径；默认取 results 目录下"
            "版本号最大的 e2e_results_v{N}.json"
        ),
    )
    parser.add_argument(
        "--ids",
        default=None,
        metavar="ID1,ID2",
        help="只评分指定题目编号子集（逗号分隔），例如 e01,e03",
    )
    parser.add_argument(
        "--output",
        default=None,
        metavar="PATH",
        help=(
            "自定义 Judge 结果 JSON 路径；默认自动写入 "
            "app/eval/e2e/results/judge_results_v{N}.json"
        ),
    )
    return parser.parse_args(argv)


def _format_record_line(record: Mapping[str, Any]) -> str:
    """把单题 Judge 记录格式化为一行进度文本。"""
    case_id = record.get("id") or "?"
    status = record.get("judge_status") or "error"
    if status == "ok":
        scores = record.get("scores")
        if not isinstance(scores, Mapping):
            scores = {}
        return (
            f"[{case_id}] ok "
            f"correctness={scores.get('correctness')} "
            f"completeness={scores.get('completeness')} "
            f"citation={scores.get('citation')} "
            f"total={scores.get('weighted_total')}"
        )

    error = record.get("error")
    if isinstance(error, str) and error:
        return f"[{case_id}] {status} error={error}"
    return f"[{case_id}] {status}"


def main(
    argv: Sequence[str] | None = None,
    *,
    llm_caller: Callable[[str], Any] | None = None,
) -> int:
    """Judge 命令行入口：读取结果与金标、逐题打分、写版本化结果并打印汇总。

    参数
    ----
    argv:
        命令行参数列表；为 None 时使用 ``sys.argv``。
    llm_caller:
        可选 LLM 调用函数，透传给 ``judge_all``；为 None 时使用真实 LLM。
        测试可注入假函数离线验证整个命令行流程。

    返回
    ----
    int
        全部题目 ``judge_status="ok"`` 时返回 0；存在 skipped 或 error 时
        返回 1。

    异常
    ----
    FileExistsError
        显式传入的 ``--output`` 目标文件已存在时，在调用 Judge LLM 之前抛出。
    FileNotFoundError
        未指定 ``--results`` 且 results 目录下没有端到端结果文件时抛出。
    ValueError
        金标集/结果文件结构非法或 ``--ids`` 非法时抛出。
    """
    args = parse_args(argv)
    gold_path = Path(args.gold_set) if args.gold_set else GOLD_SET_PATH
    gold_cases = load_gold_set(gold_path)
    selected_cases = select_cases(gold_cases, args.ids)

    if args.results:
        results_path = Path(args.results)
    else:
        results_path = get_latest_results_path()

    # 显式输出路径冲突时，在读取结果和调用 LLM 之前就失败，避免浪费调用。
    if args.output:
        output_path = Path(args.output)
        if output_path.exists():
            raise FileExistsError(
                f"Judge 结果文件已存在，拒绝覆盖：{output_path}"
            )
    else:
        output_path = get_next_judge_path()

    e2e_result = load_e2e_results(results_path)

    gold_set_label = (
        DEFAULT_GOLD_SET_LABEL
        if gold_path.resolve() == GOLD_SET_PATH.resolve()
        else _display_path(gold_path)
    )
    results_label = _display_path(results_path)

    def _report_progress(record: dict[str, Any]) -> None:
        """实时打印单题打分进度。"""
        print(_format_record_line(record), flush=True)

    judge_result = judge_all(
        selected_cases,
        e2e_result,
        gold_set_label=gold_set_label,
        results_label=results_label,
        llm_caller=llm_caller,
        progress=_report_progress,
    )
    saved_path = write_judge_results(judge_result, output_path)

    summary = judge_result["summary"]
    average_total = summary["average_scores"].get("weighted_total")
    average_text = (
        f"{float(average_total):.2f}"
        if isinstance(average_total, (int, float))
        else "-"
    )
    print(
        f"Judge 完成：{summary['total']} 题，成功 {summary['judged']}，"
        f"跳过 {summary['skipped']}，失败 {summary['failed']}；"
        f"平均总分 {average_text}，总 token {summary['total_tokens']}"
    )
    print(f"结果已写入：{saved_path}")
    return 0 if summary["judged"] == summary["total"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
