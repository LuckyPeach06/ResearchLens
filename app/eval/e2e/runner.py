"""端到端评测 runner：批量运行金标集，记录答案、引用、耗时与 token。

目录约定：金标集位于 ``app/eval/e2e/gold_set.json``，每次运行的原始结果
写入 ``app/eval/e2e/results/e2e_results_v{N}.json``，版本号递增且不覆盖
历史文件，供 LLM Judge、指标汇总与评测报告消费。

整体流程：
    1. 读取金标集，按 ``--ids`` 可选过滤出待评测题目；
    2. 对每道题创建独立的图实例，用独立的 ``thread_id`` 同步执行问答；
       带 ``follow_up_questions``（或完整 ``turns`` 列表）的题目在同一个
       图实例/同一 thread 上顺序执行多轮追问；
    3. 记录答案、引用、意图、校验结果、重试次数、墙钟耗时与 token 用量；
       多轮题额外记录每轮结果与累计 token/耗时；
    4. 单题执行异常不中断后续题目，错误信息写入该题结果的 ``error`` 字段；
    5. 汇总全部题目结果与 token/耗时统计，写入新的版本化 JSON 文件。

口径说明：
    - 每道题都使用新的图实例与独立 ``thread_id``，避免会话历史相互污染，
      也避免 ``ResearchState.usage`` 跨题累加；单轮题只有一次 invoke；
    - ``elapsed_ms`` 是本题执行的整体墙钟耗时，包含检索、工具、LLM、
      verify、重试与多轮追问的全部时间；
    - 单轮题 ``usage`` 取自本轮最终状态的 ``state.usage``；多轮题顶层的
      ``usage`` 取最后一轮最终状态的 ``state.usage``（LangGraph checkpointer
      的 ``merge_usage`` 在同一个 thread 内跨轮累计），每轮记录保留该轮
      invoke 返回的 usage 快照；
    - ``status`` 只表示图执行是否成功返回：``verify_passed=False`` 仍记为
      ``ok``，校验结果单独保存在 ``verify_passed`` 与 ``verify_errors`` 中；
    - 结果文件不保存完整 docs / tool_results，控制体积；不写入 API Key 等
      敏感配置，LLM 异常信息在 ``app.llm`` 中已完成脱敏。
"""

from __future__ import annotations

import argparse
import json
import math
import time
from collections.abc import Callable, Mapping, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from app.eval.e2e.storage import next_versioned_path, write_versioned_json


EVAL_DIR = Path(__file__).resolve().parent
GOLD_SET_PATH = EVAL_DIR / "gold_set.json"
# 版本化原始结果统一放在 e2e/results/，与代码、金标集分层。
RESULTS_DIR = EVAL_DIR / "results"

# 版本化结果命名：e2e_results_v1.json、e2e_results_v2.json ...
# 每次评测生成新版本文件，不覆盖历史结果。
RESULTS_PREFIX = "e2e_results_v"
RESULTS_SUFFIX = ".json"

# 默认金标集在结果元数据中的展示路径；显式传入自定义路径时原样记录。
DEFAULT_GOLD_SET_LABEL = "app/eval/e2e/gold_set.json"

__all__ = [
    "DEFAULT_GOLD_SET_LABEL",
    "EVAL_DIR",
    "GOLD_SET_PATH",
    "RESULTS_DIR",
    "RESULTS_PREFIX",
    "RESULTS_SUFFIX",
    "get_next_results_path",
    "load_gold_set",
    "main",
    "parse_args",
    "run_case",
    "run_eval",
    "select_cases",
    "summarize_results",
    "write_results",
]


def _coerce_non_negative_int(value: object) -> int:
    """把 token 数或重试次数规范化为非负整数。

    参数
    ----
    value:
        待规范化的值，通常来自状态字典或 usage 字典。

    返回
    ----
    int
        合法的非负整数原样返回；bool、负数、浮点数及其他类型统一返回 0，
        避免把 ``True`` 误当 1 或把异常值带入统计。

    说明
    ----
    LLM 返回的 usage 字段应是非负整数；上游缺失或类型异常时按 0 处理，
    不为此中断评测。
    """
    if isinstance(value, bool):
        return 0
    if isinstance(value, int) and value >= 0:
        return value
    return 0


def _usage_counts(usage: object) -> tuple[int, int, int]:
    """从单题 usage 字典中提取 prompt / completion / total token 数。

    参数
    ----
    usage:
        结果记录中的 ``usage`` 字段，通常为包含 ``prompt_tokens``、
        ``completion_tokens``、``total_tokens`` 的字典。

    返回
    ----
    tuple[int, int, int]
        ``(prompt_tokens, completion_tokens, total_tokens)``；
        非字典或字段非法时按 0 处理。

    说明
    ----
    优先使用上游返回的 ``total_tokens``；若该字段缺失或为 0，而
    prompt/completion 有值时，用两者之和兜底，保证 token 汇总有值。
    """
    if not isinstance(usage, Mapping):
        return 0, 0, 0

    prompt_tokens = _coerce_non_negative_int(usage.get("prompt_tokens"))
    completion_tokens = _coerce_non_negative_int(usage.get("completion_tokens"))
    total_tokens = _coerce_non_negative_int(usage.get("total_tokens"))
    if total_tokens == 0 and (prompt_tokens or completion_tokens):
        total_tokens = prompt_tokens + completion_tokens
    return prompt_tokens, completion_tokens, total_tokens


def _coerce_citations(value: object) -> list[dict[str, Any]]:
    """把状态中的引用列表规范化为可 JSON 序列化的字典列表。

    参数
    ----
    value:
        状态中的 ``citations`` 字段，正常情况下是包含 doc_id、page、
        company_name、report_year 等字段的字典列表。

    返回
    ----
    list[dict[str, Any]]
        浅拷贝后的字典列表；非列表值或列表中的非字典元素会被忽略，
        避免异常结构导致结果文件序列化失败。
    """
    if not isinstance(value, (list, tuple)):
        return []
    return [dict(item) for item in value if isinstance(item, Mapping)]


def _coerce_str_list(value: object) -> list[str]:
    """把状态中的字符串列表字段规范化为字符串列表。

    参数
    ----
    value:
        状态中的 ``verify_errors`` 或 ``notices`` 字段。

    返回
    ----
    list[str]
        列表或元组中非 None 元素转成字符串后的列表；其他类型返回空列表。

    说明
    ----
    只参与诊断信息记录，不改变状态中的原始语义。
    """
    if not isinstance(value, (list, tuple)):
        return []
    return [str(item) for item in value if item is not None]


def _coerce_usage(value: object) -> dict[str, Any]:
    """把状态中的 usage 字段规范化为字典副本。

    参数
    ----
    value:
        状态中的 ``usage`` 字段；正常情况下是 token 用量字典。

    返回
    ----
    dict[str, Any]
        浅拷贝后的字典；非映射类型返回空字典。
    """
    if not isinstance(value, Mapping):
        return {}
    return dict(value)


def _format_exception(exc: BaseException) -> str:
    """把异常格式化为单行错误文本，不包含 traceback。

    参数
    ----
    exc:
        图执行过程中抛出的异常。

    返回
    ----
    str
        ``"{异常类型}: {异常信息}"``；异常信息为空时只保留异常类型。
    """
    message = str(exc).strip()
    if message:
        return f"{type(exc).__name__}: {message}"
    return type(exc).__name__


def _build_default_graph() -> Any:
    """惰性构建并返回默认的工作流图实例。

    返回
    ----
    Any
        ``app.agent.graph.build_graph()`` 编译出的 LangGraph 图。

    说明
    ----
    延迟导入图模块，避免仅导入 runner 做纯函数测试时加载整套节点与工具依赖；
    每次调用都会创建新的图实例和独立的 checkpointer，保证单题之间互不影响。
    """
    from app.agent.graph import build_graph

    return build_graph()


def load_gold_set(path: Path = GOLD_SET_PATH) -> list[dict[str, Any]]:
    """读取并做最小校验后返回端到端金标集。

    参数
    ----
    path:
        金标集 JSON 文件路径，默认 ``app/eval/e2e/gold_set.json``。

    返回
    ----
    list[dict[str, Any]]
        金标题目列表，保持文件中的顺序。

    异常
    ----
    OSError
        文件不存在或读取失败时透传。
    ValueError
        JSON 顶层不是列表、条目不是字典、缺少非空字符串 ``id`` 或
        ``question``，或 ``id`` 重复时抛出。

    说明
    ----
    本函数只校验 runner 执行必需的最小字段；完整金标 schema（类别数量、
    数值字段、引用页合法性等）由评测集结构测试负责，避免校验逻辑重复。
    """
    resolved_path = Path(path)
    data = json.loads(resolved_path.read_text(encoding="utf-8"))
    if not isinstance(data, list):
        raise ValueError(f"金标集顶层必须是 JSON 列表：{resolved_path}")

    seen_ids: set[str] = set()
    cases: list[dict[str, Any]] = []
    for index, item in enumerate(data, start=1):
        if not isinstance(item, dict):
            raise ValueError(f"金标集第 {index} 条必须是对象：{resolved_path}")

        case_id = item.get("id")
        if not isinstance(case_id, str) or not case_id.strip():
            raise ValueError(f"金标集第 {index} 条缺少非空字符串 id：{resolved_path}")
        if case_id in seen_ids:
            raise ValueError(f"金标集 id 重复：{case_id}")
        seen_ids.add(case_id)

        question = item.get("question")
        if not isinstance(question, str) or not question.strip():
            raise ValueError(
                f"金标集题目 {case_id!r} 缺少非空字符串 question：{resolved_path}"
            )

        cases.append(item)
    return cases


def select_cases(
    gold_set: list[dict[str, Any]],
    ids: str | None,
) -> list[dict[str, Any]]:
    """根据 ``--ids`` 过滤待评测题目，保持金标集原始顺序。

    参数
    ----
    gold_set:
        金标题目列表。
    ids:
        逗号分隔的题目编号字符串，例如 ``"e01,e03"``；为 None 时返回全部
        题目。

    返回
    ----
    list[dict[str, Any]]
        过滤后的新列表；即使不过滤也返回新列表，不修改入参。

    异常
    ----
    ValueError
        ``ids`` 不是字符串/None、过滤条件为空，或包含金标集中不存在的
        题目编号时抛出。

    说明
    ----
    过滤顺序始终按金标集顺序，而不是 ``--ids`` 的书写顺序，保证同一子集
    的运行顺序稳定；重复写同一编号会被去重，不重复执行。
    """
    if not isinstance(gold_set, list):
        raise ValueError("gold_set 必须是列表")

    if ids is None:
        return list(gold_set)

    if not isinstance(ids, str):
        raise ValueError("ids 必须是逗号分隔字符串或 None")

    requested_tokens = [token.strip() for token in ids.split(",") if token.strip()]
    if not requested_tokens:
        raise ValueError("ids 至少需要包含一个题目编号")

    known_ids = {
        case.get("id")
        for case in gold_set
        if isinstance(case, dict) and isinstance(case.get("id"), str)
    }

    unknown_ids: list[str] = []
    for token in requested_tokens:
        if token not in known_ids and token not in unknown_ids:
            unknown_ids.append(token)
    if unknown_ids:
        raise ValueError(f"未知题目编号：{', '.join(unknown_ids)}")

    requested_set = set(requested_tokens)
    return [
        case
        for case in gold_set
        if isinstance(case, dict) and case.get("id") in requested_set
    ]


def _normalize_turns(case: dict[str, Any], case_id: str, question: str) -> list[str]:
    """解析一道题目的完整用户轮次列表。

    参数
    ----
    case:
        金标题目字典。
    case_id:
        题目编号，用于错误信息。
    question:
        已校验的第一轮问题文本。

    返回
    ----
    list[str]
        完整轮次问题列表：首项始终为 ``question``，其后为
        ``follow_up_questions``；若使用 ``turns`` 字段则要求其首项与
        ``question`` 一致并原样返回。

    异常
    ----
    ValueError
        ``follow_up_questions`` / ``turns`` 不是由非空字符串组成的列表，
        或 ``turns`` 首项与 ``question`` 不一致时抛出。

    说明
    ----
    两个字段同时出现时优先使用 ``follow_up_questions``，避免重复追加；
    单轮题两个字段都缺失时返回 ``[question]``，保持旧行为不变。
    """
    follow_up = case.get("follow_up_questions")
    if follow_up is not None:
        if (
            not isinstance(follow_up, list)
            or any(not isinstance(item, str) or not item.strip() for item in follow_up)
        ):
            raise ValueError(
                f"评测题目 {case_id!r} 的 follow_up_questions 必须是非空字符串列表"
            )
        return [question, *(item.strip() for item in follow_up)]

    raw_turns = case.get("turns")
    if raw_turns is not None:
        if (
            not isinstance(raw_turns, list)
            or not raw_turns
            or any(not isinstance(item, str) or not item.strip() for item in raw_turns)
        ):
            raise ValueError(
                f"评测题目 {case_id!r} 的 turns 必须是非空字符串列表"
            )
        normalized = [item.strip() for item in raw_turns]
        if normalized[0] != question.strip():
            raise ValueError(
                f"评测题目 {case_id!r} 的 turns 首项必须与 question 一致"
            )
        return normalized

    return [question]


def _extract_state_fields(state: object) -> dict[str, Any]:
    """从图最终状态中提取单轮评测字段（不含 id/category/question）。"""
    if not isinstance(state, Mapping):
        state = {}
    raw_answer = state.get("answer")
    raw_intent = state.get("intent")
    return {
        "intent": raw_intent if isinstance(raw_intent, str) else "",
        "answer": raw_answer if isinstance(raw_answer, str) else "",
        "citations": _coerce_citations(state.get("citations")),
        "verify_passed": bool(state.get("verify_passed")),
        "verify_errors": _coerce_str_list(state.get("verify_errors")),
        "retry_count": _coerce_non_negative_int(state.get("retry_count")),
        "notices": _coerce_str_list(state.get("notices")),
        "usage": _coerce_usage(state.get("usage")),
    }


def _build_turn_record(
    turn_index: int,
    question: str,
    *,
    status: str,
    error: str | None,
    fields: Mapping[str, Any],
    elapsed_ms: float,
) -> dict[str, Any]:
    """构造多轮题中的单轮记录。"""
    return {
        "turn": turn_index,
        "question": question,
        "status": status,
        "error": error,
        "intent": fields.get("intent", ""),
        "answer": fields.get("answer", ""),
        "citations": fields.get("citations", []),
        "verify_passed": fields.get("verify_passed", False),
        "verify_errors": fields.get("verify_errors", []),
        "retry_count": fields.get("retry_count", 0),
        "notices": fields.get("notices", []),
        "usage": fields.get("usage", {}),
        "elapsed_ms": elapsed_ms,
    }


def _run_multi_turn_case(
    *,
    case_id: str,
    category: str,
    question: str,
    turns: list[str],
    graph_factory: Callable[[], Any] | None,
    thread_id: str,
) -> dict[str, Any]:
    """在同一图实例与 thread_id 上顺序执行多轮问答。

    参数
    ----
    case_id / category / question:
        题目基础元数据；``question`` 保留首轮问题。
    turns:
        完整轮次问题列表，长度 >= 2。
    graph_factory:
        图工厂；None 时使用默认真实工作流图。
    thread_id:
        与单轮题一致的 ``e2e-{case_id}``，多轮共享同一 thread 以保留上下文。

    返回
    ----
    dict[str, Any]
        最终结果顶层字段沿用单轮记录结构（取最后一轮答案/引用/校验等），
        额外增加 ``turn_count`` 与 ``turns``（每轮记录列表）；顶层
        ``retry_count`` 为各轮之和，``elapsed_ms`` 为整体耗时，``usage``
        取最后一轮成功 invoke 的状态快照（同一 thread 内跨轮累计）。
    """
    factory = graph_factory if graph_factory is not None else _build_default_graph
    started = time.perf_counter()
    turn_records: list[dict[str, Any]] = []

    def _failure_record(error_text: str) -> dict[str, Any]:
        elapsed_ms = round((time.perf_counter() - started) * 1000.0, 3)
        last_usage = {}
        for record in reversed(turn_records):
            if record.get("status") == "ok":
                last_usage = record.get("usage", {})
                break
        return {
            "id": case_id,
            "category": category,
            "question": question,
            "status": "error",
            "error": error_text,
            "intent": "",
            "answer": "",
            "citations": [],
            "verify_passed": False,
            "verify_errors": [],
            "retry_count": sum(
                _coerce_non_negative_int(record.get("retry_count"))
                for record in turn_records
            ),
            "notices": [],
            "usage": last_usage,
            "elapsed_ms": elapsed_ms,
            "turn_count": len(turns),
            "turns": turn_records,
        }

    try:
        graph = factory()
    except Exception as exc:
        # 建图失败时仍返回完整错误记录，保证批量评测不被单题中断。
        return _failure_record(_format_exception(exc))

    # 所有轮次复用同一图实例和 thread_id，让追问继承会话上下文。
    for turn_index, turn_question in enumerate(turns, start=1):
        turn_started = time.perf_counter()
        try:
            state = graph.invoke(
                {"question": turn_question},
                config={"configurable": {"thread_id": thread_id}},
            )
        except Exception as exc:
            turn_elapsed = round(
                (time.perf_counter() - turn_started) * 1000.0, 3
            )
            turn_records.append(
                _build_turn_record(
                    turn_index,
                    turn_question,
                    status="error",
                    error=_format_exception(exc),
                    fields={},
                    elapsed_ms=turn_elapsed,
                )
            )
            return _failure_record(_format_exception(exc))

        turn_elapsed = round((time.perf_counter() - turn_started) * 1000.0, 3)
        fields = _extract_state_fields(state)
        turn_records.append(
            _build_turn_record(
                turn_index,
                turn_question,
                status="ok",
                error=None,
                fields=fields,
                elapsed_ms=turn_elapsed,
            )
        )

    elapsed_ms = round((time.perf_counter() - started) * 1000.0, 3)
    final_fields = {
        key: turn_records[-1][key]
        for key in (
            "intent",
            "answer",
            "citations",
            "verify_passed",
            "verify_errors",
            "notices",
            "usage",
        )
    }
    return {
        "id": case_id,
        "category": category,
        "question": question,
        "status": "ok",
        "error": None,
        **final_fields,
        "retry_count": sum(
            _coerce_non_negative_int(record.get("retry_count"))
            for record in turn_records
        ),
        "elapsed_ms": elapsed_ms,
        "turn_count": len(turns),
        "turns": turn_records,
    }


def run_case(
    case: dict[str, Any],
    *,
    graph_factory: Callable[[], Any] | None = None,
) -> dict[str, Any]:
    """执行单道金标题并返回结构化评测记录。

    参数
    ----
    case:
        单条金标题目，至少包含非空字符串 ``id`` 与 ``question``；可选
        ``category``、``follow_up_questions``（追问列表）或完整 ``turns``。
    graph_factory:
        可选的图工厂（无参可调用对象，返回具有 ``invoke`` 方法的图）；
        为 None 时使用 ``app.agent.graph.build_graph`` 创建真实工作流图。
        测试可注入假工厂，避免调用真实 LLM、数据库或检索服务。

    返回
    ----
    dict[str, Any]
        单题评测记录，包含 ``id``、``category``、``question``、``status``、
        ``error``、``intent``、``answer``、``citations``、``verify_passed``、
        ``verify_errors``、``retry_count``、``notices``、``usage`` 与
        ``elapsed_ms``；多轮题额外包含 ``turn_count`` 与 ``turns``。

    异常
    ----
    ValueError
        ``case`` 不是字典，缺少非空字符串 ``id``/``question``，或
        ``follow_up_questions`` / ``turns`` 结构非法时抛出。

    说明
    ----
    - 每道题调用一次 ``graph_factory`` 创建独立图实例，并使用
      ``thread_id = f"e2e-{case_id}"`` 执行；多轮题在同一图实例与同一
      thread 上顺序 invoke，保留会话上下文；
    - 图执行抛出的任意 ``Exception`` 会被捕获并记录为
      ``status="error"``、``error="{异常类型}: {异常信息}"``，不向上抛出，
      保证批量评测可以继续执行后续题目；
    - 异常时无法拿到最终状态，其余结果字段使用空字符串/空列表/空字典
      等安全默认值；
    - 本函数不打印任何内容，进度输出由调用方通过 ``progress`` 回调处理。
    """
    if not isinstance(case, dict):
        raise ValueError("评测题目必须是字典")

    case_id = case.get("id")
    if not isinstance(case_id, str) or not case_id.strip():
        raise ValueError("评测题目缺少非空字符串 id")

    question = case.get("question")
    if not isinstance(question, str) or not question.strip():
        raise ValueError(f"评测题目 {case_id!r} 缺少非空字符串 question")

    raw_category = case.get("category")
    category = raw_category if isinstance(raw_category, str) else ""
    turns = _normalize_turns(case, case_id, question)
    thread_id = f"e2e-{case_id}"

    if len(turns) > 1:
        return _run_multi_turn_case(
            case_id=case_id,
            category=category,
            question=question,
            turns=turns,
            graph_factory=graph_factory,
            thread_id=thread_id,
        )

    factory = graph_factory if graph_factory is not None else _build_default_graph

    started = time.perf_counter()
    try:
        graph = factory()
        state = graph.invoke(
            {"question": question},
            config={"configurable": {"thread_id": thread_id}},
        )
    except Exception as exc:
        elapsed_ms = round((time.perf_counter() - started) * 1000.0, 3)
        return {
            "id": case_id,
            "category": category,
            "question": question,
            "status": "error",
            "error": _format_exception(exc),
            "intent": "",
            "answer": "",
            "citations": [],
            "verify_passed": False,
            "verify_errors": [],
            "retry_count": 0,
            "notices": [],
            "usage": {},
            "elapsed_ms": elapsed_ms,
        }

    elapsed_ms = round((time.perf_counter() - started) * 1000.0, 3)
    fields = _extract_state_fields(state)
    return {
        "id": case_id,
        "category": category,
        "question": question,
        "status": "ok",
        "error": None,
        **fields,
        "elapsed_ms": elapsed_ms,
    }


def summarize_results(results: list[dict[str, Any]]) -> dict[str, Any]:
    """汇总单题评测记录的数量、token 与耗时统计。

    参数
    ----
    results:
        ``run_case`` 返回的记录列表；非字典元素按失败题处理但不参与
        token/耗时累加。

    返回
    ----
    dict[str, Any]
        形如::

            {
                "total": 20,
                "succeeded": 20,
                "failed": 0,
                "prompt_tokens": 0,
                "completion_tokens": 0,
                "total_tokens": 0,
                "total_elapsed_ms": 0.0,
            }

        空列表返回各项为 0 的完整结构。

    异常
    ----
    ValueError
        ``results`` 不是列表时抛出。

    说明
    ----
    - ``succeeded`` 统计 ``status == "ok"`` 的题数，其余计入 ``failed``；
      ``verify_passed=False`` 不影响成功计数；
    - token 字段只接受非负整数，非法值按 0；单题缺失或为 0 的
      ``total_tokens`` 用 prompt + completion 兜底；
    - ``total_elapsed_ms`` 保留 3 位小数。
    """
    if not isinstance(results, list):
        raise ValueError("results 必须是列表")

    succeeded = 0
    prompt_tokens = 0
    completion_tokens = 0
    total_tokens = 0
    total_elapsed_ms = 0.0

    for record in results:
        if not isinstance(record, Mapping):
            continue
        if record.get("status") == "ok":
            succeeded += 1

        prompt, completion, total = _usage_counts(record.get("usage"))
        prompt_tokens += prompt
        completion_tokens += completion
        total_tokens += total

        raw_elapsed = record.get("elapsed_ms")
        if (
            isinstance(raw_elapsed, (int, float))
            and not isinstance(raw_elapsed, bool)
            and math.isfinite(raw_elapsed)
            and raw_elapsed >= 0
        ):
            total_elapsed_ms += float(raw_elapsed)

    total = len(results)
    return {
        "total": total,
        "succeeded": succeeded,
        "failed": total - succeeded,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": total_tokens,
        "total_elapsed_ms": round(total_elapsed_ms, 3),
    }


def run_eval(
    gold_set: list[dict[str, Any]],
    *,
    graph_factory: Callable[[], Any] | None = None,
    gold_set_path: str | None = None,
    progress: Callable[[dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    """顺序执行整个金标集并返回可直接落盘的结果结构。

    参数
    ----
    gold_set:
        金标题目列表；非字典元素会被跳过。
    graph_factory:
        可选的图工厂，透传给 ``run_case``；为 None 时使用真实工作流图。
    gold_set_path:
        结果元数据中记录的金标集路径；为 None 时使用默认展示路径
        ``app/eval/e2e/gold_set.json``。
    progress:
        可选的单题完成回调，每完成一题（含失败题）调用一次，入参为
        单题记录；CLI 用它实时打印进度，库函数本身不打印。

    返回
    ----
    dict[str, Any]
        顶层结构，包含 ``gold_set``、``created_at``（UTC ISO 秒级时间）、
        ``summary``（``summarize_results`` 结果）与 ``results``（单题记录
        列表，保持执行顺序）。

    异常
    ----
    ValueError
        ``gold_set`` 不是列表时抛出。
    Exception
        仅可能由 ``progress`` 回调自身抛出；单题图执行异常已在 ``run_case``
        内部捕获。

    说明
    ----
    单题失败不会中断后续题目；每题都通过 ``run_case`` 创建独立图实例，
    因此结果之间不存在会话历史或 usage 累积。
    """
    if not isinstance(gold_set, list):
        raise ValueError("gold_set 必须是列表")

    results: list[dict[str, Any]] = []
    # 顺序执行每道题并保留执行顺序；单题失败由 run_case 转为 error 记录，不中断整批。
    for case in gold_set:
        if not isinstance(case, dict):
            continue
        record = run_case(case, graph_factory=graph_factory)
        results.append(record)
        if progress is not None:
            progress(record)

    return {
        "gold_set": gold_set_path or DEFAULT_GOLD_SET_LABEL,
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "summary": summarize_results(results),
        "results": results,
    }


def get_next_results_path() -> Path:
    """返回下一个可用的版本化结果文件路径。

    返回
    ----
    Path
        扫描 ``RESULTS_DIR`` 下已有的 ``e2e_results_v{N}.json`` 文件，取最大
        版本号加 1；目录不存在或没有历史文件时返回 ``e2e_results_v1.json``。

    说明
    ----
    本函数只计算路径，不创建目录、不写文件、不修改任何已有结果，具体扫描
    逻辑复用 ``app.eval.e2e.storage.next_versioned_path``。
    """
    return next_versioned_path(
        RESULTS_DIR,
        RESULTS_PREFIX,
        RESULTS_SUFFIX,
    )


def write_results(
    eval_result: dict[str, Any],
    path: Path | None = None,
) -> Path:
    """把端到端评测结果写入新的 JSON 文件，不覆盖已有文件。

    参数
    ----
    eval_result:
        ``run_eval`` 返回的结果字典；必须可被 JSON 序列化。
    path:
        可选的输出路径；为 None 时自动生成下一个版本文件
        ``app/eval/e2e/results/e2e_results_v{N}.json``。显式传入已存在的
        路径时拒绝覆盖。

    返回
    ----
    Path
        实际写入的结果文件路径。

    异常
    ----
    ValueError
        ``eval_result`` 不是字典，或无法序列化为 JSON 时抛出。
    FileExistsError
        目标文件已存在（含并发创建场景）时抛出。
    OSError
        目录创建或文件写入失败时抛出。

    说明
    ----
    序列化与独占写入复用 ``app.eval.e2e.storage.write_versioned_json``。
    """
    if not isinstance(eval_result, dict):
        raise ValueError("eval_result 必须是字典")
    return write_versioned_json(
        eval_result,
        prefix=RESULTS_PREFIX,
        label="结果文件",
        path=path,
        results_dir=RESULTS_DIR,
        suffix=RESULTS_SUFFIX,
    )


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """解析命令行参数。

    参数
    ----
    argv:
        命令行参数列表（不含程序名）；为 None 时使用 ``sys.argv``。

    返回
    ----
    argparse.Namespace
        包含 ``gold_set``、``ids``、``output`` 三个可选参数的解析结果，
        未传时均为 None。
    """
    parser = argparse.ArgumentParser(
        description=(
            "ResearchLens 端到端评测 runner：批量运行金标集，"
            "记录答案、引用、耗时与 token"
        )
    )
    parser.add_argument(
        "--gold-set",
        dest="gold_set",
        default=None,
        metavar="PATH",
        help=(
            "自定义金标集 JSON 路径，默认 app/eval/e2e/gold_set.json"
        ),
    )
    parser.add_argument(
        "--ids",
        default=None,
        metavar="ID1,ID2",
        help="只运行指定题目编号子集（逗号分隔），例如 e01,e03",
    )
    parser.add_argument(
        "--output",
        default=None,
        metavar="PATH",
        help=(
            "自定义结果 JSON 路径；默认自动写入 "
            "app/eval/e2e/results/e2e_results_v{N}.json"
        ),
    )
    return parser.parse_args(argv)


def _format_case_line(record: Mapping[str, Any]) -> str:
    """把单题执行结果格式化为一行进度文本。

    参数
    ----
    record:
        ``run_case`` 返回的单题评测记录。

    返回
    ----
    str
        格式为 ``[e01] ok intent=analyze verify=True retries=0 citations=3
        elapsed=2.30s tokens=1234`` 的单行文本；失败记录会在末尾追加
        `` error=...``。
    """
    _, _, total_tokens = _usage_counts(record.get("usage"))
    citations = record.get("citations")
    citation_count = len(citations) if isinstance(citations, (list, tuple)) else 0

    raw_elapsed = record.get("elapsed_ms")
    if (
        isinstance(raw_elapsed, (int, float))
        and not isinstance(raw_elapsed, bool)
        and math.isfinite(raw_elapsed)
    ):
        elapsed_seconds = float(raw_elapsed) / 1000.0
    else:
        elapsed_seconds = 0.0

    intent = record.get("intent")
    intent_text = intent if isinstance(intent, str) and intent else "未知"
    parts = [
        f"[{record.get('id') or '?'}]",
        str(record.get("status") or "error"),
        f"intent={intent_text}",
        f"verify={bool(record.get('verify_passed'))}",
        f"retries={_coerce_non_negative_int(record.get('retry_count'))}",
        f"citations={citation_count}",
        f"elapsed={elapsed_seconds:.2f}s",
        f"tokens={total_tokens}",
    ]
    line = " ".join(parts)

    error = record.get("error")
    if isinstance(error, str) and error:
        line = f"{line} error={error}"
    return line


def main(
    argv: Sequence[str] | None = None,
    *,
    graph_factory: Callable[[], Any] | None = None,
) -> int:
    """评测命令行入口：读取金标集、批量执行、写版本化结果并打印汇总。

    参数
    ----
    argv:
        命令行参数列表；为 None 时使用 ``sys.argv``。
    graph_factory:
        可选的图工厂，透传给 ``run_eval``；为 None 时使用真实工作流图。
        测试可注入假工厂离线验证整条命令行流程。

    返回
    ----
    int
        全部题目图执行成功时返回 0；存在 ``status="error"`` 的失败题时
        返回 1。校验未通过（``verify_passed=False``）仍视为执行成功。

    异常
    ----
    FileExistsError
        显式传入的 ``--output`` 目标文件已存在时，在执行任何题目**之前**
        抛出，避免消耗 LLM 调用后才失败。
    ValueError
        金标集读取/校验失败或 ``--ids`` 非法时抛出。
    """
    args = parse_args(argv)
    gold_set_path = Path(args.gold_set) if args.gold_set else GOLD_SET_PATH
    gold_set = load_gold_set(gold_set_path)
    selected_cases = select_cases(gold_set, args.ids)

    # 在执行题目之前确定输出路径并检查显式路径冲突，避免真实 LLM 调用白跑。
    if args.output:
        output_path = Path(args.output)
        if output_path.exists():
            raise FileExistsError(f"结果文件已存在，拒绝覆盖：{output_path}")
    else:
        output_path = get_next_results_path()

    # 结果文件只记录可读的金标集路径，避免把本机绝对路径写入评测产物。
    gold_set_label = (
        DEFAULT_GOLD_SET_LABEL
        if gold_set_path == GOLD_SET_PATH
        else str(gold_set_path)
    )

    def _report_progress(record: dict[str, Any]) -> None:
        """实时打印单题进度行，长批量执行时便于观察进度。"""
        print(_format_case_line(record), flush=True)

    eval_result = run_eval(
        selected_cases,
        graph_factory=graph_factory,
        gold_set_path=gold_set_label,
        progress=_report_progress,
    )
    # 评测结果写完后再输出汇总；返回码只反映执行错误，不因 verify 未通过而失败。
    saved_path = write_results(eval_result, output_path)

    summary = eval_result["summary"]
    print(
        f"评测完成：{summary['total']} 题，成功 {summary['succeeded']}，"
        f"失败 {summary['failed']}；"
        f"总耗时 {summary['total_elapsed_ms'] / 1000.0:.2f}s，"
        f"总 token {summary['total_tokens']}"
    )
    print(f"结果已写入：{saved_path}")
    return 0 if summary["failed"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
