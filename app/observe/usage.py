"""LLM Token 与成本统计。

本模块是可观测层的用量统计入口：以「一次 LLM 调用」为最小记账单位，
把模型、prompt/completion/total token、耗时与费用写入主库 DuckDB 的
``logs.llm_usage``，再按请求（``trace_id``）与节点（``node``）聚合，
支持输出单次请求成本与最近请求的均值成本。

记录链路
--------
1. ``app.llm.invoke_llm()`` 在拿到上游响应后调用 ``record_llm_usage()``；
2. ``record_llm_usage()`` 只在当前存在 Trace 会话时工作：从上下文读取
   ``trace_id``、当前节点 ``span_id / node``，计算费用后追加到
   ``TraceSession.usage_events``；
3. 请求结束时 ``app.observe.trace.persist_trace()`` 会把 run、spans 与
   usage 事件一并写入 ``logs.llm_usage``；
4. 未开启 Trace 的普通调用、端到端评测不会写库（端到端评测仍使用结果中的
   ``usage`` 字段与评测 metrics 统计）。

费用口径
--------
- 单价由环境变量 ``LLM_INPUT_PRICE_PER_1M`` / ``LLM_OUTPUT_PRICE_PER_1M``
  配置，单位：元 / 百万 token；默认 0 表示未配置，cost 记 0；
- 单次费用公式::

      cost = (prompt_tokens * 输入单价 + completion_tokens * 输出单价) / 1_000_000

  结果保留 6 位小数，单位「元」；
- 费用在记录时计算并落库，之后修改单价不会回算历史记录；
- 单价配置非法时只写 warning 并按 0 记录，不影响 LLM 正常返回。

统计口径
--------
- ``total_tokens`` 优先取上游返回值，为 0 或缺失时用 prompt + completion 兜底；
- 三项 token 都为 0（上游未返回 usage）的调用不写 ``llm_usage`` 行；
- 单次请求成本 = 该 trace_id 全部 LLM 调用 cost 之和；
- 均值默认以最近 N 条 ``logs.trace_run`` 请求为分母：
  ``average_cost_per_request = 总成本 / 请求数``，另提供按调用平均成本
  ``average_cost_per_call = 总成本 / LLM 调用次数``；无请求 / 无调用时为 None。

命令行
------
::

    python -m app.observe.usage summary
    python -m app.observe.usage summary --limit 10 --db data/research_lens.duckdb
    python -m app.observe.usage show <trace_id>
"""

from __future__ import annotations

import argparse
import logging
import math
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from uuid import uuid4

from app.config import settings
from app.data import db as db_module
from app.observe.trace import (
    get_current_session,
    get_current_trace_context,
    resolve_trace_db_path,
)

logger = logging.getLogger(__name__)

# 命令行 summary 默认统计最近多少条请求。
DEFAULT_USAGE_LIMIT = 20

# 单价单位换算：元 / 百万 token。
TOKENS_PER_MILLION = 1_000_000

# 单次费用保留的小数位数（元）。
COST_DECIMALS = 6

__all__ = [
    "COST_DECIMALS",
    "DEFAULT_USAGE_LIMIT",
    "ModelPricing",
    "TOKENS_PER_MILLION",
    "calculate_cost",
    "format_usage_detail",
    "format_usage_summary",
    "get_model_pricing",
    "get_trace_usage",
    "load_usage_records",
    "main",
    "parse_args",
    "record_llm_usage",
    "summarize_usage",
]


# ---------------------------------------------------------------------------
# 单价配置与费用计算
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ModelPricing:
    """LLM Token 单价配置。

    属性
    ----
    input_price_per_1m:
        输入 token 单价（元 / 百万 token）。
    output_price_per_1m:
        输出 token 单价（元 / 百万 token）。
    """

    input_price_per_1m: float
    output_price_per_1m: float


def _validate_price(value: object, field_name: str) -> float:
    """校验单价配置为非负有限数值并返回 float。

    参数
    ----
    value:
        待校验的单价，通常来自 ``settings``。
    field_name:
        配置字段名，用于生成错误提示。

    返回
    ----
    float
        规范化后的非负有限单价。

    异常
    ----
    ValueError
        值为 bool、非数值、非有限数或小于 0 时抛出。
    """
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{field_name} 必须是非负有限数值")
    normalized = float(value)
    if not math.isfinite(normalized) or normalized < 0:
        raise ValueError(f"{field_name} 必须是非负有限数值")
    return normalized


def get_model_pricing() -> ModelPricing:
    """从全局配置读取当前 LLM 的 Token 单价。

    返回
    ----
    ModelPricing
        输入 / 输出单价（元 / 百万 token）。默认均为 0，表示未配置单价。

    异常
    ----
    ValueError
        ``settings.llm_input_price_per_1m`` 或
        ``settings.llm_output_price_per_1m`` 为 bool、非数值、非有限数
        或负数时抛出。

    说明
    ----
    每次调用动态读取 ``app.config.settings``，修改环境变量或测试替换
    settings 后立即生效；当前所有模型共用同一组单价，模型名仍会落库，
    便于后续扩展为按模型差异化定价。
    """
    input_price = _validate_price(
        getattr(settings, "llm_input_price_per_1m", 0.0),
        "llm_input_price_per_1m",
    )
    output_price = _validate_price(
        getattr(settings, "llm_output_price_per_1m", 0.0),
        "llm_output_price_per_1m",
    )
    return ModelPricing(
        input_price_per_1m=input_price,
        output_price_per_1m=output_price,
    )


def _validate_token_count(value: object, field_name: str) -> int:
    """校验 token 数为非负整数并返回 int。

    参数
    ----
    value:
        待校验的 token 数值。
    field_name:
        字段名，用于生成错误提示。

    返回
    ----
    int
        非负整数 token 数。

    异常
    ----
    ValueError
        值为 bool、非 int 或负数时抛出。
    """
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{field_name} 必须是非负整数")
    if value < 0:
        raise ValueError(f"{field_name} 必须是非负整数")
    return value


def calculate_cost(
    prompt_tokens: int,
    completion_tokens: int,
    *,
    pricing: ModelPricing | None = None,
) -> float:
    """按单价计算单次 LLM 调用的费用（单位：元）。

    参数
    ----
    prompt_tokens:
        输入 token 数，必须是非负整数（不允许 bool）。
    completion_tokens:
        输出 token 数，必须是非负整数（不允许 bool）。
    pricing:
        可选单价配置；为 None 时调用 ``get_model_pricing()`` 从环境配置读取。

    返回
    ----
    float
        费用（元），计算公式::

            (prompt_tokens * input_price_per_1m
             + completion_tokens * output_price_per_1m) / 1_000_000

        结果保留 6 位小数。

    异常
    ----
    ValueError
        token 数非法，或 pricing 中的单价非法时抛出。
    """
    prompt = _validate_token_count(prompt_tokens, "prompt_tokens")
    completion = _validate_token_count(completion_tokens, "completion_tokens")
    resolved_pricing = pricing if pricing is not None else get_model_pricing()
    input_price = _validate_price(
        resolved_pricing.input_price_per_1m,
        "input_price_per_1m",
    )
    output_price = _validate_price(
        resolved_pricing.output_price_per_1m,
        "output_price_per_1m",
    )
    # 单价按每百万 token 配置，计算后统一保留约定小数位。
    raw_cost = (
        prompt * input_price + completion * output_price
    ) / TOKENS_PER_MILLION
    return round(raw_cost, COST_DECIMALS)


def _non_negative_int(value: object) -> int:
    """把上游 usage 字段安全转换为非负整数；非法值按 0 处理。

    参数
    ----
    value:
        上游 usage 字典中的 token 字段，可能是 int / float / None / 其他。

    返回
    ----
    int
        非负整数；bool、负数、非数值按 0 处理。
    """
    if isinstance(value, bool):
        return 0
    if isinstance(value, int):
        return value if value >= 0 else 0
    if isinstance(value, float):
        if not math.isfinite(value) or value < 0:
            return 0
        return int(value)
    return 0


def _normalize_usage(usage: object) -> tuple[int, int, int]:
    """把 LLMResponse.usage 归一为 ``(prompt, completion, total)``。

    参数
    ----
    usage:
        上游 usage 字典，通常包含 ``prompt_tokens`` / ``completion_tokens`` /
        ``total_tokens``；也可能是 None 或其他非映射类型。

    返回
    ----
    tuple[int, int, int]
        ``(prompt_tokens, completion_tokens, total_tokens)``：
        prompt / completion 非法字段按 0 处理；total 优先使用上游值，
        为 0 且 prompt/completion 有值时用两者之和兜底。

    说明
    ----
    口径与端到端评测 metrics 的 usage 提取规则保持一致，避免两处统计
    对同一份 usage 得出不同的总 token。
    """
    if not isinstance(usage, Mapping):
        return 0, 0, 0

    prompt_tokens = _non_negative_int(usage.get("prompt_tokens"))
    completion_tokens = _non_negative_int(usage.get("completion_tokens"))
    total_tokens = _non_negative_int(usage.get("total_tokens"))
    # 上游未返回 total_tokens 时用输入+输出兜底，保持与端到端 metrics 口径一致。
    if total_tokens == 0 and (prompt_tokens or completion_tokens):
        total_tokens = prompt_tokens + completion_tokens
    return prompt_tokens, completion_tokens, total_tokens


# ---------------------------------------------------------------------------
# LLM 调用记录
# ---------------------------------------------------------------------------


def _normalize_latency_ms(value: object) -> float | None:
    """把调用耗时规范化为非负有限浮点数；非法值返回 None。"""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    normalized = float(value)
    if not math.isfinite(normalized) or normalized < 0:
        return None
    return round(normalized, 3)


def record_llm_usage(
    *,
    model: str,
    usage: Mapping[str, Any] | None,
    latency_ms: float | None = None,
) -> str | None:
    """记录一次 LLM 调用的 token 与费用事件。

    参数
    ----
    model:
        实际调用的模型名；为空或非字符串时以 ``"unknown"`` 记录。
    usage:
        ``LLMResponse.usage``，包含 prompt / completion / total token。
    latency_ms:
        本次 LLM 调用耗时（毫秒）；非法值按 None 记录。

    返回
    ----
    str | None
        成功追加到当前 Trace 会话时返回 ``usage_id``；以下情况返回 None：

        - 当前没有 Trace 会话（未开启 Trace，或不在 ``trace_session`` 中）；
        - usage 三项 token 均为 0 / 缺失（不虚构 0 用量记录）；
        - 记录过程中出现任何异常（观测失败不影响 LLM 调用）。

    说明
    ----
    - token 与费用由本函数计算，``trace_id`` / ``seq`` 由
      ``TraceSession.add_usage_event()`` 统一写入；
    - 节点归属取当前执行上下文：在节点 span 内记录 ``span_id`` 与
      ``node``，不在节点内时两者为 None；
    - 单价配置非法时写 warning，本次费用按 0 记录，但 token 仍正常落库；
    - 本函数是旁路观测入口，任何异常都会被吞掉并写 warning。
    """
    try:
        session = get_current_session()
        if session is None:
            return None

        prompt_tokens, completion_tokens, total_tokens = _normalize_usage(usage)
        if prompt_tokens == 0 and completion_tokens == 0 and total_tokens == 0:
            return None

        try:
            pricing = get_model_pricing()
        except ValueError as exc:
            logger.warning(
                "LLM Token 单价配置非法，本次费用按 0 记录：%s",
                exc,
            )
            pricing = ModelPricing(
                input_price_per_1m=0.0,
                output_price_per_1m=0.0,
            )

        cost = calculate_cost(
            prompt_tokens,
            completion_tokens,
            pricing=pricing,
        )

        context = get_current_trace_context()
        span_id = context.span_id if context is not None else None
        node = context.node if context is not None else None

        normalized_model = (
            model.strip()
            if isinstance(model, str) and model.strip()
            else "unknown"
        )

        usage_id = uuid4().hex
        event: dict[str, Any] = {
            "usage_id": usage_id,
            "span_id": span_id,
            "node": node,
            "model": normalized_model,
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": total_tokens,
            "cost": cost,
            "latency_ms": _normalize_latency_ms(latency_ms),
        }
        session.add_usage_event(event)
        return usage_id
    except Exception as exc:  # noqa: BLE001 - 观测失败不得影响 LLM 调用
        logger.warning(
            "LLM 用量记录失败：%s: %s",
            type(exc).__name__,
            exc,
        )
        return None


# ---------------------------------------------------------------------------
# 查询与聚合
# ---------------------------------------------------------------------------


def _require_trace_id(trace_id: object) -> str:
    """校验并规范化 trace_id 为非空字符串。"""
    if not isinstance(trace_id, str) or not trace_id.strip():
        raise ValueError("trace_id 必须是非空字符串")
    return trace_id.strip()


def _connect_existing(db_path: str | Path | None) -> Any | None:
    """打开已存在的 DuckDB 连接；文件不存在时返回 None（不创建文件）。"""
    path = resolve_trace_db_path(db_path)
    if not path.is_file():
        return None
    return db_module.connect(path)


def _table_exists(conn: Any, table_name: str) -> bool:
    """判断 logs schema 下是否已存在指定表。"""
    count = conn.execute(
        "SELECT count(*) FROM information_schema.tables "
        "WHERE table_schema = 'logs' AND table_name = ?",
        [table_name],
    ).fetchone()[0]
    return bool(count)


def _fetch_usage_rows(conn: Any, trace_id: str) -> list[dict[str, Any]]:
    """按 trace_id 查询 logs.llm_usage 明细（按 seq 升序）。

    参数
    ----
    conn:
        已打开的 DuckDB 连接。
    trace_id:
        已规范化的 trace_id。

    返回
    ----
    list[dict[str, Any]]
        用量行字典列表；表不存在时返回空列表。

    说明
    ----
    只读取，不修改连接状态；行内 ``created_at`` 保持数据库返回的 datetime
    对象，调用方按需格式化。
    """
    if not _table_exists(conn, "llm_usage"):
        return []

    cursor = conn.execute(
        """
        SELECT
            usage_id,
            trace_id,
            seq,
            span_id,
            node,
            model,
            prompt_tokens,
            completion_tokens,
            total_tokens,
            cost,
            latency_ms,
            created_at
        FROM logs.llm_usage
        WHERE trace_id = ?
        ORDER BY seq ASC, usage_id ASC
        """,
        [trace_id],
    )
    columns = [description[0] for description in cursor.description]
    return [dict(zip(columns, row)) for row in cursor.fetchall()]


def _fetch_usage_rows_for_traces(
    conn: Any,
    trace_ids: Sequence[str],
) -> list[dict[str, Any]]:
    """批量查询一组 trace_id 的用量明细（按 trace_id、seq 排序）。"""
    if not trace_ids or not _table_exists(conn, "llm_usage"):
        return []

    placeholders = ", ".join(["?"] * len(trace_ids))
    cursor = conn.execute(
        f"""
        SELECT
            usage_id,
            trace_id,
            seq,
            span_id,
            node,
            model,
            prompt_tokens,
            completion_tokens,
            total_tokens,
            cost,
            latency_ms,
            created_at
        FROM logs.llm_usage
        WHERE trace_id IN ({placeholders})
        ORDER BY trace_id ASC, seq ASC, usage_id ASC
        """,
        list(trace_ids),
    )
    columns = [description[0] for description in cursor.description]
    return [dict(zip(columns, row)) for row in cursor.fetchall()]


def _trace_exists(conn: Any, trace_id: str) -> bool:
    """判断 logs.trace_run 中是否存在指定 trace_id。"""
    if not _table_exists(conn, "trace_run"):
        return False
    row = conn.execute(
        "SELECT 1 FROM logs.trace_run WHERE trace_id = ? LIMIT 1",
        [trace_id],
    ).fetchone()
    return row is not None


def _sum_records(
    records: Sequence[Mapping[str, Any]],
) -> tuple[int, int, int, float]:
    """汇总一组用量记录的 prompt / completion / total token 与费用。"""
    prompt_tokens = 0
    completion_tokens = 0
    total_tokens = 0
    cost = 0.0
    for record in records:
        prompt_tokens += int(record.get("prompt_tokens") or 0)
        completion_tokens += int(record.get("completion_tokens") or 0)
        total_tokens += int(record.get("total_tokens") or 0)
        cost += float(record.get("cost") or 0.0)
    return prompt_tokens, completion_tokens, total_tokens, round(
        cost,
        COST_DECIMALS,
    )


def _group_records(
    records: Sequence[Mapping[str, Any]],
    *,
    key_name: str,
    field: str,
) -> list[dict[str, Any]]:
    """按指定字段对用量记录分组统计 token 与费用。

    参数
    ----
    records:
        用量明细列表。
    key_name:
        输出分组项的键名（``node`` 或 ``model``）。
    field:
        分组依据字段名（``node`` 或 ``model``）。

    返回
    ----
    list[dict[str, Any]]
        每组包含 ``{key_name}``、``llm_calls``、``prompt_tokens``、
        ``completion_tokens``、``total_tokens``、``cost``；按 cost 降序、
        total_tokens 降序、名称升序排列，保证输出稳定。

    说明
    ----
    ``node`` 为 None（不在节点 span 内调用）时保留 None 作为分组键，
    由展示层格式化为占位文案。
    """
    groups: dict[Any, dict[str, Any]] = {}
    for record in records:
        key = record.get(field)
        group = groups.get(key)
        if group is None:
            group = {
                "llm_calls": 0,
                "prompt_tokens": 0,
                "completion_tokens": 0,
                "total_tokens": 0,
                "cost": 0.0,
            }
            groups[key] = group
        group["llm_calls"] += 1
        group["prompt_tokens"] += int(record.get("prompt_tokens") or 0)
        group["completion_tokens"] += int(
            record.get("completion_tokens") or 0
        )
        group["total_tokens"] += int(record.get("total_tokens") or 0)
        group["cost"] += float(record.get("cost") or 0.0)

    items: list[dict[str, Any]] = []
    for key, group in groups.items():
        items.append(
            {
                key_name: key,
                "llm_calls": group["llm_calls"],
                "prompt_tokens": group["prompt_tokens"],
                "completion_tokens": group["completion_tokens"],
                "total_tokens": group["total_tokens"],
                "cost": round(group["cost"], COST_DECIMALS),
            }
        )
    items.sort(
        key=lambda item: (
            -item["cost"],
            -item["total_tokens"],
            str(item[key_name] or ""),
        )
    )
    return items


def load_usage_records(
    trace_id: str,
    *,
    db_path: str | Path | None = None,
) -> list[dict[str, Any]]:
    """读取某次请求的全部 LLM 调用用量明细。

    参数
    ----
    trace_id:
        请求的 trace_id，必须是非空字符串。
    db_path:
        可选的 DuckDB 路径；None 时使用默认主库。文件或表不存在时返回
        空列表，不创建新数据库文件。

    返回
    ----
    list[dict[str, Any]]
        用量行字典列表，按 ``seq`` 升序排列。

    异常
    ----
    ValueError
        ``trace_id`` 不是非空字符串时抛出。
    """
    normalized = _require_trace_id(trace_id)
    conn = _connect_existing(db_path)
    if conn is None:
        return []
    try:
        return _fetch_usage_rows(conn, normalized)
    finally:
        conn.close()


def get_trace_usage(
    trace_id: str,
    *,
    db_path: str | Path | None = None,
) -> dict[str, Any] | None:
    """汇总单次请求的 Token 与费用。

    参数
    ----
    trace_id:
        请求的 trace_id，必须是非空字符串。
    db_path:
        可选的 DuckDB 路径；None 时使用默认主库。文件不存在时返回 None，
        不会创建数据库文件。

    返回
    ----
    dict[str, Any] | None
        请求不存在且没有任何用量行时返回 None；否则返回字典::

            {
                "trace_id": "...",
                "llm_calls": 2,
                "prompt_tokens": 130,
                "completion_tokens": 40,
                "total_tokens": 170,
                "cost": 0.001234,
                "by_node": [...],
                "by_model": [...],
                "records": [...],
            }

        ``by_node`` / ``by_model`` 按 cost 降序排列；``records`` 为原始明细
        （含 usage_id、seq、span_id、node、model、tokens、cost、latency_ms、
        created_at）。请求存在但没有 LLM 用量（例如在调用 LLM 前失败）时
        返回全 0 汇总，便于区分「请求不存在」与「请求无用量」。

    异常
    ----
    ValueError
        ``trace_id`` 不是非空字符串时抛出。
    """
    normalized = _require_trace_id(trace_id)
    conn = _connect_existing(db_path)
    if conn is None:
        return None
    try:
        records = _fetch_usage_rows(conn, normalized)
        has_trace = _trace_exists(conn, normalized)
        if not has_trace and not records:
            return None

        prompt_tokens, completion_tokens, total_tokens, cost = _sum_records(
            records
        )
        return {
            "trace_id": normalized,
            "llm_calls": len(records),
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": total_tokens,
            "cost": cost,
            "by_node": _group_records(
                records,
                key_name="node",
                field="node",
            ),
            "by_model": _group_records(
                records,
                key_name="model",
                field="model",
            ),
            "records": records,
        }
    finally:
        conn.close()


def _empty_summary() -> dict[str, Any]:
    """构造无数据时的汇总结构（totals 为 0，均值为 None）。"""
    return {
        "request_count": 0,
        "requests_with_usage": 0,
        "llm_calls": 0,
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "total_tokens": 0,
        "cost": 0.0,
        "average_cost_per_request": None,
        "average_cost_per_call": None,
        "average_tokens_per_request": None,
        "by_node": [],
        "by_model": [],
    }


def summarize_usage(
    limit: int = DEFAULT_USAGE_LIMIT,
    *,
    db_path: str | Path | None = None,
) -> dict[str, Any]:
    """汇总最近若干次请求的 Token 与费用统计。

    参数
    ----
    limit:
        统计最近多少条 ``logs.trace_run`` 请求，必须是正整数（拒绝 bool）。
    db_path:
        可选的 DuckDB 路径；None 时使用默认主库。文件或表不存在时返回
        空汇总，不创建新数据库文件。

    返回
    ----
    dict[str, Any]
        统计结果字典::

            {
                "request_count": 20,
                "requests_with_usage": 20,
                "llm_calls": 20,
                "prompt_tokens": 83108,
                "completion_tokens": 26157,
                "total_tokens": 109265,
                "cost": 0.123456,
                "average_cost_per_request": 0.006173,
                "average_cost_per_call": 0.006173,
                "average_tokens_per_request": 5463.25,
                "by_node": [...],
                "by_model": [...],
            }

        - ``request_count`` 是分母：最近 ``limit`` 条请求（含没有 LLM 用量的
          请求，按 0 计入）；
        - ``requests_with_usage`` 是其中有至少一条 ``llm_usage`` 记录的请求数；
        - ``average_cost_per_call`` 在 ``llm_calls == 0`` 时为 None；
        - 没有请求时 totals 为 0、三个 average 均为 None、``by_node`` /
          ``by_model`` 为空列表。

    异常
    ----
    ValueError
        ``limit`` 不是正整数（含 bool）时抛出。
    """
    if isinstance(limit, bool) or not isinstance(limit, int) or limit <= 0:
        raise ValueError("limit 必须是正整数")

    conn = _connect_existing(db_path)
    if conn is None:
        return _empty_summary()
    try:
        if not _table_exists(conn, "trace_run") or not _table_exists(
            conn,
            "llm_usage",
        ):
            return _empty_summary()

        cursor = conn.execute(
            """
            SELECT trace_id
            FROM logs.trace_run
            ORDER BY started_at DESC, trace_id DESC
            LIMIT ?
            """,
            [limit],
        )
        trace_ids = [row[0] for row in cursor.fetchall()]
        request_count = len(trace_ids)
        if request_count == 0:
            return _empty_summary()

        records = _fetch_usage_rows_for_traces(conn, trace_ids)
        prompt_tokens, completion_tokens, total_tokens, cost = _sum_records(
            records
        )
        llm_calls = len(records)
        requests_with_usage = len({record.get("trace_id") for record in records})

        return {
            "request_count": request_count,
            "requests_with_usage": requests_with_usage,
            "llm_calls": llm_calls,
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": total_tokens,
            "cost": cost,
            "average_cost_per_request": round(
                cost / request_count,
                COST_DECIMALS,
            ),
            "average_cost_per_call": (
                round(cost / llm_calls, COST_DECIMALS)
                if llm_calls
                else None
            ),
            "average_tokens_per_request": round(
                total_tokens / request_count,
                2,
            ),
            "by_node": _group_records(
                records,
                key_name="node",
                field="node",
            ),
            "by_model": _group_records(
                records,
                key_name="model",
                field="model",
            ),
        }
    finally:
        conn.close()


# ---------------------------------------------------------------------------
# 命令行展示
# ---------------------------------------------------------------------------


def _format_cost(value: Any) -> str:
    """把费用格式化为 6 位小数 + 单位；非法值显示 ``-``。"""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return "-"
    if not math.isfinite(float(value)):
        return "-"
    return f"{float(value):.{COST_DECIMALS}f} 元"


def _format_average_cost(value: Any) -> str:
    """把平均费用格式化；None 显示 ``-``。"""
    if value is None:
        return "-"
    return _format_cost(value)


def _format_average_tokens(value: Any) -> str:
    """把平均 token 格式化为 2 位小数；None 显示 ``-``。"""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return "-"
    if not math.isfinite(float(value)):
        return "-"
    return f"{float(value):.2f}"


def _format_node_label(value: Any) -> str:
    """把节点名格式化为展示文本；None 使用占位文案。"""
    if isinstance(value, str) and value.strip():
        return value
    return "（未归属节点）"


def _format_model_label(value: Any) -> str:
    """把模型名格式化为展示文本；None 使用占位文案。"""
    if isinstance(value, str) and value.strip():
        return value
    return "unknown"


def _format_group_lines(
    groups: Sequence[Mapping[str, Any]],
    *,
    key_name: str,
    formatter: Any,
) -> list[str]:
    """把 by_node / by_model 分组列表格式化为多行文本。"""
    if not groups:
        return ["（无）"]
    lines: list[str] = []
    for item in groups:
        label = formatter(item.get(key_name))
        lines.append(
            f"  - {label}: calls={item.get('llm_calls', 0)} | "
            f"prompt_tokens={item.get('prompt_tokens', 0)} | "
            f"completion_tokens={item.get('completion_tokens', 0)} | "
            f"total_tokens={item.get('total_tokens', 0)} | "
            f"费用={_format_cost(item.get('cost'))}"
        )
    return lines


def format_usage_detail(data: Mapping[str, Any]) -> str:
    """格式化单次请求的 Token / 成本明细输出。

    参数
    ----
    data:
        ``get_trace_usage()`` 返回的字典。

    返回
    ----
    str
        多行文本：请求汇总、按节点/按模型拆分与每次 LLM 调用明细。
    """
    records = data.get("records")
    record_list = (
        [item for item in records if isinstance(item, Mapping)]
        if isinstance(records, list)
        else []
    )

    lines = [
        f"Trace: {data.get('trace_id') or '-'}",
        (
            f"LLM 调用: {data.get('llm_calls', 0)} 次 | "
            f"prompt_tokens: {data.get('prompt_tokens', 0)} | "
            f"completion_tokens: {data.get('completion_tokens', 0)} | "
            f"total_tokens: {data.get('total_tokens', 0)} | "
            f"费用: {_format_cost(data.get('cost'))}"
        ),
        "按节点：",
    ]
    raw_by_node = data.get("by_node")
    by_node = raw_by_node if isinstance(raw_by_node, list) else []
    lines.extend(
        _format_group_lines(
            by_node,
            key_name="node",
            formatter=_format_node_label,
        )
    )
    lines.append("按模型：")
    raw_by_model = data.get("by_model")
    by_model = raw_by_model if isinstance(raw_by_model, list) else []
    lines.extend(
        _format_group_lines(
            by_model,
            key_name="model",
            formatter=_format_model_label,
        )
    )

    lines.append("调用明细：")
    if not record_list:
        lines.append("  （无）")
    for record in record_list:
        latency = record.get("latency_ms")
        latency_text = (
            f"{float(latency):.2f}ms"
            if isinstance(latency, (int, float))
            and not isinstance(latency, bool)
            and math.isfinite(float(latency))
            else "-"
        )
        lines.append(
            f"  {record.get('seq')}. [{_format_node_label(record.get('node'))}] "
            f"model={_format_model_label(record.get('model'))} | "
            f"tokens={record.get('total_tokens', 0)}"
            f"（prompt {record.get('prompt_tokens', 0)} / "
            f"completion {record.get('completion_tokens', 0)}） | "
            f"费用={_format_cost(record.get('cost'))} | "
            f"耗时={latency_text}"
        )
    return "\n".join(lines)


def format_usage_summary(data: Mapping[str, Any]) -> str:
    """格式化最近请求的 Token / 成本汇总输出。

    参数
    ----
    data:
        ``summarize_usage()`` 返回的字典。

    返回
    ----
    str
        多行文本；``request_count == 0`` 时返回 ``"暂无 Token 用量记录。"``。
    """
    request_count = data.get("request_count", 0)
    if not isinstance(request_count, int) or request_count <= 0:
        return "暂无 Token 用量记录。"

    lines = [
        f"Token/成本汇总（最近 {request_count} 次请求）：",
        (
            f"请求数: {request_count} | "
            f"有用量请求: {data.get('requests_with_usage', 0)} | "
            f"LLM 调用: {data.get('llm_calls', 0)}"
        ),
        (
            f"总 Token: {data.get('total_tokens', 0)}"
            f"（prompt: {data.get('prompt_tokens', 0)} / "
            f"completion: {data.get('completion_tokens', 0)}）"
        ),
        f"总成本: {_format_cost(data.get('cost'))}",
        (
            "单次平均成本: "
            f"{_format_average_cost(data.get('average_cost_per_request'))} | "
            "单次平均 Token: "
            f"{_format_average_tokens(data.get('average_tokens_per_request'))}"
        ),
        (
            "LLM 调用平均成本: "
            f"{_format_average_cost(data.get('average_cost_per_call'))}"
        ),
        "按节点：",
    ]
    raw_by_node = data.get("by_node")
    by_node = raw_by_node if isinstance(raw_by_node, list) else []
    lines.extend(
        _format_group_lines(
            by_node,
            key_name="node",
            formatter=_format_node_label,
        )
    )
    lines.append("按模型：")
    raw_by_model = data.get("by_model")
    by_model = raw_by_model if isinstance(raw_by_model, list) else []
    lines.extend(
        _format_group_lines(
            by_model,
            key_name="model",
            formatter=_format_model_label,
        )
    )
    return "\n".join(lines)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """解析 Token / 成本查询命令参数。

    参数
    ----
    argv:
        命令行参数列表（不含程序名）；None 时使用 ``sys.argv``。

    返回
    ----
    argparse.Namespace
        包含 ``command``、``db``，以及 ``summary`` 的 ``limit`` 或 ``show``
        的 ``trace_id`` 字段。
    """
    parser = argparse.ArgumentParser(
        prog="python -m app.observe.usage",
        description="ResearchLens Token/成本统计：查看单次请求与最近请求均值",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    summary_parser = subparsers.add_parser(
        "summary",
        help="汇总最近若干次请求的 Token 与费用均值",
    )
    summary_parser.add_argument(
        "--limit",
        type=int,
        default=DEFAULT_USAGE_LIMIT,
        help=f"统计最近多少条请求，默认 {DEFAULT_USAGE_LIMIT}",
    )
    summary_parser.add_argument(
        "--db",
        default=None,
        help="DuckDB 路径，默认 data/research_lens.duckdb",
    )

    show_parser = subparsers.add_parser(
        "show",
        help="查看指定 trace_id 的 Token 与费用明细",
    )
    show_parser.add_argument("trace_id", help="要查看的 trace_id")
    show_parser.add_argument(
        "--db",
        default=None,
        help="DuckDB 路径，默认 data/research_lens.duckdb",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    """Token / 成本统计命令行入口。

    参数
    ----
    argv:
        命令行参数列表（不含程序名）；None 时使用 ``sys.argv``。

    返回
    ----
    int
        - ``summary``：正常返回 0（无数据也返回 0）；参数错误返回 2；
        - ``show``：找到并打印返回 0，未找到或查询失败返回 1；参数错误返回 2。
    """
    args = parse_args(argv)

    if args.command == "summary":
        try:
            summary = summarize_usage(args.limit, db_path=args.db)
        except ValueError as exc:
            print(f"参数错误：{exc}", file=sys.stderr)
            return 2
        except Exception as exc:  # noqa: BLE001 - CLI 统一转换为退出码
            print(
                f"查询 Token 用量失败：{type(exc).__name__}: {exc}",
                file=sys.stderr,
            )
            return 1
        print(format_usage_summary(summary))
        return 0

    if args.command == "show":
        try:
            detail = get_trace_usage(args.trace_id, db_path=args.db)
        except ValueError as exc:
            print(f"参数错误：{exc}", file=sys.stderr)
            return 2
        except Exception as exc:  # noqa: BLE001 - CLI 统一转换为退出码
            print(
                f"查询 Token 用量失败：{type(exc).__name__}: {exc}",
                file=sys.stderr,
            )
            return 1
        if detail is None:
            print(f"未找到 Trace 用量：{args.trace_id}", file=sys.stderr)
            return 1
        print(format_usage_detail(detail))
        return 0

    print(f"未知命令：{args.command}", file=sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
