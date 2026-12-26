"""Trace 记录与工具审计持久化。

把一次 Agent 请求的完整链路（节点调用、工具调用、耗时、错误与脱敏摘要）
持久化到主库 DuckDB 的 ``logs`` schema，
供问题排查、性能分析与后续 Token / P95 统计复用。

存储表
------
- ``logs.trace_run``：一次图调用一条运行记录（问题、thread_id、状态、
  耗时、最终意图/校验/重试次数与异常信息）；
- ``logs.trace_span``：请求内每个节点 / 工具调用一条 span，记录顺序号、
  父子关系、状态、耗时、输入输出摘要与错误信息。

设计约定
--------
1. **入口显式开启**：``build_graph()`` 默认不写库；只有传入
   ``trace_enabled=True`` 或调用方显式进入 ``trace_session()`` 时才会记录。
   普通单测、检索评测与端到端评测不会产生 Trace 数据；FastAPI 应用可通过
   ``TRACE_ENABLED`` 配置显式开启，流式 ``/chat`` 请求由 ``TracedGraph.stream``
   统一采集；
2. **trace_id 贯通**：``TracedGraph.invoke() / stream() / astream() / ainvoke()``
   为每次调用生成 trace_id（或沿用调用方传入的 ``input["trace_id"]``），写入
   ``ResearchState.trace_id`` 并通过上下文变量传给工具守卫，让节点 span 与
   工具 span 归属同一条链路；
3. **旁路观测**：Trace 记录不能改变主流程结果。工具守卫记录 span 失败会被
   忽略；上下文退出时持久化失败只记录 warning，不覆盖业务结果或原始异常；
4. **摘要脱敏与截断**：节点输入/输出只保存摘要，工具参数复用工具守卫已
   脱敏、截断的参数；问题、错误信息与摘要 JSON 都有长度上限；不记录 API
   Key、``db_path`` 等敏感或本地部署细节；
5. **失败状态保留**：图执行异常时仍会持久化已产生的 span，run 状态记为
   ``error``，并保存异常类型与截断后的错误信息；流式消费者提前关闭迭代器
   视为正常结束，不标记错误；
6. **并发安全**：``TraceSession`` 内部使用可重入锁保护 span 分配、结束、
   用量事件与收尾；同一请求的并行分支可安全共享一个会话；
7. **保留清理**：Trace 表默认只追加；通过 ``cleanup_traces()`` 或命令行
   ``cleanup`` 子命令按天数和保留条数显式清理，不自动删除。

命令行
------
查询最近的 Trace、查看单条完整链路或清理历史记录::

    python -m app.observe.trace list
    python -m app.observe.trace list --limit 10 --db data/research_lens.duckdb
    python -m app.observe.trace show <trace_id>
    python -m app.observe.trace cleanup --older-than-days 30 --dry-run
    python -m app.observe.trace cleanup --keep-latest 200
"""

from __future__ import annotations

import argparse
import functools
import inspect
import json
import logging
import math
import sys
import threading
import time
from collections.abc import (
    AsyncIterator,
    Callable,
    Iterator,
    Mapping,
    Sequence,
)
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, TypeVar
from uuid import uuid4

from app.data import db as db_module

logger = logging.getLogger(__name__)

# 运行记录 / span 中长文本（问题、错误信息）的最大保存长度。
MAX_TRACE_TEXT_LENGTH = 2000

# 单个输入/输出摘要 JSON 的最大长度；超过后改存截断预览，避免 trace 表过大。
MAX_TRACE_SUMMARY_LENGTH = 4000

# 节点摘要中单个字符串值的最大长度。
_MAX_SUMMARY_TEXT_LENGTH = 200

# 摘要递归展开的最大深度；更深层的容器只保留类型与元素个数。
_MAX_SUMMARY_DEPTH = 2

# 摘要中单个容器最多保留的元素个数。
_MAX_SUMMARY_ITEMS = 10

# span 类型常量。
SPAN_KIND_NODE = "node"
SPAN_KIND_TOOL = "tool"

# run / span 通用状态常量；工具 span 还会使用工具守卫的
# invalid_arguments / timeout 状态。
STATUS_OK = "ok"
STATUS_ERROR = "error"

# 命令行 list 子命令的默认返回条数。
DEFAULT_LIST_LIMIT = 20

# 当前请求的 Trace 会话：由 trace_session() 设置，工具守卫在调用线程读取。
_current_session: ContextVar[TraceSession | None] = ContextVar(
    "researchlens_trace_session",
    default=None,
)

# 当前节点 span ID：由 trace_node 包装器设置，用于把工具 span 挂到所属节点下。
_current_span_id: ContextVar[str | None] = ContextVar(
    "researchlens_trace_span_id",
    default=None,
)

# Trace 落库串行锁：DuckDB 同一数据库文件只允许一个写事务；并发流式请求
# 同时持久化时，建表/ALTER 与 INSERT 可能触发 write-write conflict，因此
# 在进程内将 persist_trace 的写入阶段串行化。锁只包住落库，不包住图执行。
_persist_lock = threading.Lock()

# trace_node 包装器的泛型返回类型。
R = TypeVar("R")

__all__ = [
    "DEFAULT_LIST_LIMIT",
    "MAX_TRACE_SUMMARY_LENGTH",
    "MAX_TRACE_TEXT_LENGTH",
    "SPAN_KIND_NODE",
    "SPAN_KIND_TOOL",
    "STATUS_ERROR",
    "STATUS_OK",
    "TraceContext",
    "TraceSession",
    "TraceSpan",
    "TracedGraph",
    "cleanup_traces",
    "format_cleanup_result",
    "format_trace_detail",
    "format_trace_list",
    "get_current_session",
    "get_current_trace_context",
    "load_trace",
    "list_recent_traces",
    "main",
    "new_trace_id",
    "parse_args",
    "persist_trace",
    "record_tool_span",
    "trace_node",
    "trace_session",
]


# ---------------------------------------------------------------------------
# 通用工具函数
# ---------------------------------------------------------------------------


def _truncate_text(text: str, limit: int) -> str:
    """把文本截断到指定长度；发生截断时末尾保留 ``"..."``。

    参数
    ----
    text:
        原始文本。
    limit:
        返回文本的最大长度，必须为正整数。

    返回
    ----
    str
        长度不超过 ``limit`` 的文本；未超长时原样返回。
    """
    if len(text) <= limit:
        return text
    if limit <= 3:
        return text[:limit]
    return text[: limit - 3] + "..."


def _elapsed_ms(started_perf: float) -> float:
    """计算从 ``time.perf_counter()`` 起点到当前的毫秒耗时（保留 3 位小数）。"""
    return round((time.perf_counter() - started_perf) * 1000.0, 3)


def new_trace_id() -> str:
    """生成一次请求的 trace_id。

    返回
    ----
    str
        格式为 ``YYYYMMDD_HHMMSS_<8位随机十六进制>``，例如
        ``20261225_101530_9f3a1c2b``。时间前缀便于人工定位，随机串避免
        同一秒内的多次调用冲突。

    说明
    ----
    与 ``app.data.load_log.new_batch_id`` 保持相同的可读格式约定。
    """
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    return f"{timestamp}_{uuid4().hex[:8]}"


def resolve_trace_db_path(db_path: str | Path | None = None) -> Path:
    """解析 Trace 使用的 DuckDB 路径。

    参数
    ----
    db_path:
        显式指定的数据库路径；传 None 时读取 ``app.data.db.DEFAULT_DB_PATH``
        （动态读取模块属性，便于测试替换默认库路径）。

    返回
    ----
    Path
        解析后的数据库文件路径。
    """
    if db_path is None:
        return Path(db_module.DEFAULT_DB_PATH)
    return Path(db_path)


# ---------------------------------------------------------------------------
# 摘要脱敏（节点输入/输出）
# ---------------------------------------------------------------------------


def _sanitize_summary_value(value: Any, depth: int = 0) -> Any:
    """把节点状态/输出值转换为可 JSON 序列化且长度受控的摘要值。

    参数
    ----
    value:
        任意状态值，可能是字符串、数值、容器、LangGraph 指令对象等。
    depth:
        当前递归深度；达到 ``_MAX_SUMMARY_DEPTH`` 后容器只保留类型与长度。

    返回
    ----
    Any
        JSON 安全的摘要值：基础类型原样保留（非有限 float 转字符串），
        字符串截断到 200 字符，Mapping / list / tuple / set 限制元素数量
        并递归处理，其他对象转为截断后的 ``repr`` 文本。

    说明
    ----
    该函数不抛异常，保证 Trace 记录不会因状态里出现自定义对象而失败。
    """
    if value is None or isinstance(value, (bool, int)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else repr(value)
    if isinstance(value, str):
        return _truncate_text(value, _MAX_SUMMARY_TEXT_LENGTH)

    if depth >= _MAX_SUMMARY_DEPTH:
        if isinstance(value, Mapping):
            return f"<dict len={len(value)}>"
        if isinstance(value, (list, tuple, set, frozenset)):
            return f"<list len={len(value)}>"
        return _truncate_text(repr(value), _MAX_SUMMARY_TEXT_LENGTH)

    if isinstance(value, Mapping):
        sanitized: dict[str, Any] = {}
        for index, (key, item) in enumerate(value.items()):
            if index >= _MAX_SUMMARY_ITEMS:
                break
            sanitized[str(key)] = _sanitize_summary_value(item, depth + 1)
        if len(value) > _MAX_SUMMARY_ITEMS:
            sanitized["..."] = f"已截断，原共 {len(value)} 项"
        return sanitized

    if isinstance(value, (list, tuple, set, frozenset)):
        items = list(value)
        sanitized_items = [
            _sanitize_summary_value(item, depth + 1)
            for item in items[:_MAX_SUMMARY_ITEMS]
        ]
        if len(items) > _MAX_SUMMARY_ITEMS:
            sanitized_items.append(f"...已截断，原共 {len(items)} 项")
        return sanitized_items

    return _truncate_text(repr(value), _MAX_SUMMARY_TEXT_LENGTH)


def _sanitize_summary(summary: Any) -> Any:
    """对摘要对象做脱敏；None 保持 None。"""
    if summary is None:
        return None
    return _sanitize_summary_value(summary, 0)


def _summary_to_json(summary: Any) -> str | None:
    """把摘要对象序列化为 JSON 文本，并在超长时改为截断预览。

    参数
    ----
    summary:
        已脱敏的摘要对象；None 返回 None。

    返回
    ----
    str | None
        可直接写入 ``VARCHAR`` 列的 JSON 文本。超过
        ``MAX_TRACE_SUMMARY_LENGTH`` 时返回包含 ``truncated`` 与
        ``preview`` 的合法 JSON 对象，保证 ``json.loads`` 始终可用。
    """
    if summary is None:
        return None
    try:
        text = json.dumps(
            summary,
            ensure_ascii=False,
            default=str,
            allow_nan=False,
        )
    except (TypeError, ValueError):
        fallback = {
            "summary": _truncate_text(repr(summary), MAX_TRACE_TEXT_LENGTH),
        }
        text = json.dumps(fallback, ensure_ascii=False)
    if len(text) > MAX_TRACE_SUMMARY_LENGTH:
        preview = text[: MAX_TRACE_SUMMARY_LENGTH - 80]
        text = json.dumps(
            {"truncated": True, "preview": preview},
            ensure_ascii=False,
        )
    return text


def _parse_summary_json(text: Any) -> Any:
    """把数据库中的摘要 TEXT 还原为对象。

    参数
    ----
    text:
        ``input_summary`` / ``output_summary`` 列的原始值，可能为 None、
        JSON 字符串或历史遗留的非 JSON 文本。

    返回
    ----
    Any
        None、解析后的对象；解析失败时原样返回字符串。
    """
    if text is None:
        return None
    if not isinstance(text, str):
        return text
    try:
        return json.loads(text)
    except (TypeError, ValueError):
        return text


def _summarize_state(state: Any) -> dict[str, Any]:
    """提取节点执行前状态的摘要，用于写入节点 span 的 ``input_summary``。

    参数
    ----
    state:
        节点读取到的共享状态；非 Mapping 时返回空字典。

    返回
    ----
    dict[str, Any]
        摘要字段包括：问题、意图、公司代码、时间口径、重试/校验状态、
        usage、计划工具列表、答案长度，以及 docs / citations /
        tool_results / notices / messages 等集合的元素个数。只保存定位
        问题所需的最小信息，不保存完整公告原文或完整答案。
    """
    if not isinstance(state, Mapping):
        return {}

    summary: dict[str, Any] = {}
    for key in (
        "question",
        "intent",
        "code",
        "codes",
        "time_scope",
        "retry_count",
        "retry_target",
        "verify_passed",
        "verify_errors",
        "usage",
    ):
        if key in state:
            summary[key] = _sanitize_summary_value(state[key], 0)

    for key in ("plan", "docs", "citations", "tool_results", "notices", "messages"):
        value = state.get(key)
        if isinstance(value, (list, tuple)):
            summary[f"{key}_count"] = len(value)

    plan = state.get("plan")
    if isinstance(plan, (list, tuple)):
        summary["plan_tools"] = [
            step.get("tool")
            for step in plan
            if isinstance(step, Mapping) and step.get("tool")
        ]

    answer = state.get("answer")
    if isinstance(answer, str):
        summary["answer_length"] = len(answer)

    return summary


def _summarize_node_output(update: Any) -> dict[str, Any]:
    """提取节点增量返回值的摘要，用于写入节点 span 的 ``output_summary``。

    参数
    ----
    update:
        节点函数返回的增量字典。

    返回
    ----
    dict[str, Any]
        摘要后的增量：``answer`` 只保留长度与 200 字符预览；``messages``
        只保留条目数；其余字段按通用脱敏规则处理（如 verify 的
        ``verify_passed / verify_errors / retry_target`` 会完整保留）。
    """
    if not isinstance(update, Mapping):
        return {"value": _sanitize_summary_value(update, 0)}

    summary: dict[str, Any] = {}
    for key, value in update.items():
        key_text = str(key)
        if key_text == "answer" and isinstance(value, str):
            summary["answer_length"] = len(value)
            summary["answer_preview"] = _truncate_text(
                value,
                _MAX_SUMMARY_TEXT_LENGTH,
            )
        elif key_text == "messages" and isinstance(value, (list, tuple)):
            summary["messages_count"] = len(value)
        else:
            summary[key_text] = _sanitize_summary_value(value, 0)
    return summary


# ---------------------------------------------------------------------------
# Trace 数据结构与会话
# ---------------------------------------------------------------------------


@dataclass
class TraceSpan:
    """一条节点或工具调用的链路明细。

    属性
    ----
    span_id:
        span 唯一 ID。
    trace_id:
        所属请求的 trace_id。
    seq:
        本次请求内的顺序号，从 1 开始，用于稳定排序。
    kind:
        span 类型：``node`` / ``tool``。
    name:
        节点名（如 router / retrieve / act / verify）或工具函数名。
    status:
        节点为 ok / error；工具为 ok / invalid_arguments / timeout / error。
    started_at:
        span 开始时间。
    finished_at:
        span 结束时间；尚未结束时为 None。
    duration_ms:
        耗时（毫秒）；尚未结束时为 None。
    parent_span_id:
        父 span ID；顶层节点为 None，工具 span 指向所属节点 span。
    input_summary:
        输入摘要（节点状态摘要或工具脱敏参数），内存中为 Python 对象，
        持久化时序列化为 JSON 文本。
    output_summary:
        输出摘要（节点增量摘要或工具补充信息）。
    error_type:
        失败时的异常类名。
    error_message:
        失败时的异常信息（已截断）。
    """

    span_id: str
    trace_id: str
    seq: int
    kind: str
    name: str
    status: str
    started_at: datetime
    finished_at: datetime | None = None
    duration_ms: float | None = None
    parent_span_id: str | None = None
    input_summary: Any = None
    output_summary: Any = None
    error_type: str | None = None
    error_message: str | None = None


@dataclass(frozen=True)
class TraceContext:
    """当前执行上下文关联的 Trace 信息。

    属性
    ----
    trace_id:
        当前请求的 trace_id。
    span_id:
        当前正在执行的节点 span ID；不在节点 span 内时为 None。
    node:
        当前节点名（如 router / compose / prepare_turn）；不在节点 span
        内时为 None。
    """

    trace_id: str
    span_id: str | None = None
    node: str | None = None


class TraceSession:
    """一次请求的 Trace 收集器。

    参数
    ----
    trace_id:
        本次请求的 trace_id，由 ``TracedGraph`` 或 ``trace_session`` 传入。
    thread_id:
        会话 ID（LangGraph thread_id），可为 None。
    question:
        本轮用户问题；超长会截断。
    db_path:
        持久化目标 DuckDB 路径；为 None 时在持久化时解析默认主库路径。

    说明
    ----
    - ``TraceSession`` 只负责在内存中收集 run 元数据与 span，不主动写库；
      持久化由 ``persist_trace(session)`` 完成（``trace_session`` 退出时自动
      调用）；
    - ``start_span`` / ``end_span`` 供节点包装器与工具守卫使用；
      ``finish`` 保证幂等，并会把未正常结束的 span 标记为当前 run 状态；
    - 会话内部使用可重入锁保护 span 分配、结束、用量事件与收尾操作：并行
      分支或工具调用线程可以共享同一个会话，``seq`` 在锁内分配以保证唯一
      连续；``seq`` 表示 span 开始顺序，不承诺与结束顺序一致。
    """

    def __init__(
        self,
        *,
        trace_id: str,
        thread_id: str | None = None,
        question: str | None = None,
        db_path: str | Path | None = None,
    ) -> None:
        """初始化一次 Trace 收集会话。"""
        # 可重入锁：保护 spans / usage_events 列表与编号分配；收尾操作
        # 可能间接读取索引，使用 RLock 避免同线程重入死锁。
        self._lock = threading.RLock()
        self.trace_id = trace_id
        self.thread_id = thread_id
        self.question = (
            _truncate_text(question, MAX_TRACE_TEXT_LENGTH)
            if isinstance(question, str)
            else None
        )
        self.db_path = db_path

        # run 级结果字段：默认视为执行成功，异常时由 mark_error() 更新。
        self.status = STATUS_OK
        self.intent: str | None = None
        self.verify_passed: bool | None = None
        self.retry_count: int | None = None
        self.error_type: str | None = None
        self.error_message: str | None = None

        # 时间与耗时：wall time 用于落库时间戳，perf_counter 用于精确耗时。
        self.started_at = datetime.now()
        self.finished_at: datetime | None = None
        self.duration_ms: float | None = None
        self._started_perf = time.perf_counter()

        # span 列表与索引；_open_started 保存未结束 span 的起始时间。
        self.spans: list[TraceSpan] = []
        self._span_index: dict[str, TraceSpan] = {}
        self._open_started: dict[str, tuple[datetime, float]] = {}

        # LLM 调用用量事件列表：由可观测层通过 add_usage_event() 追加，
        # 退出请求时与 run/spans 一并写入 logs.llm_usage。
        self.usage_events: list[dict[str, Any]] = []

    def start_span(
        self,
        *,
        kind: str,
        name: str,
        parent_span_id: str | None = None,
        input_summary: Any = None,
        started_at: datetime | None = None,
    ) -> str:
        """开始一个 span 并返回其 span_id。

        参数
        ----
        kind:
            span 类型，约定为 ``node`` / ``tool``，必须是非空字符串。
        name:
            节点名或工具名，必须是非空字符串。
        parent_span_id:
            父 span ID；顶层节点不传，工具 span 传当前节点 span_id。
        input_summary:
            输入摘要；会在内存中做脱敏截断，持久化时再序列化为 JSON。
        started_at:
            可选的显式开始时间；工具 span 根据耗时反推开始时间时使用，
            不传时使用当前时间。

        返回
        ----
        str
            新 span 的唯一 ID（32 位十六进制）。

        异常
        ----
        ValueError
            ``kind`` 或 ``name`` 不是非空字符串时抛出。
        """
        if not isinstance(kind, str) or not kind.strip():
            raise ValueError("span kind 必须是非空字符串")
        if not isinstance(name, str) or not name.strip():
            raise ValueError("span name 必须是非空字符串")

        # 编号分配、列表追加与索引写入必须在同一把锁内完成，保证并行
        # 分支下 seq 唯一且连续。
        with self._lock:
            span_id = uuid4().hex
            wall_started = (
                started_at if started_at is not None else datetime.now()
            )
            seq = len(self.spans) + 1
            span = TraceSpan(
                span_id=span_id,
                trace_id=self.trace_id,
                seq=seq,
                kind=kind,
                name=name,
                status="running",
                started_at=wall_started,
                parent_span_id=parent_span_id,
                input_summary=_sanitize_summary(input_summary),
            )
            self.spans.append(span)
            self._span_index[span_id] = span
            self._open_started[span_id] = (wall_started, time.perf_counter())
            return span_id

    def end_span(
        self,
        span_id: str,
        *,
        status: str = STATUS_OK,
        output_summary: Any = None,
        error: BaseException | None = None,
        duration_ms: float | None = None,
    ) -> None:
        """结束一个已开始的 span 并写入状态、摘要与错误信息。

        参数
        ----
        span_id:
            ``start_span`` 返回的 span ID；不存在时静默忽略（避免观测路径
            影响主流程）。
        status:
            span 状态；节点取 ok / error，工具取工具守卫状态。
        output_summary:
            输出摘要；会做脱敏截断。
        error:
            对应的异常对象；不为 None 时记录异常类名与截断后的消息。
        duration_ms:
            显式耗时（毫秒）；不传时按 ``time.perf_counter()`` 计算。

        返回
        ----
        None
        """
        with self._lock:
            span = self._span_index.get(span_id)
            if span is None or span.finished_at is not None:
                return

            _, started_perf = self._open_started.pop(
                span_id,
                (span.started_at, time.perf_counter()),
            )
            span.finished_at = datetime.now()
            if duration_ms is None:
                span.duration_ms = _elapsed_ms(started_perf)
            else:
                span.duration_ms = round(max(float(duration_ms), 0.0), 3)
            span.status = status
            span.output_summary = _sanitize_summary(output_summary)
            if error is not None:
                span.error_type = type(error).__name__
                error_text = str(error).strip() or span.error_type
                span.error_message = _truncate_text(
                    error_text,
                    MAX_TRACE_TEXT_LENGTH,
                )

    def span_name(self, span_id: str | None) -> str | None:
        """按 span_id 查询 span 名称，供上下文读取节点归属。

        参数
        ----
        span_id:
            span 唯一 ID；None 或不存在时返回 None。

        返回
        ----
        str | None
            span 的 ``name``（节点名或工具名）；找不到时返回 None。
        """
        if not isinstance(span_id, str) or not span_id:
            return None
        with self._lock:
            span = self._span_index.get(span_id)
            return span.name if span is not None else None

    def add_usage_event(self, event: Mapping[str, Any]) -> int:
        """追加一条 LLM 调用用量事件，返回本次请求内的调用顺序号。

        参数
        ----
        event:
            LLM 调用用量事件字典，通常包含 usage_id、span_id、node、model、
            prompt_tokens、completion_tokens、total_tokens、cost、latency_ms。

        返回
        ----
        int
            本次请求内的调用顺序号（从 1 开始）。

        说明
        ----
        - 事件会被浅拷贝后保存，调用方后续修改原字典不会影响已收集数据；
        - trace_id 与 seq 由会话统一写入/分配，usage_id 缺失时生成兜底值；
        - 只收集在内存中，持久化由 ``persist_trace()`` 与 run/spans 一并完成；
        - 编号分配与列表追加在会话锁内完成，多线程并发调用不会产生重复 seq。
        """
        with self._lock:
            payload = dict(event)
            payload["trace_id"] = self.trace_id
            payload.setdefault("usage_id", uuid4().hex)
            seq = len(self.usage_events) + 1
            payload["seq"] = seq
            self.usage_events.append(payload)
            return seq

    def snapshot(self) -> tuple[list[TraceSpan], list[dict[str, Any]]]:
        """返回 spans 与 usage_events 的浅拷贝快照，供持久化安全遍历。

        返回
        ----
        tuple[list[TraceSpan], list[dict[str, Any]]]
            ``(spans, usage_events)`` 副本；列表顺序与收集顺序一致。
        """
        with self._lock:
            return list(self.spans), [dict(event) for event in self.usage_events]

    def record_result(self, result: Any) -> None:
        """从图执行完成后的最终状态中补充 run 级结果字段。

        参数
        ----
        result:
            ``graph.invoke()`` 返回的最终状态；非 Mapping 时忽略。

        说明
        ----
        - ``intent``：最终意图分类；
        - ``verify_passed``：最终校验结果；
        - ``retry_count``：本轮重试次数；
        - 若初始化时未拿到问题（例如非 Mapping 输入），尝试从结果补全。
        """
        if not isinstance(result, Mapping):
            return
        with self._lock:
            intent = result.get("intent")
            self.intent = intent if isinstance(intent, str) else None

            if "verify_passed" in result:
                self.verify_passed = bool(result.get("verify_passed"))

            retry_count = result.get("retry_count")
            if isinstance(retry_count, int) and not isinstance(retry_count, bool):
                self.retry_count = retry_count
            else:
                self.retry_count = None

            if self.question is None:
                raw_question = result.get("question")
                if isinstance(raw_question, str):
                    self.question = _truncate_text(
                        raw_question,
                        MAX_TRACE_TEXT_LENGTH,
                    )

    def mark_error(self, error: BaseException) -> None:
        """把本次 run 标记为执行失败并保存异常信息。

        参数
        ----
        error:
            导致图执行失败的异常对象；空消息时用异常类名兜底。
        """
        with self._lock:
            self.status = STATUS_ERROR
            self.error_type = type(error).__name__
            error_text = str(error).strip() or self.error_type
            self.error_message = _truncate_text(
                error_text,
                MAX_TRACE_TEXT_LENGTH,
            )

    def finish(self) -> None:
        """结束本次 run 并计算耗时；多次调用幂等。

        说明
        ----
        - 若还有未结束的 span（例如手动开始后异常退出），会一并关闭：
          run 失败时标记为 error 并带上 run 的错误信息，run 成功时标记为 ok；
        - ``duration_ms`` 使用 ``perf_counter`` 计算，不受系统时钟调整影响；
        - 收尾在会话锁内执行，多个线程并发调用也只会生效一次。
        """
        with self._lock:
            if self.finished_at is not None:
                return

            finished_wall = datetime.now()
            for span in self.spans:
                if span.finished_at is not None:
                    continue
                _, started_perf = self._open_started.pop(
                    span.span_id,
                    (span.started_at, time.perf_counter()),
                )
                span.finished_at = finished_wall
                span.duration_ms = _elapsed_ms(started_perf)
                span.status = (
                    STATUS_ERROR if self.status == STATUS_ERROR else STATUS_OK
                )
                if self.status == STATUS_ERROR and span.error_type is None:
                    span.error_type = self.error_type
                    span.error_message = self.error_message

            self.finished_at = finished_wall
            self.duration_ms = _elapsed_ms(self._started_perf)


# ---------------------------------------------------------------------------
# 上下文变量与节点 / 工具 span 包装
# ---------------------------------------------------------------------------


def get_current_session() -> TraceSession | None:
    """返回当前上下文中的 TraceSession；未开启 Trace 时返回 None。"""
    return _current_session.get()


def get_current_trace_context() -> TraceContext | None:
    """返回当前执行上下文的 trace_id 与当前节点 span 信息。

    返回
    ----
    TraceContext | None
        当前没有 Trace 会话时返回 None；有会话时返回 trace_id 以及当前
        节点 span 的 span_id / node（不在节点 span 内时后两者为 None）。

    说明
    ----
    供 LLM 用量记录等可观测模块读取当前请求与节点归属，不需要把 Trace
    信息逐层传参；只在当前同步执行上下文内有效。
    """
    session = _current_session.get()
    if session is None:
        return None

    span_id = _current_span_id.get()
    node: str | None = session.span_name(span_id)
    return TraceContext(trace_id=session.trace_id, span_id=span_id, node=node)


@contextmanager
def trace_session(
    *,
    trace_id: str | None = None,
    thread_id: str | None = None,
    question: str | None = None,
    db_path: str | Path | None = None,
) -> Iterator[TraceSession]:
    """进入一个 Trace 会话上下文，退出时自动结束并持久化。

    参数
    ----
    trace_id:
        指定 trace_id；传 None 时自动生成。显式传入时必须是去除首尾空白后
        非空的字符串。
    thread_id:
        可选的会话 ID；非字符串时按 None 处理。
    question:
        可选的本轮用户问题。
    db_path:
        Trace 持久化目标 DuckDB 路径；为 None 时使用默认主库。

    生成
    ----
    TraceSession
        当前会话对象；上下文中可通过 ``start_span`` / ``end_span`` 手动
        记录 span，或直接使用 ``trace_node`` 包装节点、调用带 ``tool_guard``
        的工具。

    异常
    ----
    ValueError
        ``trace_id`` 显式传入但不是非空字符串时抛出。
    BaseException
        上下文内抛出的原始异常会原样继续抛出；持久化失败只记录 warning，
        不会覆盖原始异常。

    说明
    ----
    - 正常退出时 run 状态保持 ``ok``；异常退出时自动 ``mark_error``，
      再持久化已收集到的部分链路，便于定位失败发生在哪个节点；
    - 所有持久化异常都会被吞掉并写入 ``app.observe.trace`` logger 的
      warning，保证观测能力是旁路，不改变调用方结果。
    """
    if trace_id is not None:
        if not isinstance(trace_id, str) or not trace_id.strip():
            raise ValueError("trace_id 必须是非空字符串")
        resolved_trace_id = trace_id.strip()
    else:
        resolved_trace_id = new_trace_id()

    session = TraceSession(
        trace_id=resolved_trace_id,
        thread_id=thread_id if isinstance(thread_id, str) else None,
        question=question,
        db_path=db_path,
    )
    token = _current_session.set(session)
    try:
        try:
            yield session
        except GeneratorExit:
            # 流式消费者提前关闭生成器（break/close/aclose）并不是执行失败：
            # 按正常结束收尾并持久化已收集的链路，再把 GeneratorExit 继续
            # 抛给生成器协议，避免被误记为 error。
            session.finish()
            _persist_session_safely(session)
            raise
        except BaseException as exc:
            session.mark_error(exc)
            session.finish()
            _persist_session_safely(session)
            raise
        else:
            session.finish()
            _persist_session_safely(session)
    finally:
        _current_session.reset(token)


def _persist_session_safely(session: TraceSession) -> None:
    """尽力持久化 Trace；任何异常只记录 warning，不影响主流程。"""
    try:
        persist_trace(session)
    except Exception as exc:  # noqa: BLE001 - 观测失败不得影响业务结果
        logger.warning(
            "Trace 持久化失败（trace_id=%s）：%s: %s",
            session.trace_id,
            type(exc).__name__,
            exc,
        )


def trace_node(
    name: str,
    node_fn: Callable[[Any], R],
) -> Callable[[Any], R]:
    """把节点函数包装为带 span 记录的版本。

    参数
    ----
    name:
        节点名（写入 span.name，例如 router / retrieve / act / verify）。
    node_fn:
        原节点函数，接收共享状态并返回增量字典。

    返回
    ----
    Callable[[Any], R]
        包装后的节点函数；使用 ``functools.wraps`` 保留原函数元信息。

    说明
    ----
    - 当前上下文没有 ``TraceSession`` 时直接调用原函数，不产生额外开销；
    - 有会话时为本次节点执行创建 ``kind=node`` 的 span，并在执行期间把
      span_id 写入上下文变量，工具守卫据此把 tool span 挂到该节点下；
    - 节点抛出异常时 span 记为 ``status=error`` 并记录异常信息，随后原样
      抛出异常，不改变节点原有异常语义；
    - 仅支持同步节点（当前工作流所有节点均为同步函数）。
    """

    @functools.wraps(node_fn)
    def wrapped(state: Any) -> R:
        """带 Trace span 记录的节点执行入口。"""
        session = _current_session.get()
        if session is None:
            return node_fn(state)

        span_id = session.start_span(
            kind=SPAN_KIND_NODE,
            name=name,
            parent_span_id=None,
            input_summary=_summarize_state(state),
        )
        token = _current_span_id.set(span_id)
        try:
            update = node_fn(state)
        except BaseException as exc:
            # 先把异常写入 span，再原样抛出给 LangGraph / 调用方。
            session.end_span(span_id, status=STATUS_ERROR, error=exc)
            raise
        else:
            session.end_span(
                span_id,
                status=STATUS_OK,
                output_summary=_summarize_node_output(update),
            )
            return update
        finally:
            _current_span_id.reset(token)

    return wrapped


def record_tool_span(
    *,
    tool: str,
    status: str,
    duration_ms: float,
    arguments: Mapping[str, Any] | None = None,
    timeout_seconds: float | None = None,
    error: BaseException | None = None,
) -> str | None:
    """在当前 Trace 会话中记录一条工具调用 span。

    参数
    ----
    tool:
        工具函数名。
    status:
        工具守卫状态：ok / invalid_arguments / timeout / error。
    duration_ms:
        工具调用耗时（毫秒）。
    arguments:
        工具守卫已脱敏、截断后的参数摘要。
    timeout_seconds:
        本次调用使用的超时上限（秒）。
    error:
        失败时的异常对象；成功时为 None。

    返回
    ----
    str | None
        成功记录的 span_id；当前没有 Trace 会话或记录过程中出现异常时
        返回 None。

    说明
    ----
    - 由 ``app.tools.guard`` 在输出审计日志时调用；父 span 取当前节点
      span（若存在），从而把工具调用挂到 retrieve / act 等节点下；
    - 本函数是旁路观测入口，任何异常都在内部吞掉，绝不影响工具返回值。
    """
    session = _current_session.get()
    if session is None:
        return None

    try:
        duration_value = float(duration_ms)
        if not math.isfinite(duration_value) or duration_value < 0:
            duration_value = 0.0
        finished_at = datetime.now()
        started_at = finished_at - timedelta(milliseconds=duration_value)
        input_summary: dict[str, Any] = {
            "arguments": _sanitize_summary(dict(arguments or {})),
        }
        if timeout_seconds is not None:
            input_summary["timeout_seconds"] = timeout_seconds
        span_id = session.start_span(
            kind=SPAN_KIND_TOOL,
            name=str(tool),
            parent_span_id=_current_span_id.get(),
            input_summary=input_summary,
            started_at=started_at,
        )
        session.end_span(
            span_id,
            status=str(status),
            error=error,
            duration_ms=duration_value,
        )
        return span_id
    except Exception:  # noqa: BLE001 - 审计是旁路能力，失败不得影响工具主流程
        return None


# ---------------------------------------------------------------------------
# 持久化与查询
# ---------------------------------------------------------------------------


def persist_trace(
    session: TraceSession,
    *,
    db_path: str | Path | None = None,
) -> None:
    """把一次 Trace 会话写入 DuckDB 的 ``logs`` schema。

    写入内容：
    - ``logs.trace_run``：一次请求的 run 摘要；
    - ``logs.trace_span``：节点 / 工具 span 明细；
    - ``logs.llm_usage``：本次请求内收集到的 LLM 调用 token / 费用事件
      （``session.usage_events`` 非空时写入）。

    参数
    ----
    session:
        待持久化的 ``TraceSession``；未结束时本函数会先调用 ``finish()``。
    db_path:
        目标数据库路径；传 None 时优先使用 ``session.db_path``，仍为空则
        使用默认主库 ``data/research_lens.duckdb``。

    异常
    ----
    duckdb.Error / OSError 等
        建表或写入失败时向上抛出；由 ``trace_session`` 统一吞掉并记录
        warning，也可由调用方自行决定如何处理。

    说明
    ----
    - 写入前调用 ``ensure_trace_schema``（以及有用量事件时的
      ``ensure_usage_schema``），已有的旧主库会自动补建相关表；
    - 同一 trace_id 重复持久化会触发主键冲突，保留历史记录不覆盖；
    - run、span 与 LLM 用量使用同一个连接顺序写入，连接在 finally 中关闭。
    """
    session.finish()
    # 在会话锁内取 spans / usage_events 快照，避免持久化遍历期间被并行
    # 分支的迟到写入修改列表。
    spans, usage_events = session.snapshot()
    target = resolve_trace_db_path(
        db_path if db_path is not None else session.db_path
    )
    # 进程内写锁：DuckDB 同一时刻只支持一个写事务，并发请求同时落 Trace
    # 时串行写入，避免 write-write conflict 导致其中一条 Trace 丢失。
    with _persist_lock:
        conn = db_module.connect(target)
        try:
            db_module.ensure_trace_schema(conn)
            conn.execute(
                """
                INSERT INTO logs.trace_run (
                    trace_id,
                    thread_id,
                    question,
                    status,
                    intent,
                    verify_passed,
                    retry_count,
                    duration_ms,
                    error_type,
                    error_message,
                    started_at,
                    finished_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    session.trace_id,
                    session.thread_id,
                    session.question,
                    session.status,
                    session.intent,
                    session.verify_passed,
                    session.retry_count,
                    session.duration_ms,
                    session.error_type,
                    session.error_message,
                    session.started_at,
                    session.finished_at,
                ],
            )

            if spans:
                rows = [
                    [
                        span.span_id,
                        span.trace_id,
                        span.seq,
                        span.parent_span_id,
                        span.kind,
                        span.name,
                        span.status,
                        span.started_at,
                        span.finished_at,
                        span.duration_ms,
                        _summary_to_json(span.input_summary),
                        _summary_to_json(span.output_summary),
                        span.error_type,
                        span.error_message,
                    ]
                    for span in spans
                ]
                conn.executemany(
                    """
                    INSERT INTO logs.trace_span (
                        span_id,
                        trace_id,
                        seq,
                        parent_span_id,
                        kind,
                        name,
                        status,
                        started_at,
                        finished_at,
                        duration_ms,
                        input_summary,
                        output_summary,
                        error_type,
                        error_message
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    rows,
                )

            if usage_events:
                db_module.ensure_usage_schema(conn)
                usage_rows = [
                    [
                        event.get("usage_id"),
                        event.get("trace_id", session.trace_id),
                        event.get("seq"),
                        event.get("span_id"),
                        event.get("node"),
                        event.get("model", "unknown"),
                        event.get("prompt_tokens", 0),
                        event.get("completion_tokens", 0),
                        event.get("total_tokens", 0),
                        event.get("cost", 0.0),
                        event.get("latency_ms"),
                    ]
                    for event in usage_events
                ]
                conn.executemany(
                    """
                    INSERT INTO logs.llm_usage (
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
                        latency_ms
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    usage_rows,
                )
        finally:
            conn.close()


def _connect_existing_trace_db(
    db_path: str | Path | None,
) -> Any | None:
    """打开已存在的 Trace 数据库连接；文件或 trace_run 表不存在时返回 None。

    参数
    ----
    db_path:
        可选的数据库路径；None 时使用默认主库路径（动态读取）。

    返回
    ----
    duckdb.DuckDBPyConnection | None
        可读连接；调用方负责关闭。返回 None 表示没有可查询的 Trace 数据。
    """
    path = resolve_trace_db_path(db_path)
    if not path.is_file():
        return None
    conn = db_module.connect(path)
    exists = conn.execute(
        """
        SELECT count(*)
        FROM information_schema.tables
        WHERE table_schema = 'logs' AND table_name = 'trace_run'
        """
    ).fetchone()[0]
    if not exists:
        conn.close()
        return None
    return conn


def _has_trace_span_table(conn: Any) -> bool:
    """判断当前连接是否已有 logs.trace_span 表。"""
    count = conn.execute(
        """
        SELECT count(*)
        FROM information_schema.tables
        WHERE table_schema = 'logs' AND table_name = 'trace_span'
        """
    ).fetchone()[0]
    return bool(count)


def _row_to_dict(cursor: Any, row: tuple[Any, ...]) -> dict[str, Any]:
    """按游标描述把一行查询结果转换为列名到值的字典。"""
    columns = [description[0] for description in cursor.description]
    return dict(zip(columns, row))


def _load_run_row(conn: Any, trace_id: str) -> dict[str, Any] | None:
    """按 trace_id 查询 logs.trace_run 单行；不存在时返回 None。"""
    cursor = conn.execute(
        """
        SELECT
            trace_id,
            thread_id,
            question,
            status,
            intent,
            verify_passed,
            retry_count,
            duration_ms,
            error_type,
            error_message,
            started_at,
            finished_at,
            created_at
        FROM logs.trace_run
        WHERE trace_id = ?
        """,
        [trace_id],
    )
    row = cursor.fetchone()
    if row is None:
        return None
    return _row_to_dict(cursor, row)


def load_trace(
    trace_id: str,
    *,
    db_path: str | Path | None = None,
) -> dict[str, Any] | None:
    """按 trace_id 读取一条完整 Trace（run + 按顺序排列的 spans）。

    参数
    ----
    trace_id:
        要查询的 trace_id，必须是非空字符串。
    db_path:
        可选的 DuckDB 路径；None 时使用默认主库。文件不存在或表尚未创建
        时返回 None，不会创建新数据库文件。

    返回
    ----
    dict[str, Any] | None
        ``{"run": {...}, "spans": [...]}``；未找到时返回 None。
        span 的 ``input_summary`` / ``output_summary`` 已从 JSON 文本还原
        为 Python 对象（解析失败时保留原始字符串）；spans 按 ``seq`` 升序。

    异常
    ----
    ValueError
        ``trace_id`` 不是非空字符串时抛出。
    """
    if not isinstance(trace_id, str) or not trace_id.strip():
        raise ValueError("trace_id 必须是非空字符串")
    normalized = trace_id.strip()

    conn = _connect_existing_trace_db(db_path)
    if conn is None:
        return None
    try:
        run = _load_run_row(conn, normalized)
        if run is None:
            return None

        spans: list[dict[str, Any]] = []
        if _has_trace_span_table(conn):
            cursor = conn.execute(
                """
                SELECT
                    span_id,
                    trace_id,
                    seq,
                    parent_span_id,
                    kind,
                    name,
                    status,
                    started_at,
                    finished_at,
                    duration_ms,
                    input_summary,
                    output_summary,
                    error_type,
                    error_message,
                    created_at
                FROM logs.trace_span
                WHERE trace_id = ?
                ORDER BY seq ASC
                """,
                [normalized],
            )
            columns = [description[0] for description in cursor.description]
            for row in cursor.fetchall():
                item = dict(zip(columns, row))
                item["input_summary"] = _parse_summary_json(
                    item.get("input_summary")
                )
                item["output_summary"] = _parse_summary_json(
                    item.get("output_summary")
                )
                spans.append(item)
        return {"run": run, "spans": spans}
    finally:
        conn.close()


def list_recent_traces(
    limit: int = DEFAULT_LIST_LIMIT,
    *,
    db_path: str | Path | None = None,
) -> list[dict[str, Any]]:
    """按开始时间倒序返回最近的 Trace 运行记录（不含 span 明细）。

    参数
    ----
    limit:
        最大返回条数，必须是正整数。
    db_path:
        可选的 DuckDB 路径；None 时使用默认主库。文件不存在或 Trace 表尚未
        创建时返回空列表，不会创建新数据库文件。

    返回
    ----
    list[dict[str, Any]]
        运行记录字典列表，按 ``started_at`` 倒序、``trace_id`` 倒序排列。

    异常
    ----
    ValueError
        ``limit`` 不是正整数（含 bool）时抛出。
    """
    if isinstance(limit, bool) or not isinstance(limit, int) or limit <= 0:
        raise ValueError("limit 必须是正整数")

    conn = _connect_existing_trace_db(db_path)
    if conn is None:
        return []
    try:
        cursor = conn.execute(
            """
            SELECT
                trace_id,
                thread_id,
                question,
                status,
                intent,
                verify_passed,
                retry_count,
                duration_ms,
                error_type,
                error_message,
                started_at,
                finished_at,
                created_at
            FROM logs.trace_run
            ORDER BY started_at DESC, trace_id DESC
            LIMIT ?
            """,
            [limit],
        )
        columns = [description[0] for description in cursor.description]
        return [dict(zip(columns, row)) for row in cursor.fetchall()]
    finally:
        conn.close()


def _has_llm_usage_table(conn: Any) -> bool:
    """判断当前连接是否已有 logs.llm_usage 表。"""
    count = conn.execute(
        """
        SELECT count(*)
        FROM information_schema.tables
        WHERE table_schema = 'logs' AND table_name = 'llm_usage'
        """
    ).fetchone()[0]
    return bool(count)


def _count_rows_by_trace_ids(
    conn: Any,
    table: str,
    trace_ids: Sequence[str],
) -> int:
    """统计指定表中属于给定 trace_id 集合的行数。

    参数
    ----
    conn:
        已打开的 DuckDB 连接。
    table:
        全限定表名，仅由内部常量传入（如 ``logs.trace_span``）。
    trace_ids:
        trace_id 序列；为空时直接返回 0。

    返回
    ----
    int
        匹配行数。
    """
    if not trace_ids:
        return 0
    placeholders = ", ".join("?" for _ in trace_ids)
    row = conn.execute(
        f"SELECT count(*) FROM {table} WHERE trace_id IN ({placeholders})",
        list(trace_ids),
    ).fetchone()
    return int(row[0] or 0) if row else 0


def cleanup_traces(
    *,
    older_than_days: int | None = None,
    keep_latest: int | None = None,
    dry_run: bool = False,
    db_path: str | Path | None = None,
    now: datetime | None = None,
) -> dict[str, Any]:
    """按保留天数或保留最新条数清理历史 Trace，并联动删除 span / LLM 用量。

    参数
    ----
    older_than_days:
        删除 ``started_at`` 早于 ``now - older_than_days`` 天的运行记录；
        必须是正整数。与 ``keep_latest`` 必须且只能指定一个。
    keep_latest:
        按 ``started_at DESC, trace_id DESC`` 排序保留最新 N 条运行记录，
        删除其余记录；必须是正整数。与 ``older_than_days`` 互斥。
    dry_run:
        为 True 时只统计命中数量，不执行删除。
    db_path:
        可选的 DuckDB 路径；None 时使用默认主库。文件或 Trace 表不存在时
        直接返回全 0 结果，不创建新数据库文件。
    now:
        可选当前时间，默认 ``datetime.now()``；便于测试时间边界。

    返回
    ----
    dict[str, Any]
        清理结果字典，字段包括：``dry_run``、``older_than_days``、
        ``keep_latest``、``matched_runs``、``matched_spans``、
        ``matched_usage``、``deleted_runs``、``deleted_spans``、
        ``deleted_usage``。dry-run 时三个 ``deleted_*`` 均为 0。

    异常
    ----
    ValueError
        两个条件同时指定或都未指定、数值不是正整数、``now`` 不是
        ``datetime`` 时抛出。
    duckdb.Error / OSError
        数据库查询或删除失败时抛出；删除过程中出现异常会回滚事务。

    说明
    ----
    - 删除在单个事务内完成，顺序为 span → llm_usage → trace_run，避免产生
      被删 run 的孤儿明细；
    - 旧库缺少 ``trace_span`` / ``llm_usage`` 表时跳过对应删除；
    - 只做显式清理，不自动执行、不删除其他日志表或表结构。
    """
    has_older = older_than_days is not None
    has_keep = keep_latest is not None
    if has_older == has_keep:
        raise ValueError("older_than_days 与 keep_latest 必须且只能指定一个")
    if has_older and (
        isinstance(older_than_days, bool)
        or not isinstance(older_than_days, int)
        or older_than_days <= 0
    ):
        raise ValueError("older_than_days 必须是正整数")
    if has_keep and (
        isinstance(keep_latest, bool)
        or not isinstance(keep_latest, int)
        or keep_latest <= 0
    ):
        raise ValueError("keep_latest 必须是正整数")
    if now is not None and not isinstance(now, datetime):
        raise ValueError("now 必须是 datetime")

    current_time = now if now is not None else datetime.now()
    result: dict[str, Any] = {
        "dry_run": bool(dry_run),
        "older_than_days": older_than_days,
        "keep_latest": keep_latest,
        "matched_runs": 0,
        "matched_spans": 0,
        "matched_usage": 0,
        "deleted_runs": 0,
        "deleted_spans": 0,
        "deleted_usage": 0,
    }

    conn = _connect_existing_trace_db(db_path)
    if conn is None:
        return result
    try:
        if older_than_days is not None:
            cutoff = current_time - timedelta(days=older_than_days)
            rows = conn.execute(
                """
                SELECT trace_id
                FROM logs.trace_run
                WHERE started_at < ?
                """,
                [cutoff],
            ).fetchall()
            matched_ids = [
                str(row[0])
                for row in rows
                if row and row[0] is not None
            ]
        else:
            rows = conn.execute(
                """
                SELECT trace_id
                FROM logs.trace_run
                ORDER BY started_at DESC, trace_id DESC
                """
            ).fetchall()
            ordered_ids = [
                str(row[0])
                for row in rows
                if row and row[0] is not None
            ]
            matched_ids = ordered_ids[keep_latest:]

        # 去重并保持稳定顺序，避免脏数据导致占位符重复。
        matched_ids = list(dict.fromkeys(matched_ids))
        span_count = (
            _count_rows_by_trace_ids(conn, "logs.trace_span", matched_ids)
            if _has_trace_span_table(conn)
            else 0
        )
        usage_count = (
            _count_rows_by_trace_ids(conn, "logs.llm_usage", matched_ids)
            if _has_llm_usage_table(conn)
            else 0
        )
        result["matched_runs"] = len(matched_ids)
        result["matched_spans"] = span_count
        result["matched_usage"] = usage_count

        if dry_run or not matched_ids:
            return result

        placeholders = ", ".join("?" for _ in matched_ids)
        has_span_table = _has_trace_span_table(conn)
        has_usage_table = _has_llm_usage_table(conn)
        try:
            conn.execute("BEGIN TRANSACTION")
            if span_count and has_span_table:
                conn.execute(
                    f"DELETE FROM logs.trace_span "
                    f"WHERE trace_id IN ({placeholders})",
                    matched_ids,
                )
            if usage_count and has_usage_table:
                conn.execute(
                    f"DELETE FROM logs.llm_usage "
                    f"WHERE trace_id IN ({placeholders})",
                    matched_ids,
                )
            conn.execute(
                f"DELETE FROM logs.trace_run WHERE trace_id IN ({placeholders})",
                matched_ids,
            )
            conn.execute("COMMIT")
        except Exception:
            try:
                conn.execute("ROLLBACK")
            except Exception:  # noqa: BLE001 - 回滚失败不覆盖原始异常
                pass
            raise

        result["deleted_runs"] = len(matched_ids)
        result["deleted_spans"] = span_count
        result["deleted_usage"] = usage_count
        return result
    finally:
        conn.close()


def format_cleanup_result(result: Mapping[str, Any]) -> str:
    """把 ``cleanup_traces`` 返回结果格式化为中文摘要文本。

    参数
    ----
    result:
        ``cleanup_traces`` 返回的字典。

    返回
    ----
    str
        单条中文摘要；无匹配记录时返回 ``"没有匹配的 Trace 记录。"``。
    """
    matched_runs = int(result.get("matched_runs") or 0)
    matched_spans = int(result.get("matched_spans") or 0)
    matched_usage = int(result.get("matched_usage") or 0)
    if matched_runs == 0:
        return "没有匹配的 Trace 记录。"

    if bool(result.get("dry_run")):
        return (
            f"清理演练（dry-run，未删除）：匹配 Trace {matched_runs} 条，"
            f"span {matched_spans} 条，LLM 用量 {matched_usage} 条。"
        )
    deleted_runs = int(result.get("deleted_runs") or 0)
    deleted_spans = int(result.get("deleted_spans") or 0)
    deleted_usage = int(result.get("deleted_usage") or 0)
    return (
        f"清理完成：删除 Trace {deleted_runs} 条，"
        f"span {deleted_spans} 条，LLM 用量 {deleted_usage} 条。"
    )


# ---------------------------------------------------------------------------
# 图代理
# ---------------------------------------------------------------------------


def _extract_thread_id(config: Any) -> str | None:
    """从 LangGraph ``config`` 中提取 ``configurable.thread_id``。"""
    if not isinstance(config, Mapping):
        return None
    configurable = config.get("configurable")
    if not isinstance(configurable, Mapping):
        return None
    thread_id = configurable.get("thread_id")
    if isinstance(thread_id, str) and thread_id:
        return thread_id
    if isinstance(thread_id, int) and not isinstance(thread_id, bool):
        return str(thread_id)
    return None


def _prepare_traced_input(input: Any) -> tuple[Any, str, str | None]:
    """准备带 Trace 的图输入，返回 ``(payload, trace_id, question)``。

    - 输入是 Mapping 时：复制为新字典，保留调用方显式传入的非空
      ``trace_id``，否则生成新 ID，并写入 ``payload["trace_id"]``；
    - 同时提取 ``question`` 用于 run 记录；
    - 输入不是 Mapping（如 LangGraph ``Command``）时原样透传，仅生成
      trace_id 供 span 关联，无法写入状态。
    """
    if isinstance(input, Mapping):
        raw_trace_id = input.get("trace_id")
        if isinstance(raw_trace_id, str) and raw_trace_id.strip():
            trace_id = raw_trace_id.strip()
        else:
            trace_id = new_trace_id()

        payload = dict(input)
        payload["trace_id"] = trace_id
        raw_question = input.get("question")
        question = raw_question if isinstance(raw_question, str) else None
        return payload, trace_id, question

    return input, new_trace_id(), None


def _snapshot_values(snapshot: Any) -> Any:
    """从 LangGraph 状态快照或测试假快照中提取状态值。

    参数
    ----
    snapshot:
        ``graph.get_state`` / ``aget_state`` 的返回值；真实 LangGraph 返回
        带 ``.values`` 属性的 StateSnapshot，测试可能返回 ``{"values": {...}}``
        形式的字典。

    返回
    ----
    Any
        提取出的状态映射；无法识别时原样返回。
    """
    if isinstance(snapshot, Mapping) and "values" in snapshot:
        return snapshot.get("values")
    return getattr(snapshot, "values", snapshot)


def _read_final_state(graph: Any, config: Any) -> Any:
    """尽力读取流式调用结束后的最终图状态，失败返回 None。

    参数
    ----
    graph:
        底层图对象；通常提供 ``get_state(config)``。
    config:
        LangGraph 调用配置。

    返回
    ----
    Any
        ``get_state`` 返回快照中的 ``values``（或返回值本身）；方法缺失、
        调用失败时返回 None，避免观测逻辑影响流式主流程。
    """
    get_state = getattr(graph, "get_state", None)
    if not callable(get_state):
        return None
    try:
        snapshot = get_state(config)
    except Exception:  # noqa: BLE001 - 读取最终状态失败不影响流式结果
        return None
    return _snapshot_values(snapshot)


async def _aread_final_state(graph: Any, config: Any) -> Any:
    """异步版本：优先 ``aget_state``，不可用时回退 ``get_state``。

    参数
    ----
    graph:
        底层图对象。
    config:
        LangGraph 调用配置。

    返回
    ----
    Any
        最终状态 ``values``；读取失败时返回 None。
    """
    aget_state = getattr(graph, "aget_state", None)
    if callable(aget_state):
        try:
            snapshot = aget_state(config)
            if inspect.isawaitable(snapshot):
                snapshot = await snapshot
            return _snapshot_values(snapshot)
        except Exception:  # noqa: BLE001 - 失败时回退同步读取
            pass
    return _read_final_state(graph, config)


class TracedGraph:
    """带 Trace 能力的图代理。

    参数
    ----
    graph:
        已编译的 LangGraph 图（通常是 ``StateGraph.compile()`` 的返回值）。
    trace_db_path:
        Trace 持久化目标 DuckDB 路径；None 时使用默认主库。

    说明
    ----
    - ``invoke()`` / ``stream()`` / ``astream()`` / ``ainvoke()`` 都会为每次
      调用创建独立 Trace 会话：注入或沿用 trace_id、按 ``config`` 提取
      thread_id、记录 run 结果并在退出时持久化；
    - ``stream()`` / ``astream()`` 原样透传底层 chunk，不改变 ``stream_mode``
      语义；流自然结束后从 ``get_state`` / ``aget_state`` 读取最终状态补充
      ``intent / verify_passed / retry_count``；
    - 流式消费者提前关闭迭代器（break/close/aclose）时，``trace_session``
      按正常结束持久化已收集的 span，不标记错误；
    - 其他属性 / 方法（如 ``get_state``、``checkpointer``）通过
      ``__getattr__`` 透传到底层图对象；
    - 代理自身不保存请求级状态，每次调用独立 TraceSession，支持并发流式
      请求互不串数据。
    """

    def __init__(
        self,
        graph: Any,
        *,
        trace_db_path: str | Path | None = None,
    ) -> None:
        """保存被代理的图对象与 Trace 持久化路径。"""
        self._graph = graph
        self.trace_db_path = trace_db_path

    @property
    def graph(self) -> Any:
        """返回被代理的底层图对象（便于调试或测试检查）。"""
        return self._graph

    def invoke(
        self,
        input: Any,
        config: Mapping[str, Any] | None = None,
        **kwargs: Any,
    ) -> Any:
        """执行图调用并记录一条完整 Trace。

        参数
        ----
        input:
            图输入；通常包含 ``question``，可选携带 ``trace_id``。
        config:
            LangGraph 调用配置；从中读取 ``configurable.thread_id``。
        kwargs:
            透传给底层 ``CompiledStateGraph.invoke`` 的额外参数。

        返回
        ----
        Any
            底层图返回的最终状态；开启 Trace 时状态中会包含本次
            ``trace_id``。

        异常
        ----
        BaseException
            底层图抛出的异常原样向上抛出；异常发生前已收集的 span 与
            run 错误信息仍会被持久化（持久化失败不会覆盖原始异常）。
        """
        payload, trace_id, question = _prepare_traced_input(input)
        thread_id = _extract_thread_id(config)

        with trace_session(
            trace_id=trace_id,
            thread_id=thread_id,
            question=question,
            db_path=self.trace_db_path,
        ) as session:
            try:
                result = self._graph.invoke(payload, config=config, **kwargs)
            except BaseException as exc:
                # 记录失败原因后继续抛出，由 trace_session 统一落库。
                session.mark_error(exc)
                raise
            session.record_result(result)
            return result

    def stream(
        self,
        input: Any,
        config: Mapping[str, Any] | None = None,
        **kwargs: Any,
    ) -> Iterator[Any]:
        """执行同步流式图调用，并在迭代结束后持久化一条 Trace。

        参数
        ----
        input:
            图输入；通常包含 ``question``，可选携带 ``trace_id``。
        config:
            LangGraph 调用配置；从中读取 ``configurable.thread_id``。
        kwargs:
            透传给底层 ``CompiledStateGraph.stream`` 的额外参数，例如
            ``stream_mode="updates"``。

        生成
        ----
        Any
            底层流返回的每个 chunk，原样透传不做修改。

        异常
        ----
        BaseException
            底层流抛出的异常原样向上抛出，已收集的 span 与 run 错误信息
            仍会被持久化；消费者提前关闭迭代器（``GeneratorExit``）按正常
            结束处理。

        说明
        ----
        - 只有在开始迭代生成器时才进入 Trace 会话并调用底层 ``stream``；
        - 流自然结束或异常退出时，``finally`` 尽力关闭底层迭代器；
        - 自然结束后尝试从最终状态补充 intent / verify_passed / retry_count。
        """
        payload, trace_id, question = _prepare_traced_input(input)
        thread_id = _extract_thread_id(config)

        with trace_session(
            trace_id=trace_id,
            thread_id=thread_id,
            question=question,
            db_path=self.trace_db_path,
        ) as session:
            iterator = self._graph.stream(payload, config=config, **kwargs)
            try:
                for chunk in iterator:
                    yield chunk
            finally:
                close = getattr(iterator, "close", None)
                if callable(close):
                    try:
                        close()
                    except Exception:  # noqa: BLE001 - 关闭底层迭代器失败可忽略
                        pass

            # 仅在自然迭代结束后执行；提前关闭会在此前抛出 GeneratorExit。
            state = _read_final_state(self._graph, config)
            if state is not None:
                session.record_result(state)

    async def astream(
        self,
        input: Any,
        config: Mapping[str, Any] | None = None,
        **kwargs: Any,
    ) -> AsyncIterator[Any]:
        """执行异步流式图调用，并在迭代结束后持久化一条 Trace。

        参数
        ----
        input:
            图输入；通常包含 ``question``，可选携带 ``trace_id``。
        config:
            LangGraph 调用配置；从中读取 ``configurable.thread_id``。
        kwargs:
            透传给底层 ``CompiledStateGraph.astream`` 的额外参数。

        生成
        ----
        Any
            底层异步流返回的每个 chunk，原样透传。

        异常
        ----
        BaseException
            底层异步流抛出的异常原样向上抛出，异常前已收集的 span 仍会
            落库；提前 ``aclose()`` 按正常结束处理。
        """
        payload, trace_id, question = _prepare_traced_input(input)
        thread_id = _extract_thread_id(config)

        with trace_session(
            trace_id=trace_id,
            thread_id=thread_id,
            question=question,
            db_path=self.trace_db_path,
        ) as session:
            iterator = self._graph.astream(payload, config=config, **kwargs)
            try:
                async for chunk in iterator:
                    yield chunk
            finally:
                aclose = getattr(iterator, "aclose", None)
                if callable(aclose):
                    try:
                        await aclose()
                    except Exception:  # noqa: BLE001 - 关闭异步迭代器失败可忽略
                        pass

            state = await _aread_final_state(self._graph, config)
            if state is not None:
                session.record_result(state)

    async def ainvoke(
        self,
        input: Any,
        config: Mapping[str, Any] | None = None,
        **kwargs: Any,
    ) -> Any:
        """执行异步图调用并记录一条完整 Trace。

        参数
        ----
        input:
            图输入；通常包含 ``question``，可选携带 ``trace_id``。
        config:
            LangGraph 调用配置；从中读取 ``configurable.thread_id``。
        kwargs:
            透传给底层 ``CompiledStateGraph.ainvoke`` 的额外参数。

        返回
        ----
        Any
            底层图返回的最终状态；开启 Trace 时状态中会包含本次 trace_id。

        异常
        ----
        BaseException
            底层图抛出的异常原样向上抛出，已收集的 span 与 run 错误信息
            仍会被持久化。
        """
        payload, trace_id, question = _prepare_traced_input(input)
        thread_id = _extract_thread_id(config)

        with trace_session(
            trace_id=trace_id,
            thread_id=thread_id,
            question=question,
            db_path=self.trace_db_path,
        ) as session:
            try:
                result = await self._graph.ainvoke(
                    payload,
                    config=config,
                    **kwargs,
                )
            except BaseException as exc:
                session.mark_error(exc)
                raise
            session.record_result(result)
            return result

    def __getattr__(self, name: str) -> Any:
        """把未定义的属性 / 方法透传给底层图对象。"""
        return getattr(self._graph, name)

    def __repr__(self) -> str:
        """返回便于调试的对象描述。"""
        return (
            f"TracedGraph(graph={self._graph!r}, "
            f"trace_db_path={self.trace_db_path!r})"
        )


# ---------------------------------------------------------------------------
# 命令行
# ---------------------------------------------------------------------------


def _format_duration(value: Any) -> str:
    """把耗时格式化为两位小数的毫秒文本；非法值显示 ``-``。"""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return "-"
    if not math.isfinite(float(value)):
        return "-"
    return f"{float(value):.2f}ms"


def _format_optional_bool(value: Any) -> str:
    """把可选布尔值格式化为 true / false / -。"""
    if value is None:
        return "-"
    return "true" if bool(value) else "false"


def _format_short_text(value: Any, limit: int = 60) -> str:
    """把列表展示用的文本截断并替换换行，空值显示 ``-``。"""
    if not isinstance(value, str) or not value.strip():
        return "-"
    text = value.replace("\r", " ").replace("\n", " ").strip()
    return _truncate_text(text, limit)


def _format_summary_for_cli(summary: Any, limit: int = 300) -> str:
    """把摘要对象格式化为单行 JSON 文本并截断，便于命令行阅读。"""
    try:
        text = json.dumps(summary, ensure_ascii=False, default=str)
    except (TypeError, ValueError):
        text = repr(summary)
    return _truncate_text(text, limit)


def format_trace_list(traces: Sequence[Mapping[str, Any]]) -> str:
    """格式化 Trace 列表输出。

    参数
    ----
    traces:
        ``list_recent_traces()`` 返回的运行记录列表。

    返回
    ----
    str
        多行文本；空列表返回 ``"暂无 Trace 记录。"``。
    """
    if not traces:
        return "暂无 Trace 记录。"

    lines = [f"最近 {len(traces)} 条 Trace 记录："]
    for item in traces:
        lines.append(
            f"- {item.get('trace_id') or '-'} | "
            f"status={item.get('status') or '-'} | "
            f"duration_ms={_format_duration(item.get('duration_ms'))} | "
            f"retry={item.get('retry_count') if item.get('retry_count') is not None else '-'} | "
            f"verify={_format_optional_bool(item.get('verify_passed'))} | "
            f"thread={item.get('thread_id') or '-'} | "
            f"{_format_short_text(item.get('question'))}"
        )
    return "\n".join(lines)


def format_trace_detail(trace: Mapping[str, Any]) -> str:
    """格式化单条 Trace 详情输出（run 摘要 + 按顺序排列的 spans）。

    参数
    ----
    trace:
        ``load_trace()`` 返回的 ``{"run": ..., "spans": [...]}``。

    返回
    ----
    str
        多行文本，包含 run 状态、问题、耗时、错误以及每个 span 的类型、
        名称、状态、耗时、父子关系、错误与摘要。
    """
    run = trace.get("run")
    run_data: Mapping[str, Any] = run if isinstance(run, Mapping) else {}
    raw_spans = trace.get("spans")
    spans = (
        [item for item in raw_spans if isinstance(item, Mapping)]
        if isinstance(raw_spans, list)
        else []
    )

    lines = [
        f"Trace: {run_data.get('trace_id') or '-'}",
        (
            f"status: {run_data.get('status') or '-'} | "
            f"verify_passed: {_format_optional_bool(run_data.get('verify_passed'))} | "
            f"retry_count: {run_data.get('retry_count') if run_data.get('retry_count') is not None else '-'}"
        ),
        f"thread_id: {run_data.get('thread_id') or '-'}",
        f"question: {run_data.get('question') or '-'}",
        (
            f"started_at: {run_data.get('started_at') or '-'} | "
            f"finished_at: {run_data.get('finished_at') or '-'} | "
            f"duration_ms: {_format_duration(run_data.get('duration_ms'))}"
        ),
    ]

    if run_data.get("error_type") or run_data.get("error_message"):
        lines.append(
            f"error: {run_data.get('error_type') or '-'}: "
            f"{run_data.get('error_message') or ''}"
        )

    lines.append(f"spans（{len(spans)}）：")
    for span in spans:
        parent_text = (
            f" parent={span.get('parent_span_id')}"
            if span.get("parent_span_id")
            else ""
        )
        lines.append(
            f"  {span.get('seq')}. [{span.get('kind')}] {span.get('name')} "
            f"status={span.get('status')} "
            f"duration_ms={_format_duration(span.get('duration_ms'))}"
            f"{parent_text}"
        )
        if span.get("error_type") or span.get("error_message"):
            lines.append(
                f"     error: {span.get('error_type') or '-'}: "
                f"{span.get('error_message') or ''}"
            )
        if span.get("input_summary") is not None:
            lines.append(
                f"     input: {_format_summary_for_cli(span.get('input_summary'))}"
            )
        if span.get("output_summary") is not None:
            lines.append(
                f"     output: {_format_summary_for_cli(span.get('output_summary'))}"
            )
    return "\n".join(lines)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """解析 Trace 查询命令参数。

    参数
    ----
    argv:
        命令行参数列表（不含程序名）；None 时使用 ``sys.argv``。

    返回
    ----
    argparse.Namespace
        包含 ``command``、``db``，以及 ``list`` 的 ``limit``、``show`` 的
        ``trace_id`` 或 ``cleanup`` 的 ``older_than_days / keep_latest /
        dry_run`` 字段。
    """
    parser = argparse.ArgumentParser(
        prog="python -m app.observe.trace",
        description="ResearchLens Trace 工具：查看最近请求、单条链路与清理历史记录",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    list_parser = subparsers.add_parser(
        "list",
        help="列出最近的 Trace 运行记录",
    )
    list_parser.add_argument(
        "--limit",
        type=int,
        default=DEFAULT_LIST_LIMIT,
        help=f"返回条数，默认 {DEFAULT_LIST_LIMIT}",
    )
    list_parser.add_argument(
        "--db",
        default=None,
        help="DuckDB 路径，默认 data/research_lens.duckdb",
    )

    show_parser = subparsers.add_parser(
        "show",
        help="查看指定 trace_id 的 run 与 span 明细",
    )
    show_parser.add_argument("trace_id", help="要查看的 trace_id")
    show_parser.add_argument(
        "--db",
        default=None,
        help="DuckDB 路径，默认 data/research_lens.duckdb",
    )

    cleanup_parser = subparsers.add_parser(
        "cleanup",
        help="按保留天数或保留最新条数清理历史 Trace、span 与 LLM 用量",
    )
    cleanup_group = cleanup_parser.add_mutually_exclusive_group(required=True)
    cleanup_group.add_argument(
        "--older-than-days",
        type=int,
        default=None,
        help="删除早于 N 天前的 Trace 记录（正整数）",
    )
    cleanup_group.add_argument(
        "--keep-latest",
        type=int,
        default=None,
        help="只保留最新 N 条 Trace 记录（正整数）",
    )
    cleanup_parser.add_argument(
        "--dry-run",
        action="store_true",
        help="只统计将要清理的数量，不执行删除",
    )
    cleanup_parser.add_argument(
        "--db",
        default=None,
        help="DuckDB 路径，默认 data/research_lens.duckdb",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    """Trace 查询命令行入口。

    参数
    ----
    argv:
        命令行参数列表（不含程序名）；None 时使用 ``sys.argv``。

    返回
    ----
    int
        - ``list``：正常返回 0（即使没有记录也返回 0）；参数错误返回 2；
        - ``show``：找到并打印返回 0，未找到或查询失败返回 1；
        - ``cleanup``：成功返回 0；参数错误返回 2；执行失败返回 1。
    """
    args = parse_args(argv)

    if args.command == "list":
        try:
            traces = list_recent_traces(args.limit, db_path=args.db)
        except ValueError as exc:
            print(f"参数错误：{exc}", file=sys.stderr)
            return 2
        except Exception as exc:  # noqa: BLE001 - CLI 统一转换为退出码
            print(
                f"查询 Trace 失败：{type(exc).__name__}: {exc}",
                file=sys.stderr,
            )
            return 1
        print(format_trace_list(traces))
        return 0

    if args.command == "cleanup":
        try:
            result = cleanup_traces(
                older_than_days=args.older_than_days,
                keep_latest=args.keep_latest,
                dry_run=args.dry_run,
                db_path=args.db,
            )
        except ValueError as exc:
            print(f"参数错误：{exc}", file=sys.stderr)
            return 2
        except Exception as exc:  # noqa: BLE001 - CLI 统一转换为退出码
            print(
                f"清理 Trace 失败：{type(exc).__name__}: {exc}",
                file=sys.stderr,
            )
            return 1
        print(format_cleanup_result(result))
        return 0

    if args.command == "show":
        try:
            trace = load_trace(args.trace_id, db_path=args.db)
        except ValueError as exc:
            print(f"参数错误：{exc}", file=sys.stderr)
            return 2
        except Exception as exc:  # noqa: BLE001 - CLI 统一转换为退出码
            print(
                f"查询 Trace 失败：{type(exc).__name__}: {exc}",
                file=sys.stderr,
            )
            return 1
        if trace is None:
            print(f"未找到 Trace：{args.trace_id}", file=sys.stderr)
            return 1
        print(format_trace_detail(trace))
        return 0

    print(f"未知命令：{args.command}", file=sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
