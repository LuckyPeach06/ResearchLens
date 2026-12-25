"""工具层统一守卫：参数绑定校验、超时兜底、异常归一与审计日志。

本模块为 ``app/tools`` 下的工具函数提供统一的横切能力，避免每个工具
各自处理调用参数缺失、执行超时和调用记录。业务参数校验仍由各工具内部
复用 ``app.common.validation`` 完成，本模块只负责与业务无关的通用守卫。

设计说明
--------
1. **参数绑定校验**：调用工具时少传参数、位置参数数量不对或传入未知
   关键字参数，Python 会直接抛出 ``TypeError``。装饰器在真正执行工具前
   使用 ``inspect.signature().bind()`` 捕获这类错误，并统一转换为
   ``ValueError``，与工具内部业务参数校验的异常类型保持一致，便于
   Agent / MCP 识别为“调用方可以修正的参数错误”。
2. **超时兜底**：工具在后台 daemon 线程中执行，调用方通过
   ``threading.Event.wait(timeout)`` 等待结果。超时后立即抛出
   ``ToolTimeoutError``（``RuntimeError`` 子类）。Python 无法强制终止
   正在执行的线程，因此这里的语义是“调用方不再等待并收到超时异常”；
   当前工具均为只读查询，不产生副作用，这一限制可以接受。
3. **异常归一**：工具内部抛出的 ``ValueError`` / ``RuntimeError`` 原样
   向上抛出；其余未预期异常包装为 ``RuntimeError`` 并通过
   ``raise ... from exc`` 保留原始异常链，避免把程序缺陷直接暴露为
   底层异常类型。
4. **审计日志**：每次工具调用向标准库 logger
   ``researchlens.tool_audit`` 写入一行 JSON，记录工具名、状态、耗时、
   脱敏后的参数摘要与错误信息；当调用方处于 ``trace_session`` 上下文时，
   还会通过 ``app.observe.trace.record_tool_span`` 额外记录一条 tool span
   到 Trace 链路。审计与 Trace 都属于旁路观测能力，写入失败会被忽略，
   不能影响工具本身的执行结果。
5. **只做外围守卫**：不修改工具返回值、不重试、不直接写业务数据库；业务
   逻辑与业务参数规则仍留在各自工具模块中，Trace 持久化由可观测层在请求
   结束时统一完成。
"""

from __future__ import annotations

import functools
import inspect
import json
import logging
import math
import threading
import time
from collections.abc import Callable, Mapping
from datetime import datetime, timezone
from typing import Any, ParamSpec, TypeVar

from app.observe.trace import record_tool_span

# 审计日志使用的 logger 名称。调用方可通过 logging 配置输出到控制台、
# 文件或测试处理器；本模块不主动添加 handler，避免污染全局日志配置。
TOOL_AUDIT_LOGGER_NAME = "researchlens.tool_audit"

# 默认工具执行超时上限（秒）。本地 DuckDB 查询工具直接使用该默认值，
# 依赖外部检索服务的工具在使用装饰器时显式传入更大的超时。
DEFAULT_TIMEOUT_SECONDS = 10.0

# 审计参数中单个字符串值的最大长度。用户问题、公告原文等可能很长，
# 审计日志只保留截断摘要，控制日志体积并避免敏感长文本整段落盘。
MAX_AUDIT_TEXT_LENGTH = 200

# 审计参数递归脱敏时允许的最大嵌套层数。
_MAX_AUDIT_DEPTH = 3

# 审计参数中列表/字典最多保留的元素个数。
_MAX_AUDIT_ITEMS = 20

# 不写入审计日志的参数名：数据库路径属于本地部署细节，对调用审计没有
# 价值，也会让日志暴露本机目录结构。
_EXCLUDED_AUDIT_ARGUMENTS = frozenset({"db_path"})

# 模块级默认审计 logger。
_audit_logger = logging.getLogger(TOOL_AUDIT_LOGGER_NAME)

# 泛型参数：保留被装饰函数的参数签名与返回类型，便于类型检查工具识别。
P = ParamSpec("P")
R = TypeVar("R")

__all__ = [
    "DEFAULT_TIMEOUT_SECONDS",
    "MAX_AUDIT_TEXT_LENGTH",
    "TOOL_AUDIT_LOGGER_NAME",
    "ToolTimeoutError",
    "tool_guard",
]


class ToolTimeoutError(RuntimeError):
    """工具执行超过守卫设定的超时上限时抛出的异常。

    继承 ``RuntimeError`` 而不是内置 ``TimeoutError``，是为了复用工具层
    既有的异常约定：外部调用方（例如 MCP 适配层）只需识别
    ``ValueError`` 和 ``RuntimeError`` 两类工具异常。

    属性
    ----
    tool_name:
        发生超时的工具函数名。
    timeout_seconds:
        本次调用允许的最长等待时间（秒）。
    """

    def __init__(self, tool_name: str, timeout_seconds: float) -> None:
        """初始化超时异常。

        参数
        ----
        tool_name:
            发生超时的工具函数名。
        timeout_seconds:
            本次调用允许的最长等待时间（秒），必须是有限正数。
        """
        self.tool_name = tool_name
        self.timeout_seconds = timeout_seconds
        super().__init__(
            f"工具执行超时（tool={tool_name}, "
            f"timeout={timeout_seconds:g}s）"
        )


def _validate_timeout_seconds(timeout_seconds: object) -> float:
    """校验超时配置并转换为浮点数。

    参数
    ----
    timeout_seconds:
        装饰器调用方传入的超时秒数。只接受非 bool 的 int / float，
        且必须是大于 0 的有限数值。

    返回
    ----
    float
        规范化后的超时秒数。

    异常
    ----
    ValueError
        类型不是数值、值是 bool、非有限数值或小于等于 0 时抛出。
        该异常在导入/定义工具函数时触发，便于尽早发现错误配置。
    """
    if isinstance(timeout_seconds, bool) or not isinstance(
        timeout_seconds, (int, float)
    ):
        raise ValueError("timeout_seconds 必须是大于 0 的有限数值")
    normalized = float(timeout_seconds)
    if not math.isfinite(normalized) or normalized <= 0:
        raise ValueError("timeout_seconds 必须是大于 0 的有限数值")
    return normalized


def _elapsed_ms(started: float) -> float:
    """计算从 ``started`` 到当前的耗时（毫秒）。

    参数
    ----
    started:
        ``time.perf_counter()`` 返回的起始单调时钟值。

    返回
    ----
    float
        保留 3 位小数的毫秒耗时，适合写入审计日志。
    """
    return round((time.perf_counter() - started) * 1000.0, 3)


def _truncate_text(text: str) -> str:
    """把文本截断到审计日志允许的最大长度。

    参数
    ----
    text:
        待截断的原始文本。

    返回
    ----
    str
        长度不超过 ``MAX_AUDIT_TEXT_LENGTH`` 的文本；发生截断时末尾
        以 ``"..."`` 结尾。
    """
    if len(text) <= MAX_AUDIT_TEXT_LENGTH:
        return text
    return text[: MAX_AUDIT_TEXT_LENGTH - 3] + "..."


def _sanitize_audit_value(value: Any, depth: int = 0) -> Any:
    """把任意参数值转换为可 JSON 序列化且长度受控的审计值。

    参数
    ----
    value:
        原始参数值，可能是字符串、数值、容器或任意 Python 对象。
    depth:
        当前递归深度，用于限制嵌套容器展开层数。

    返回
    ----
    Any
        JSON 安全的审计值：
        - None / bool / int 原样保留；
        - 有限 float 原样保留，NaN / Inf 转为字符串；
        - str 截断到最大长度；
        - Mapping / list / tuple / set 在深度与元素数量上限内递归处理；
        - 其他对象转为截断后的 ``repr`` 文本。

    说明
    ----
    该函数不抛异常，任意输入都能得到可写入日志的表示，保证审计路径
    不会因参数类型特殊而影响工具主流程。
    """
    if value is None or isinstance(value, (bool, int)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else repr(value)
    if isinstance(value, str):
        return _truncate_text(value)
    if depth >= _MAX_AUDIT_DEPTH:
        return _truncate_text(repr(value))

    if isinstance(value, Mapping):
        sanitized: dict[str, Any] = {}
        for index, (key, item) in enumerate(value.items()):
            if index >= _MAX_AUDIT_ITEMS:
                break
            key_text = str(key)
            if key_text in _EXCLUDED_AUDIT_ARGUMENTS:
                continue
            sanitized[key_text] = _sanitize_audit_value(item, depth + 1)
        if len(value) > _MAX_AUDIT_ITEMS:
            sanitized["..."] = f"已截断，原共 {len(value)} 项"
        return sanitized

    if isinstance(value, (list, tuple, set, frozenset)):
        items = list(value)
        sanitized_items = [
            _sanitize_audit_value(item, depth + 1)
            for item in items[:_MAX_AUDIT_ITEMS]
        ]
        if len(items) > _MAX_AUDIT_ITEMS:
            sanitized_items.append(f"...已截断，原共 {len(items)} 项")
        return sanitized_items

    return _truncate_text(repr(value))


def _sanitize_arguments(arguments: Mapping[str, Any]) -> dict[str, Any]:
    """脱敏并截断一次工具调用的参数映射。

    参数
    ----
    arguments:
        绑定后的参数字典或原始参数键值映射。

    返回
    ----
    dict[str, Any]
        去掉 ``db_path`` 等排除字段、可直接 JSON 序列化的参数字典。
    """
    sanitized: dict[str, Any] = {}
    for key, value in arguments.items():
        key_text = str(key)
        if key_text in _EXCLUDED_AUDIT_ARGUMENTS:
            continue
        sanitized[key_text] = _sanitize_audit_value(value)
    return sanitized


def _summarize_raw_arguments(
    signature: inspect.Signature,
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
) -> dict[str, Any]:
    """在参数绑定失败时尽量整理出可用于审计的原始参数摘要。

    参数
    ----
    signature:
        被装饰函数的签名对象。
    args:
        调用方传入的位置参数元组。
    kwargs:
        调用方传入的关键字参数字典。

    返回
    ----
    dict[str, Any]
        脱敏后的参数摘要。优先用 ``bind_partial`` 映射到形参名；
        若存在重复传参或未知关键字参数等无法映射的情况，则退回到
        ``arg0/arg1...`` 与原始关键字参数的组合。
    """
    raw: dict[str, Any] = {}
    try:
        partial_bound = signature.bind_partial(*args, **kwargs)
        raw.update(partial_bound.arguments)
    except TypeError:
        for index, value in enumerate(args):
            raw[f"arg{index}"] = value
        raw.update(kwargs)
    return _sanitize_arguments(raw)


def _emit_audit_log(
    audit_logger: logging.Logger,
    *,
    tool_name: str,
    status: str,
    duration_ms: float,
    arguments: dict[str, Any],
    timeout_seconds: float,
    error: BaseException | None,
) -> None:
    """输出一条结构化工具调用审计日志。

    参数
    ----
    audit_logger:
        审计日志使用的 logger 对象，默认是
        ``researchlens.tool_audit``，测试可传入独立 logger。
    tool_name:
        工具函数名。
    status:
        调用结果状态：
        - ``ok``：调用成功；
        - ``invalid_arguments``：参数绑定或业务参数校验失败；
        - ``timeout``：守卫等待超时；
        - ``error``：运行期错误或未预期异常。
    duration_ms:
        本次调用耗时（毫秒）。
    arguments:
        脱敏、截断后的参数摘要。
    timeout_seconds:
        本次调用使用的超时上限（秒）。
    error:
        失败时的异常对象；成功时为 None。

    返回
    ----
    None

    说明
    ----
    日志内容为单行 JSON，便于日志采集和后续检索。任何日志格式化或
    写入异常都会被吞掉，审计日志失败不得影响工具主流程。
    除日志外，本函数还会尝试向当前 Trace 会话记录一条 tool span（没有
    会话时为空操作），Trace 记录失败同样不会向外抛出异常。
    """
    record: dict[str, Any] = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "tool": tool_name,
        "status": status,
        "duration_ms": duration_ms,
        "timeout_seconds": timeout_seconds,
        "arguments": arguments,
        "error_type": type(error).__name__ if error is not None else None,
        "error_message": (
            _truncate_text(str(error)) if error is not None else None
        ),
    }
    try:
        audit_logger.info(
            json.dumps(
                record,
                ensure_ascii=False,
                default=str,
                allow_nan=False,
            )
        )
    except Exception:
        # 审计是旁路能力：日志序列化或写入失败时直接忽略，不改变工具结果。
        pass

    try:
        # Trace 记录同样属于旁路能力：仅在有 Trace 会话时收集 tool span，
        # 记录失败不影响工具返回值与审计日志。
        record_tool_span(
            tool=tool_name,
            status=status,
            duration_ms=duration_ms,
            arguments=arguments,
            timeout_seconds=timeout_seconds,
            error=error,
        )
    except Exception:
        pass


def _call_with_timeout(
    func: Callable[..., Any],
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
    timeout_seconds: float,
    tool_name: str,
) -> Any:
    """在后台 daemon 线程中执行函数并等待结果，超时抛出异常。

    参数
    ----
    func:
        实际要执行的工具函数。
    args:
        调用方传入的位置参数元组。
    kwargs:
        调用方传入的关键字参数字典。
    timeout_seconds:
        等待结果的最长时间（秒）。
    tool_name:
        工具函数名，用于线程命名和超时异常文案。

    返回
    ----
    Any
        工具函数的原始返回值。

    异常
    ----
    ToolTimeoutError
        等待超过 ``timeout_seconds`` 仍未完成时抛出。
    BaseException
        工具函数在线程内抛出的原始异常，由调用线程原样重新抛出。

    说明
    ----
    1. 线程以 daemon=True 启动，即使超时后仍在运行也不会阻塞进程退出；
    2. 通过 ``threading.Event`` 在调用线程与工作线程之间传递完成信号，
       wait 返回 True 后读取到的结果/异常具备内存可见性；
    3. 超时后工作线程不会被强制终止，这是 Python 线程模型的限制，
       调用方只保证及时收到超时异常。
    """
    outcome: dict[str, Any] = {}
    finished = threading.Event()

    def run_target() -> None:
        """工作线程入口：执行工具并保存结果或异常。"""
        try:
            outcome["result"] = func(*args, **kwargs)
        except BaseException as exc:
            # 包括 ValueError / RuntimeError / 系统退出等异常都保存下来，
            # 由调用线程按原类型重新抛出，保持异常语义不变。
            outcome["error"] = exc
        finally:
            finished.set()

    worker = threading.Thread(
        target=run_target,
        name=f"tool-guard-{tool_name}",
        daemon=True,
    )
    worker.start()

    if not finished.wait(timeout_seconds):
        raise ToolTimeoutError(tool_name, timeout_seconds)
    if "error" in outcome:
        raise outcome["error"]
    return outcome["result"]


def tool_guard(
    *,
    timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS,
    logger: logging.Logger | None = None,
) -> Callable[[Callable[P, R]], Callable[P, R]]:
    """工具函数统一守卫装饰器。

    参数
    ----
    timeout_seconds:
        单次工具调用允许的最长执行时间（秒），默认
        ``DEFAULT_TIMEOUT_SECONDS``。必须是大于 0 的有限数值。
    logger:
        可选审计 logger；不传时使用模块级 ``researchlens.tool_audit``。
        该参数主要用于测试注入独立 logger。

    返回
    ----
    Callable[[Callable[P, R]], Callable[P, R]]
        装饰器函数。被装饰后的工具调用会依次经过：
        参数绑定校验 -> 带超时的工具执行 -> 异常归一 -> 审计日志。

    异常
    ----
    ValueError
        ``timeout_seconds`` 配置非法时在调用 ``tool_guard()`` 阶段抛出。

    使用示例
    --------
    ::

        @tool_guard(timeout_seconds=10.0)
        def get_financials(code: str, periods: int = 4) -> dict:
            ...
    """
    normalized_timeout = _validate_timeout_seconds(timeout_seconds)
    audit_logger = _audit_logger if logger is None else logger

    def decorator(func: Callable[P, R]) -> Callable[P, R]:
        """包装单个工具函数，注入通用守卫逻辑。"""
        tool_name = func.__name__
        signature = inspect.signature(func)

        @functools.wraps(func)
        def wrapper(*args: P.args, **kwargs: P.kwargs) -> R:
            """带参数校验、超时、异常归一和审计日志的工具调用入口。"""
            started = time.perf_counter()

            # 1. 参数绑定校验：在执行工具前拦截缺参、多余参数和重复传参，
            #    统一转换为 ValueError，并记录 invalid_arguments 审计。
            try:
                bound = signature.bind(*args, **kwargs)
                bound.apply_defaults()
            except TypeError as exc:
                error = ValueError(
                    f"工具参数不合法（tool={tool_name}）：{exc}"
                )
                _emit_audit_log(
                    audit_logger,
                    tool_name=tool_name,
                    status="invalid_arguments",
                    duration_ms=_elapsed_ms(started),
                    arguments=_summarize_raw_arguments(
                        signature, args, kwargs
                    ),
                    timeout_seconds=normalized_timeout,
                    error=error,
                )
                raise error from exc

            arguments = _sanitize_arguments(dict(bound.arguments))

            # 2. 带超时执行工具函数，按异常类型分别记录审计状态。
            try:
                result = _call_with_timeout(
                    func,
                    args,
                    kwargs,
                    normalized_timeout,
                    tool_name,
                )
            except ValueError as exc:
                # 业务参数校验失败：原样抛出，调用方可修正后重试。
                _emit_audit_log(
                    audit_logger,
                    tool_name=tool_name,
                    status="invalid_arguments",
                    duration_ms=_elapsed_ms(started),
                    arguments=arguments,
                    timeout_seconds=normalized_timeout,
                    error=exc,
                )
                raise
            except ToolTimeoutError as exc:
                # 必须放在 RuntimeError 之前：ToolTimeoutError 是其子类。
                _emit_audit_log(
                    audit_logger,
                    tool_name=tool_name,
                    status="timeout",
                    duration_ms=_elapsed_ms(started),
                    arguments=arguments,
                    timeout_seconds=normalized_timeout,
                    error=exc,
                )
                raise
            except RuntimeError as exc:
                # 工具层已归一化过的运行期错误：原样抛出。
                _emit_audit_log(
                    audit_logger,
                    tool_name=tool_name,
                    status="error",
                    duration_ms=_elapsed_ms(started),
                    arguments=arguments,
                    timeout_seconds=normalized_timeout,
                    error=exc,
                )
                raise
            except Exception as exc:
                # 未预期异常统一包装为 RuntimeError，并保留原始异常链。
                error = RuntimeError(
                    f"工具执行失败（tool={tool_name}）："
                    f"{type(exc).__name__}: {exc}"
                )
                _emit_audit_log(
                    audit_logger,
                    tool_name=tool_name,
                    status="error",
                    duration_ms=_elapsed_ms(started),
                    arguments=arguments,
                    timeout_seconds=normalized_timeout,
                    error=error,
                )
                raise error from exc

            # 3. 调用成功：记录 ok 审计并原样返回工具结果。
            _emit_audit_log(
                audit_logger,
                tool_name=tool_name,
                status="ok",
                duration_ms=_elapsed_ms(started),
                arguments=arguments,
                timeout_seconds=normalized_timeout,
                error=None,
            )
            return result

        return wrapper

    return decorator
