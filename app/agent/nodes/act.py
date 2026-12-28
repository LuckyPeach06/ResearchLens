"""Act 节点：执行计划中的工具步骤并记录工具调用结果。

节点位于 retrieve 之后，读取 planner/参数解析节点准备好的结构化计划
``state.plan``，按顺序执行其中 ``step == "act"`` 的步骤，并把每次调用
记录为一条 ``ToolResult`` 写入 ``state.tool_results``：

1. 只执行 ``step == "act"`` 且工具名非空的步骤，参数直接取
   ``step["args"]``（由参数解析节点填充）；
2. 通过工具注册表分发到真实工具函数，以关键字参数解包调用；
3. 成功时记录工具返回值、耗时和 ``status="ok"``；
4. 单个步骤失败（参数错误、运行期异常、超时或未知工具）记录为
   ``status="error"``、``result=None`` 并继续执行后续独立步骤；
5. 所有 act 步骤执行完后，若有失败则汇总写入一条面向用户的
   ``notices`` 提示；完整错误信息只保留在 ``tool_results.error`` 中。

当前 act 步骤之间按相互独立的工具调用处理，不做步骤间数据依赖的级联跳过。
"""

from __future__ import annotations

from collections.abc import Callable
from copy import deepcopy
from time import perf_counter
from typing import Any

from app.agent.state import ResearchState, ToolResult
from app.tools.backtest import run_factor_backtest
from app.tools.factors import calc_factor_panel, calc_factors
from app.tools.financials import get_financials
from app.tools.guard import ToolTimeoutError
from app.tools.metrics import calc_metrics, calc_metrics_series
from app.tools.screener import screen_stocks


# act 节点允许调用的工具注册表：工具名必须与 planner 计划中的 tool 一致。
ACT_TOOL_REGISTRY: dict[str, Callable[..., Any]] = {
    "get_financials": get_financials,
    "calc_metrics": calc_metrics,
    "calc_metrics_series": calc_metrics_series,
    "screen_stocks": screen_stocks,
    "calc_factors": calc_factors,
    "calc_factor_panel": calc_factor_panel,
    "run_factor_backtest": run_factor_backtest,
}

# 工具名到面向用户中文名称的映射，用于失败提示文案。
TOOL_LABELS: dict[str, str] = {
    "get_financials": "财务数据查询",
    "calc_metrics": "指标计算",
    "calc_metrics_series": "指标趋势",
    "screen_stocks": "股票筛选",
    "calc_factors": "因子计算",
    "calc_factor_panel": "因子排名",
    "run_factor_backtest": "因子回测",
}

# 部分工具失败时的汇总提示模板。
PARTIAL_FAILURE_NOTICE_TEMPLATE = (
    "工具调用失败（{tools}），相关结论已降级，仅供参考。"
)

# 所有 act 步骤都失败时的汇总提示模板。
ALL_FAILED_NOTICE_TEMPLATE = (
    "工具调用失败（{tools}），无法获得结构化财务数据，"
    "请基于检索证据回答或说明信息不足。"
)

# 未知工具名的错误信息模板。
UNKNOWN_TOOL_ERROR_TEMPLATE = "工具未注册：{tool}"

__all__ = [
    "ACT_TOOL_REGISTRY",
    "ALL_FAILED_NOTICE_TEMPLATE",
    "PARTIAL_FAILURE_NOTICE_TEMPLATE",
    "TOOL_LABELS",
    "UNKNOWN_TOOL_ERROR_TEMPLATE",
    "act",
]


def _elapsed_ms(started: float) -> float:
    """计算从计时起点到当前的毫秒耗时。

    参数
    ----
    started:
        ``time.perf_counter()`` 记录的起始时间。

    返回
    ----
    float
        耗时毫秒数，保留 3 位小数，与工具审计日志的精度保持一致。
    """
    return round((perf_counter() - started) * 1000, 3)


def _tool_label(tool: str) -> str:
    """把工具名转换为面向用户的中文标签。

    参数
    ----
    tool:
        计划步骤中的工具名。

    返回
    ----
    str
        已注册工具返回中文名称；未知工具原样返回工具名。
    """
    return TOOL_LABELS.get(tool, tool)


def _format_error(exc: Exception) -> str:
    """把工具调用抛出的异常转换为记录到 ToolResult.error 的文本。

    参数
    ----
    exc:
        工具调用过程中捕获的异常。

    返回
    ----
    str
        错误描述文本。超时异常会加上“工具调用超时：”前缀；其它异常
        使用异常自身的消息，消息为空时退回到异常类名。
    """
    if isinstance(exc, ToolTimeoutError):
        return f"工具调用超时：{exc}"
    # 异常消息为空时退回类名，保证 error 字段始终有可读内容。
    message = str(exc).strip()
    return message or exc.__class__.__name__


def _build_tool_result(
    tool: str,
    args: dict[str, Any],
    *,
    result: Any,
    error: str | None,
    duration_ms: float,
) -> ToolResult:
    """构造一条符合 ToolResult 契约的工具调用记录。

    参数
    ----
    tool:
        工具名。
    args:
        实际传给工具的关键字参数字典；会深拷贝保存，避免后续修改影响
        记录内容。
    result:
        工具返回值；失败时为 None。
    error:
        失败时的错误信息；成功时为 None。
    duration_ms:
        本次工具调用耗时（毫秒）。

    返回
    ----
    ToolResult
        包含 tool / code / period / args / result / status / error /
        duration_ms 八个字段的调用记录；``status`` 根据 ``error`` 是否为
        None 取 ``"ok"`` 或 ``"error"``。
    """
    # 深拷贝参数，防止工具或后续节点修改影响已记录的调用明细。
    code = args.get("code")
    period = args.get("period")
    return {
        "tool": tool,
        "code": code if isinstance(code, str) else None,
        "period": period if isinstance(period, str) else None,
        "args": deepcopy(args),
        "result": result,
        "status": "error" if error is not None else "ok",
        "error": error,
        "duration_ms": duration_ms,
    }


def _execute_tool(tool: str, args: dict[str, Any]) -> ToolResult:
    """执行一次工具调用并返回 ToolResult，所有工具异常在此归一记录。

    参数
    ----
    tool:
        计划步骤中的工具名。
    args:
        传给工具的关键字参数字典。

    返回
    ----
    ToolResult
        成功或失败的调用记录；本函数不向外抛出工具调用异常。

    说明
    ----
    - 工具名不在 ``ACT_TOOL_REGISTRY`` 中时不调用任何函数，直接记录
      ``error``，耗时记 0.0；
    - 工具调用边界捕获 ``Exception``（不捕获 ``KeyboardInterrupt`` 等
      ``BaseException``），参数错误、运行期错误、超时和意外异常都转为
      ``status="error"``，保证单个工具失败不会中断工作流。
    """
    tool_func = ACT_TOOL_REGISTRY.get(tool)
    if tool_func is None:
        # 未注册工具直接记录失败，不尝试导入或反射调用未知函数。
        error = UNKNOWN_TOOL_ERROR_TEMPLATE.format(tool=tool)
        return _build_tool_result(
            tool,
            args,
            result=None,
            error=error,
            duration_ms=0.0,
        )

    # 计时并统一捕获工具异常：参数错误、运行期错误、超时都转成 error 记录。
    started = perf_counter()
    try:
        result = tool_func(**args)
    except Exception as exc:
        return _build_tool_result(
            tool,
            args,
            result=None,
            error=_format_error(exc),
            duration_ms=_elapsed_ms(started),
        )
    return _build_tool_result(
        tool,
        args,
        result=result,
        error=None,
        duration_ms=_elapsed_ms(started),
    )


def _format_failed_tools(failed_tools: list[str]) -> str:
    """把失败工具名列表转换为去重后的中文标签文本。

    参数
    ----
    failed_tools:
        失败的（或未注册的）工具名列表，按执行顺序排列。

    返回
    ----
    str
        以顿号连接的中文标签，例如“财务数据查询、指标计算”；未知工具
        使用原始工具名，重复标签只保留一次。
    """
    # 失败工具可能重复（例如多公司展开后同名工具失败），标签先去重。
    labels: list[str] = []
    for tool in failed_tools:
        label = _tool_label(tool)
        if label not in labels:
            labels.append(label)
    return "、".join(labels)


def _build_failure_notice(
    failed_tools: list[str],
    total_steps: int,
) -> str:
    """根据失败范围生成一条面向用户的降级提示。

    参数
    ----
    failed_tools:
        失败工具名列表。
    total_steps:
        本次执行的 act 步骤总数。

    返回
    ----
    str
        全部 act 步骤均失败时返回全部失败文案，否则返回部分失败文案；
        均不暴露异常堆栈或内部错误细节。
    """
    tools_text = _format_failed_tools(failed_tools)
    if len(failed_tools) >= total_steps:
        return ALL_FAILED_NOTICE_TEMPLATE.format(tools=tools_text)
    return PARTIAL_FAILURE_NOTICE_TEMPLATE.format(tools=tools_text)


def act(state: ResearchState) -> dict[str, Any]:
    """执行计划中的 act 工具步骤，收集 tool_results 并处理失败降级。

    参数
    ----
    state:
        LangGraph 共享状态。读取 ``plan``：其中 ``step == "act"`` 且
        ``tool`` 非空的步骤会被依次执行，调用参数取自对应步骤的
        ``args``（由参数解析节点填充，缺失时按空参数字典处理）。

    返回
    ----
    dict[str, Any]
        增量状态字典：

        - ``{"tool_results": [...]}``：每个 act 步骤对应一条
          ``ToolResult``；没有 act 步骤时为空列表；
        - 存在失败步骤时额外包含 ``notices``：一条汇总降级提示；
        - 全部成功或没有 act 步骤时不写 ``notices``。

    说明
    ----
    - 不修改传入的 state 和计划步骤；
    - 单个步骤失败不会中断后续独立 act 步骤；
    - 非 act 步骤（retrieve / compose）和工具名为空的步骤直接跳过；
    - 未注册工具名、参数错误、运行期异常和超时都会记录为 ``error``。
    """
    results: list[ToolResult] = []
    plan = state.get("plan")
    steps = plan if isinstance(plan, list) else []

    # 1. 按计划顺序执行 act 步骤；参数直接使用参数解析节点写入的 args。
    for step in steps:
        if not isinstance(step, dict):
            continue
        if step.get("step") != "act":
            continue
        tool = step.get("tool")
        if not isinstance(tool, str) or not tool.strip():
            continue
        raw_args = step.get("args")
        # 参数解析节点未填 args 时按空参数执行，由工具守卫校验并记录失败。
        args = raw_args if isinstance(raw_args, dict) else {}
        results.append(_execute_tool(tool, args))

    # 2. 汇总结果；存在失败时写入一条面向用户的降级提示。
    update: dict[str, Any] = {"tool_results": results}
    failed_tools = [
        item["tool"] for item in results if item["status"] == "error"
    ]
    if failed_tools:
        # 只暴露汇总提示，不把堆栈或内部错误细节直接写进 notices。
        update["notices"] = [
            _build_failure_notice(failed_tools, len(results))
        ]
    return update
