"""MCP 适配层：把现有进程内工具暴露给外部 MCP 客户端。

定位
----
本模块是项目的**可选适配层**，不属于主链路依赖：

- 项目正常启动、LangGraph 编排和脚本运行仍然直接调用
  ``app/tools/*.py`` 中的进程内函数，不启动 MCP Server；
- 只有需要让 Claude Desktop、Claude Code、Cursor、VS Code 等
  MCP 客户端调用研镜工具时，才单独运行本模块（默认 stdio 传输）；
- 除本模块外，核心代码不导入 ``mcp`` SDK；未安装 ``mcp`` 包
  也不影响主项目和核心工具运行。

职责边界
--------
- 只负责工具注册、schema 声明和异常转换；
- 不复制、不改写财务/指标业务逻辑，所有计算和校验仍由
  ``app.tools.financials``、``app.tools.metrics`` 负责；
- 不暴露 ``db_path`` 等本地路径参数，外部客户端只能读取项目默认数据库；
- 工具层抛出的 ``ValueError`` / ``RuntimeError`` 转换为 MCP ``ToolError``，
  让客户端/模型看到可读、可修正的错误信息；其他未预期异常交给 SDK 按
  crash 处理并记录 traceback，不向客户端泄漏内部细节。
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from mcp.server import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp.types import ToolAnnotations

from app.tools.financials import get_financials as _get_financials
from app.tools.metrics import calc_metrics as _calc_metrics

# 研镜 MCP Server 实例。工具注册到该对象上，供标准 MCP 客户端发现和调用。
mcp = MCPServer(
    "ResearchLens",
    instructions=(
        "研镜 ResearchLens 的 A 股投研工具服务。当前提供："
        "get_financials 查询单只股票最近若干期财务原始科目；"
        "calc_metrics 计算 ROE、毛利率、同比、PE、PB 并返回公式与输入。"
        "所有数据来自本地 DuckDB，只读、不联网，仅用于研究，不构成投资建议。"
    ),
    version="0.1.0",
)

# 两个工具都只读本地数据库、不访问外部网络。
_READ_ONLY_ANNOTATIONS = ToolAnnotations(
    read_only_hint=True,
    open_world_hint=False,
)


def _call_tool(func: Callable[..., dict[str, Any]], *args, **kwargs) -> dict[str, Any]:
    """调用工具层函数，并把预期异常转换为 MCP ToolError。

    参数
    ----
    func:
        被适配的进程内工具函数。
    *args / **kwargs:
        透传给工具函数的参数。

    返回
    ----
    dict[str, Any]
        工具函数的原始结构化返回结果。

    异常
    ----
    ToolError
        工具层抛出 ``ValueError``（参数/格式非法）或 ``RuntimeError``
        （数据库路径/查询等可说明的运行时错误）时转换而来；错误信息原样
        保留，便于模型修正调用。
    """
    try:
        return func(*args, **kwargs)
    except (ValueError, RuntimeError) as exc:
        # 只转换可预期的参数/运行时错误；其他异常交给 SDK 记录堆栈不泄露内部细节。
        raise ToolError(str(exc)) from exc


@mcp.tool(annotations=_READ_ONLY_ANNOTATIONS)
def get_financials(code: str, periods: int = 4) -> dict[str, Any]:
    """按股票代码查询最近若干期财务原始科目数据。

    参数
    ----
    code:
        6 位 A 股代码字符串，例如 "601088"。
    periods:
        返回最近多少期报告数据，默认 4，必须是 1 到 40 之间的正整数。

    返回
    ----
    dict
        包含 code、company_name、periods 的结构化数据；每期包含
        period、revenue、net_profit、total_assets、total_liabilities、
        equity、minority_interest、operating_cash_flow、gross_profit、
        total_shares、income_missing、balance_missing。
        利润表/现金流量表字段为报告期年初至今累计口径，缺失值返回 null。

    说明
    ----
    数据来自本地 DuckDB 的 financial_report / stock 表，只读、不联网。
    """
    return _call_tool(_get_financials, code=code, periods=periods)


@mcp.tool(annotations=_READ_ONLY_ANNOTATIONS)
def calc_metrics(code: str, metrics: list[str], period: str) -> dict[str, Any]:
    """计算指定股票、指定报告期的财务/估值指标并返回公式与输入。

    参数
    ----
    code:
        6 位 A 股代码字符串，例如 "601088"。
    metrics:
        要计算的指标名称列表，可选值：roe、gross_margin、revenue_yoy、
        profit_yoy、pe、pb。
    period:
        报告期，支持 YYYY-MM-DD 和 YYYYMMDD 两种格式。

    返回
    ----
    dict
        包含 code、company_name、period、metrics 的结构化结果；
        每个指标包含 value、formula、inputs、reason。比率返回小数，
        无法计算时 value 为 null 且 reason 说明原因。

    说明
    ----
    报表缺失、分母非法或输入缺失时不会补 0；PE 使用 TTM 净利润，
    PE/PB 股价取报告期末及之前最近一个交易日的收盘价。只读、不联网。
    """
    return _call_tool(
        _calc_metrics,
        code=code,
        metrics=metrics,
        period=period,
    )


if __name__ == "__main__":
    # 默认 stdio 传输：由 MCP 宿主作为子进程启动，通过 stdin/stdout 通信。
    mcp.run()
