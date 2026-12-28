"""公共异常信息构造器。

本模块集中维护跨模块复用的异常文案，避免各业务模块出现大量重复、
措辞和标点不一致的错误字符串。

职责边界
--------
- 这里只负责生成错误信息，不改变异常类型：
  - 参数校验失败由调用方继续抛出 ``ValueError``；
  - 数据库路径或运行时错误由调用方继续抛出 ``RuntimeError``；
- 业务专属错误（如 chunk 字段校验、PDF 文件校验、配置缺失、公告字段
  缺失等）留在各自模块，避免把公共模块做成杂项字典。
"""

from __future__ import annotations

from pathlib import Path


def stock_code_error(field_name: str = "code", value: object | None = None) -> str:
    """构造股票代码校验失败的错误信息。

    参数
    ----
    field_name:
        字段名称，默认 ``"code"``；数据层可传入“股票代码”等业务名称。
    value:
        可选的非法输入值；传入时在错误信息中附带实际值，便于排查。
        类型不合法时调用方通常不传该参数，使用统一的格式示例文案。

    返回
    ----
    str
        包含字段名和 6 位数字格式要求的错误信息。
    """
    if value is None:
        return f"{field_name} 必须是 6 位数字字符串，例如 '601088'"
    return f"{field_name} 必须是 6 位数字字符串，实际为：{value!r}"


def empty_string_error(field_name: str) -> str:
    """构造空字符串校验失败的错误信息。"""
    return f"{field_name} 不能为空"


def positive_int_error(field_name: str) -> str:
    """构造正整数类型/取值范围校验失败的错误信息。"""
    return f"{field_name} 必须是正整数"


def positive_int_range_error(
    field_name: str,
    max_value: int,
    value: object,
) -> str:
    """构造正整数超过上限时的错误信息。

    参数
    ----
    field_name:
        字段名称。
    max_value:
        允许的最大值（下限固定为 1）。
    value:
        实际传入的值。
    """
    return f"{field_name} 必须在 1 到 {max_value} 之间，实际为：{value!r}"


def non_negative_int_error(field_name: str, value: object = None) -> str:
    """构造非负整数校验失败的错误信息。"""
    return f"{field_name} 必须是非负整数，实际为：{value!r}"


def invalid_date_format_error(
    field_name: str,
    value: object,
    *,
    allow_compact: bool = False,
) -> str:
    """构造日期格式不合法的错误信息。

    参数
    ----
    field_name:
        字段名称，例如 ``period``、``公告日期``。
    value:
        实际传入的值。
    allow_compact:
        是否允许 ``YYYYMMDD`` 紧凑格式；用于生成对应的格式提示。
    """
    formats = "YYYY-MM-DD 或 YYYYMMDD" if allow_compact else "YYYY-MM-DD"
    return f"{field_name} 格式不合法，应为 {formats}，实际为：{value!r}"


def invalid_date_value_error(field_name: str, value: object) -> str:
    """构造日期格式正确但日历值不存在时的错误信息。"""
    return f"{field_name} 不是合法日期，实际为：{value!r}"


def database_not_found_error(path: str | Path) -> str:
    """构造数据库文件不存在时的错误信息。

    文案保留“财务数据库不存在”的既有表述，兼容现有测试和调用方预期。
    """
    return f"财务数据库不存在：{path}"


def database_query_failed_error(
    code: str | None,
    period: str | None,
    exc: BaseException,
) -> str:
    """构造工具层数据库查询失败时的错误信息。

    参数
    ----
    code:
        规范化后的股票代码；不针对单只股票的查询传 None。
    period:
        报告期字符串；不涉及报告期的查询传 None。
    exc:
        底层异常，错误信息中保留异常类型和原因。
    """
    # 只拼接实际存在的查询维度，避免无意义的 code=None/period=None。
    context_parts: list[str] = []
    if code is not None:
        context_parts.append(f"code={code}")
    if period is not None:
        context_parts.append(f"period={period}")

    context = f"（{', '.join(context_parts)}）" if context_parts else ""
    return (
        f"查询财务数据失败{context}："
        f"{type(exc).__name__}: {exc}"
    )


__all__ = [
    "database_not_found_error",
    "database_query_failed_error",
    "empty_string_error",
    "invalid_date_format_error",
    "invalid_date_value_error",
    "non_negative_int_error",
    "positive_int_error",
    "positive_int_range_error",
    "stock_code_error",
]
