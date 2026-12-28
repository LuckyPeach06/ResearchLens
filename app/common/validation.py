"""公共参数校验函数。

本模块集中提供跨 tools / rag / data 层复用的基础参数校验，统一输入
边界和错误文案。异常类型保持为 ``ValueError``，具体文案由
``app.common.errors`` 生成。

设计原则
--------
- 只校验“通用基础类型/格式”，业务规则（如指标白名单、chunk schema、
  PDF 校验、权重范围）仍留在各自模块；
- 校验通过后返回规范化结果，调用方应使用返回值而不是继续使用原始输入，
  避免首尾空白等输入差异导致后续查询条件不一致。
"""

from __future__ import annotations

import re
from datetime import date, datetime

from app.common import errors


# 股票代码格式：固定 6 位 ASCII 数字，拒绝全角数字等 Unicode 数字。
_CODE_PATTERN = re.compile(r"[0-9]{6}")

# 日期格式：仅允许 4 位年-2 位月-2 位日和 8 位紧凑数字两种写法。
_DATE_DASH_PATTERN = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}")
_DATE_COMPACT_PATTERN = re.compile(r"[0-9]{8}")


def validate_stock_code(value: object, field_name: str = "code") -> str:
    """校验并规范化 6 位股票代码。

    参数
    ----
    value:
        待校验的股票代码。
    field_name:
        字段名，默认 ``"code"``，用于生成错误信息。

    返回
    ----
    str
        去掉首尾空白后的 6 位股票代码。

    异常
    ----
    ValueError
        value 不是字符串，或去除空白后不是 6 位 ASCII 数字时抛出。
    """
    # 代码必须是纯字符串，且规范化后只允许 6 位 ASCII 数字。
    if not isinstance(value, str):
        raise ValueError(errors.stock_code_error(field_name))

    normalized = value.strip()
    if not _CODE_PATTERN.fullmatch(normalized):
        raise ValueError(errors.stock_code_error(field_name, value))
    return normalized


def validate_non_empty_str(value: object, field_name: str) -> str:
    """校验非空字符串参数。

    参数
    ----
    value:
        待校验的字符串。
    field_name:
        字段名，用于生成错误信息。

    返回
    ----
    str
        原始字符串。这里不返回 ``strip()`` 后的结果，避免改变查询文本
        或用户输入中的内部空白。

    异常
    ----
    ValueError
        value 不是字符串，或去除首尾空白后为空时抛出。
    """
    # 只判断非空，不返回 strip 结果，保留查询文本/用户输入中的原始空白。
    if not isinstance(value, str) or not value.strip():
        raise ValueError(errors.empty_string_error(field_name))
    return value


def validate_positive_int(
    value: object,
    field_name: str,
    *,
    max_value: int | None = None,
) -> int:
    """校验正整数参数。

    参数
    ----
    value:
        待校验的值；``bool`` 也被拒绝（Python 中 True == 1）。
    field_name:
        字段名，用于生成错误信息。
    max_value:
        可选的最大值；传入时要求 ``1 <= value <= max_value``。

    返回
    ----
    int
        校验通过后的整数。

    异常
    ----
    ValueError
        value 不是非 bool 的 int、value <= 0，或超过 max_value 时抛出。
    """
    # bool 是 int 子类，必须单独拒绝 True/False，避免被当成 1/0。
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(errors.positive_int_error(field_name))

    if max_value is not None and value > max_value:
        raise ValueError(
            errors.positive_int_range_error(field_name, max_value, value)
        )
    return value


def validate_non_negative_int(value: object, field_name: str) -> int:
    """校验非负整数参数（允许 0）。

    参数
    ----
    value:
        待校验的值；``bool`` 同样拒绝。
    field_name:
        字段名，用于生成错误信息。

    返回
    ----
    int
        校验通过后的非负整数。

    异常
    ----
    ValueError
        value 不是非 bool 的 int，或 value < 0 时抛出。
    """
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(errors.non_negative_int_error(field_name, value))
    return value


def parse_date(
    value: object,
    field_name: str = "period",
    *,
    allow_compact: bool = False,
) -> date:
    """校验日期字符串并解析为 ``date``。

    参数
    ----
    value:
        日期字符串。默认只接受 ``YYYY-MM-DD``；allow_compact=True 时
        额外接受 ``YYYYMMDD``。
    field_name:
        字段名，默认 ``"period"``，用于生成错误信息。
    allow_compact:
        是否允许 8 位紧凑日期格式。

    返回
    ----
    date
        解析后的日期对象；调用方可按需用 ``isoformat()`` 输出
        ``YYYY-MM-DD`` 字符串。

    异常
    ----
    ValueError
        value 不是字符串、格式不符合允许的写法，或日期在日历中不存在
        （例如 2025-02-30）时抛出。
    """
    if not isinstance(value, str):
        raise ValueError(
            errors.invalid_date_format_error(
                field_name,
                value,
                allow_compact=allow_compact,
            )
        )

    text = value.strip()
    # 先按允许的格式选择解析器，再交给 strptime 校验日历合法性（如 2 月 30 日）。
    if _DATE_DASH_PATTERN.fullmatch(text):
        date_format = "%Y-%m-%d"
    elif allow_compact and _DATE_COMPACT_PATTERN.fullmatch(text):
        date_format = "%Y%m%d"
    else:
        raise ValueError(
            errors.invalid_date_format_error(
                field_name,
                value,
                allow_compact=allow_compact,
            )
        )

    try:
        return datetime.strptime(text, date_format).date()
    except ValueError:
        raise ValueError(
            errors.invalid_date_value_error(field_name, value)
        ) from None


__all__ = [
    "parse_date",
    "validate_non_empty_str",
    "validate_non_negative_int",
    "validate_positive_int",
    "validate_stock_code",
]
