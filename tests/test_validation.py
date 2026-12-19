"""公共参数校验函数测试。

覆盖 app.common.validation 中每个校验函数：
1. 合法输入返回规范化结果；
2. 非法类型、格式、边界值抛出 ValueError；
3. 错误信息来自公共异常文案构造器，包含字段名和必要的实际值。
"""

from datetime import date

import pytest

from app.common.validation import (
    parse_date,
    validate_non_empty_str,
    validate_non_negative_int,
    validate_positive_int,
    validate_stock_code,
)


# ---------------------------------------------------------------------------
# validate_stock_code
# ---------------------------------------------------------------------------

def test_validate_stock_code_accepts_and_normalizes():
    """合法 6 位代码可通过，首尾空白会被去掉。"""
    assert validate_stock_code("601088") == "601088"
    assert validate_stock_code("  600519  ") == "600519"


@pytest.mark.parametrize(
    "value",
    [
        None,
        601088,
        601088.0,
        "",
        "   ",
        "60108",
        "6010880",
        "601088.SH",
        "SH601088",
        "abcdef",
        "６０１０８８",
        "601 088",
    ],
)
def test_validate_stock_code_rejects_invalid_values(value):
    """非字符串、非 6 位 ASCII 数字、带后缀和全角数字都被拒绝。"""
    with pytest.raises(ValueError, match="code 必须是 6 位数字字符串"):
        validate_stock_code(value)


def test_validate_stock_code_supports_custom_field_name_and_actual_value():
    """字段名可定制，字符串格式错误时附带实际值。"""
    with pytest.raises(ValueError, match="股票代码 必须是 6 位数字字符串"):
        validate_stock_code("601088.SH", field_name="股票代码")

    with pytest.raises(ValueError, match="实际为：'601088\\.SH'"):
        validate_stock_code("601088.SH")


# ---------------------------------------------------------------------------
# validate_non_empty_str
# ---------------------------------------------------------------------------

def test_validate_non_empty_str_returns_original_string():
    """校验通过时返回原字符串，不改变内部空白。"""
    assert validate_non_empty_str("测试 查询", "query") == "测试 查询"
    assert validate_non_empty_str(" 问题 ", "query") == " 问题 "


@pytest.mark.parametrize("value", [None, 123, "", "   ", "\n\t"])
def test_validate_non_empty_str_rejects_invalid_values(value):
    """非字符串或空白字符串抛 ValueError。"""
    with pytest.raises(ValueError, match="query 不能为空"):
        validate_non_empty_str(value, "query")


# ---------------------------------------------------------------------------
# validate_positive_int
# ---------------------------------------------------------------------------

def test_validate_positive_int_accepts_valid_values_and_upper_bound():
    """正整数和上限边界值通过校验，并原样返回。"""
    assert validate_positive_int(1, "top_k") == 1
    assert validate_positive_int(40, "periods", max_value=40) == 40


@pytest.mark.parametrize("value", [0, -1, True, False, 1.5, "4", None])
def test_validate_positive_int_rejects_invalid_values(value):
    """bool、非 int、0 和负数统一抛 ValueError。"""
    with pytest.raises(ValueError, match="top_k 必须是正整数"):
        validate_positive_int(value, "top_k")


def test_validate_positive_int_rejects_value_above_max():
    """超过 max_value 时错误信息包含字段名、上限和实际值。"""
    with pytest.raises(ValueError, match="periods 必须在 1 到 40 之间，实际为：41"):
        validate_positive_int(41, "periods", max_value=40)


# ---------------------------------------------------------------------------
# validate_non_negative_int
# ---------------------------------------------------------------------------

def test_validate_non_negative_int_accepts_zero_and_positive():
    """非负整数允许 0 和正整数。"""
    assert validate_non_negative_int(0, "chunk_index") == 0
    assert validate_non_negative_int(5, "chunk_index") == 5


@pytest.mark.parametrize("value", [-1, True, False, 1.0, "0", None])
def test_validate_non_negative_int_rejects_invalid_values(value):
    """负数、bool、非 int 抛 ValueError，并包含实际值。"""
    with pytest.raises(ValueError, match="chunk_index 必须是非负整数"):
        validate_non_negative_int(value, "chunk_index")


# ---------------------------------------------------------------------------
# parse_date
# ---------------------------------------------------------------------------

def test_parse_date_accepts_dash_format_and_trims_whitespace():
    """默认接受 YYYY-MM-DD，并允许首尾空白。"""
    assert parse_date("2025-12-31") == date(2025, 12, 31)
    assert parse_date("  2025-03-31  ", "period") == date(2025, 3, 31)
    assert parse_date("2024-02-29") == date(2024, 2, 29)


def test_parse_date_accepts_compact_format_when_enabled():
    """allow_compact=True 时兼容 YYYYMMDD。"""
    assert parse_date("20251231", allow_compact=True) == date(2025, 12, 31)
    assert parse_date(" 20010827 ", "period", allow_compact=True) == date(
        2001, 8, 27
    )


def test_parse_date_rejects_compact_format_when_disabled():
    """默认不允许 YYYYMMDD 紧凑格式。"""
    with pytest.raises(ValueError, match="应为 YYYY-MM-DD"):
        parse_date("20251231")


@pytest.mark.parametrize(
    "value",
    [
        None,
        20251231,
        "",
        "   ",
        "2025/12/31",
        "2025-1-1",
        "2025-12-31 00:00:00",
        "abcdefgh",
        "2025123",
    ],
)
def test_parse_date_rejects_invalid_format(value):
    """非字符串或非允许格式抛 ValueError，并包含字段名。"""
    with pytest.raises(ValueError, match="period"):
        parse_date(value)


@pytest.mark.parametrize("value", ["2025-02-30", "2025-13-01", "2025-00-10"])
def test_parse_date_rejects_nonexistent_calendar_date(value):
    """格式正确但日期不存在时抛 ValueError，并提示不是合法日期。"""
    with pytest.raises(ValueError, match="period 不是合法日期"):
        parse_date(value)


def test_parse_date_compact_rejects_nonexistent_calendar_date():
    """紧凑格式同样校验日历日期是否真实存在。"""
    with pytest.raises(ValueError, match="不是合法日期"):
        parse_date("20250230", "period", allow_compact=True)


def test_parse_date_supports_custom_field_name():
    """自定义字段名会出现在格式错误信息中。"""
    with pytest.raises(ValueError, match="公告日期 格式不合法"):
        parse_date("2026/03/31", "公告日期")
