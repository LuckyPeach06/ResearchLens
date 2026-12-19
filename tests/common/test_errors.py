"""公共异常信息构造器测试。

验证 app.common.errors 中的文案构造函数：
- 包含关键字段名和实际值；
- 保持工具层已依赖的关键文案，例如“code 必须是 6 位数字字符串”；
- 日期格式提示能区分是否允许紧凑格式。
"""

from pathlib import Path

from app.common import errors


def test_stock_code_error_without_value():
    """未提供实际值时返回带示例的统一格式提示。"""
    assert errors.stock_code_error() == "code 必须是 6 位数字字符串，例如 '601088'"
    assert errors.stock_code_error("股票代码") == (
        "股票代码 必须是 6 位数字字符串，例如 '601088'"
    )


def test_stock_code_error_with_value_includes_repr():
    """提供实际值时错误信息附带 repr，便于定位非法输入。"""
    message = errors.stock_code_error(value="601088.SH")

    assert message.startswith("code 必须是 6 位数字字符串")
    assert "实际为：'601088.SH'" in message


def test_empty_string_error():
    """空字符串错误信息包含字段名。"""
    assert errors.empty_string_error("query") == "query 不能为空"


def test_positive_int_errors():
    """正整数类型错误和范围错误分别生成对应文案。"""
    assert errors.positive_int_error("top_k") == "top_k 必须是正整数"

    message = errors.positive_int_range_error("periods", 40, 41)
    assert message == "periods 必须在 1 到 40 之间，实际为：41"


def test_non_negative_int_error():
    """非负整数错误信息包含字段名和实际值。"""
    message = errors.non_negative_int_error("chunk_index", -1)

    assert "chunk_index" in message
    assert "必须是非负整数" in message
    assert "-1" in message


def test_invalid_date_format_error_respects_compact_flag():
    """日期格式文案根据 allow_compact 显示允许的格式。"""
    strict_message = errors.invalid_date_format_error("period", "2025/12/31")
    compact_message = errors.invalid_date_format_error(
        "period",
        "2025/12/31",
        allow_compact=True,
    )

    assert "应为 YYYY-MM-DD" in strict_message
    assert "YYYYMMDD" not in strict_message
    assert "YYYY-MM-DD 或 YYYYMMDD" in compact_message
    assert "'2025/12/31'" in compact_message


def test_invalid_date_value_error():
    """日历日期非法时错误信息包含实际值。"""
    message = errors.invalid_date_value_error("公告日期", "2025-02-30")

    assert "公告日期 不是合法日期" in message
    assert "'2025-02-30'" in message


def test_database_not_found_error(tmp_path):
    """数据库不存在文案保留“财务数据库不存在”表述。"""
    db_path = tmp_path / "missing.duckdb"

    assert errors.database_not_found_error(db_path) == (
        f"财务数据库不存在：{db_path}"
    )
    assert errors.database_not_found_error("data/x.duckdb") == (
        "财务数据库不存在：data/x.duckdb"
    )


def test_database_query_failed_error_with_and_without_period():
    """查询失败文案包含 code、可选 period 和底层异常信息。"""
    cause = ValueError("boom")

    without_period = errors.database_query_failed_error("601088", None, cause)
    with_period = errors.database_query_failed_error("601088", "2025-12-31", cause)

    assert without_period == "查询财务数据失败（code=601088）：ValueError: boom"
    assert with_period == (
        "查询财务数据失败（code=601088, period=2025-12-31）：ValueError: boom"
    )
