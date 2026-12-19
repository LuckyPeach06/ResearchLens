"""工具层统一守卫测试。

测试目标：
1. 参数绑定校验：缺参、多余位置参数、未知关键字参数被统一转换为
   ``ValueError``，且不执行工具函数体；
2. 超时兜底：超时抛出 ``ToolTimeoutError`` 并记录 ``timeout`` 审计；
3. 异常归一：业务 ``ValueError`` / ``RuntimeError`` 原样透传，未预期
   异常包装为 ``RuntimeError`` 并保留原始异常链；
4. 审计日志：字段完整、JSON 可解析、排除 ``db_path``、长文本截断，
   审计写入失败不影响工具返回；
5. 四个真实工具均已套用守卫，非法参数在访问数据库或外部服务前被拦截。

所有测试均不联网、不读取真实 DuckDB；真实工具相关用例只触发参数校验
阶段的 ``ValueError``。
"""

import inspect
import json
import logging
import time
from datetime import datetime

import pytest

from app.tools.disclosures import search_disclosures
from app.tools.financials import get_financials
from app.tools.guard import (
    MAX_AUDIT_TEXT_LENGTH,
    TOOL_AUDIT_LOGGER_NAME,
    ToolTimeoutError,
    tool_guard,
)
from app.tools.metrics import calc_metrics
from app.tools.screener import screen_stocks


# ---------------------------------------------------------------------------
# 测试辅助：捕获审计日志
# ---------------------------------------------------------------------------

class _ListHandler(logging.Handler):
    """把日志消息收集到内存列表的测试 Handler。"""

    def __init__(self) -> None:
        super().__init__()
        self.messages: list[str] = []

    def emit(self, record: logging.LogRecord) -> None:
        """收集格式化后的日志消息，不进行任何 IO。"""
        self.messages.append(record.getMessage())


@pytest.fixture
def audit_logger():
    """提供独立的审计 logger 与内存 Handler，避免污染全局日志配置。"""
    logger = logging.getLogger("tests.tool_guard.audit")
    logger.setLevel(logging.INFO)
    logger.propagate = False
    handler = _ListHandler()
    logger.addHandler(handler)
    try:
        yield logger, handler
    finally:
        logger.removeHandler(handler)
        handler.close()


def _last_audit_record(handler: _ListHandler) -> dict:
    """解析最后一条审计日志并断言它是 JSON 对象。"""
    assert handler.messages, "未产生审计日志"
    record = json.loads(handler.messages[-1])
    assert isinstance(record, dict)
    return record


# ---------------------------------------------------------------------------
# 正常路径与审计字段
# ---------------------------------------------------------------------------

def test_guard_returns_result_and_logs_ok(audit_logger):
    """正常调用原样返回结果，保留函数元信息，并记录 ok 审计。"""
    logger, handler = audit_logger
    calls: list[tuple] = []

    @tool_guard(timeout_seconds=2.0, logger=logger)
    def sample_tool(code: str, periods: int = 4, *, db_path=None):
        calls.append((code, periods))
        return {"code": code, "periods": periods}

    result = sample_tool(
        " 601088 ",
        2,
        db_path="C:/secret/research_lens.duckdb",
    )

    assert result == {"code": " 601088 ", "periods": 2}
    assert calls == [(" 601088 ", 2)]
    assert sample_tool.__name__ == "sample_tool"
    assert list(inspect.signature(sample_tool).parameters) == [
        "code",
        "periods",
        "db_path",
    ]

    record = _last_audit_record(handler)
    assert record["tool"] == "sample_tool"
    assert record["status"] == "ok"
    assert record["timeout_seconds"] == 2.0
    assert record["arguments"] == {"code": " 601088 ", "periods": 2}
    assert record["error_type"] is None
    assert record["error_message"] is None
    assert record["duration_ms"] >= 0
    # 时间戳必须是可解析的 ISO 8601 字符串。
    datetime.fromisoformat(record["timestamp"])


def test_guard_uses_default_arguments_in_audit_log(audit_logger):
    """省略默认参数时，审计日志包含应用默认值后的完整参数。"""
    logger, handler = audit_logger

    @tool_guard(timeout_seconds=2.0, logger=logger)
    def sample_tool(code: str, periods: int = 4):
        return code

    assert sample_tool("601088") == "601088"
    record = _last_audit_record(handler)
    assert record["status"] == "ok"
    assert record["arguments"] == {"code": "601088", "periods": 4}


# ---------------------------------------------------------------------------
# 参数绑定校验
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    ("invoke", "expected_fragment"),
    [
        (lambda fn: fn(), "missing a required argument"),
        (lambda fn: fn("601088", 4, "extra"), "too many positional arguments"),
        (
            lambda fn: fn(code="601088", unknown=1),
            "unexpected keyword argument",
        ),
    ],
    ids=["missing-required", "too-many-positional", "unknown-keyword"],
)
def test_guard_rejects_invalid_call_signature_before_execution(
    audit_logger,
    invoke,
    expected_fragment,
):
    """缺参、多余位置参数、未知关键字参数统一转 ValueError 且不执行函数体。"""
    logger, handler = audit_logger
    executed: list[str] = []

    @tool_guard(timeout_seconds=2.0, logger=logger)
    def sample_tool(code: str, periods: int = 4):
        executed.append(code)
        return {"code": code}

    with pytest.raises(ValueError, match="tool=sample_tool") as exc_info:
        invoke(sample_tool)

    assert expected_fragment in str(exc_info.value)
    assert executed == []

    record = _last_audit_record(handler)
    assert record["tool"] == "sample_tool"
    assert record["status"] == "invalid_arguments"
    assert record["error_type"] == "ValueError"
    assert expected_fragment in record["error_message"]


def test_guard_raw_argument_summary_keeps_unknown_keyword(audit_logger):
    """绑定失败时审计仍尽量记录原始参数，便于排查错误调用。"""
    logger, handler = audit_logger

    @tool_guard(timeout_seconds=2.0, logger=logger)
    def sample_tool(code: str):
        return code

    with pytest.raises(ValueError):
        sample_tool(code="601088", unknown="x")

    record = _last_audit_record(handler)
    assert record["status"] == "invalid_arguments"
    assert record["arguments"] == {"code": "601088", "unknown": "x"}


# ---------------------------------------------------------------------------
# 异常归一
# ---------------------------------------------------------------------------

def test_guard_passes_business_value_error_through(audit_logger):
    """工具内部业务校验抛出的 ValueError 原样透传并记为参数错误。"""
    logger, handler = audit_logger

    @tool_guard(timeout_seconds=2.0, logger=logger)
    def rejecting_tool(code: str):
        raise ValueError("code 必须是 6 位数字字符串")

    with pytest.raises(ValueError) as exc_info:
        rejecting_tool("abc")

    assert str(exc_info.value) == "code 必须是 6 位数字字符串"

    record = _last_audit_record(handler)
    assert record["status"] == "invalid_arguments"
    assert record["error_type"] == "ValueError"
    assert record["error_message"] == "code 必须是 6 位数字字符串"
    assert record["arguments"] == {"code": "abc"}


def test_guard_passes_runtime_error_through(audit_logger):
    """工具内部 RuntimeError 原样透传并记为 error。"""
    logger, handler = audit_logger

    @tool_guard(timeout_seconds=2.0, logger=logger)
    def failing_tool(code: str):
        raise RuntimeError("数据库查询失败（code=601088）")

    with pytest.raises(RuntimeError) as exc_info:
        failing_tool("601088")

    assert str(exc_info.value) == "数据库查询失败（code=601088）"

    record = _last_audit_record(handler)
    assert record["status"] == "error"
    assert record["error_type"] == "RuntimeError"
    assert record["error_message"] == "数据库查询失败（code=601088）"


def test_guard_wraps_unexpected_exception_as_runtime_error(audit_logger):
    """未预期异常包装为 RuntimeError，保留 __cause__ 和错误来源信息。"""
    logger, handler = audit_logger

    @tool_guard(timeout_seconds=2.0, logger=logger)
    def broken_tool(code: str):
        raise KeyError("missing-column")

    with pytest.raises(RuntimeError) as exc_info:
        broken_tool("601088")

    error = exc_info.value
    assert "工具执行失败（tool=broken_tool）" in str(error)
    assert "KeyError" in str(error)
    assert isinstance(error.__cause__, KeyError)

    record = _last_audit_record(handler)
    assert record["status"] == "error"
    assert record["error_type"] == "RuntimeError"
    assert "KeyError" in record["error_message"]


# ---------------------------------------------------------------------------
# 超时兜底
# ---------------------------------------------------------------------------

def test_guard_timeout_raises_tool_timeout_error(audit_logger):
    """执行超过超时上限时及时抛出 ToolTimeoutError 并记录 timeout 审计。"""
    logger, handler = audit_logger

    @tool_guard(timeout_seconds=0.05, logger=logger)
    def slow_tool():
        time.sleep(1.0)
        return "late"

    started = time.perf_counter()
    with pytest.raises(ToolTimeoutError) as exc_info:
        slow_tool()
    elapsed = time.perf_counter() - started

    error = exc_info.value
    assert isinstance(error, RuntimeError)
    assert error.tool_name == "slow_tool"
    assert error.timeout_seconds == 0.05
    assert "slow_tool" in str(error)
    assert "0.05s" in str(error)
    # 超时后应立即返回，而不是等待后台线程 sleep 结束。
    assert elapsed < 0.5

    record = _last_audit_record(handler)
    assert record["status"] == "timeout"
    assert record["error_type"] == "ToolTimeoutError"
    assert record["timeout_seconds"] == 0.05
    assert "slow_tool" in record["error_message"]


@pytest.mark.parametrize(
    "bad_timeout",
    [0, -1, 0.0, True, "10", float("inf"), float("nan")],
    ids=["zero-int", "negative", "zero-float", "bool", "string", "inf", "nan"],
)
def test_tool_guard_rejects_invalid_timeout(bad_timeout):
    """非法超时配置在创建装饰器阶段直接报 ValueError。"""
    with pytest.raises(ValueError, match="timeout_seconds"):
        tool_guard(timeout_seconds=bad_timeout)


# ---------------------------------------------------------------------------
# 审计日志脱敏与容错
# ---------------------------------------------------------------------------

def test_guard_audit_arguments_exclude_db_path_and_truncate(audit_logger):
    """审计参数排除 db_path、截断长文本，并安全处理容器和特殊值。"""
    logger, handler = audit_logger
    long_query = "煤" * (MAX_AUDIT_TEXT_LENGTH + 50)
    arbitrary_object = object()

    @tool_guard(timeout_seconds=2.0, logger=logger)
    def sample_tool(query: str, payload=None, db_path=None, extra_items=None):
        return "ok"

    result = sample_tool(
        long_query,
        payload={
            "a": 1,
            "db_path": "nested-local-path",
            "items": list(range(30)),
            "bad_float": float("nan"),
        },
        db_path="C:/local/research_lens.duckdb",
        extra_items={arbitrary_object},
    )

    assert result == "ok"
    record = _last_audit_record(handler)
    arguments = record["arguments"]

    # db_path 在顶层和嵌套字典中都不应出现在审计日志中。
    assert "db_path" not in arguments
    assert "db_path" not in arguments["payload"]

    # 长文本被截断到最大长度并以省略号结尾。
    assert len(arguments["query"]) <= MAX_AUDIT_TEXT_LENGTH
    assert arguments["query"].endswith("...")

    # 长列表只保留前 20 项并追加截断标记。
    assert arguments["payload"]["a"] == 1
    assert arguments["payload"]["items"][:3] == [0, 1, 2]
    assert len(arguments["payload"]["items"]) == 21
    assert "截断" in arguments["payload"]["items"][-1]

    # 非有限浮点数转成字符串，普通对象转成可序列化的 repr 文本。
    assert isinstance(arguments["payload"]["bad_float"], str)
    assert len(arguments["extra_items"]) == 1
    assert isinstance(arguments["extra_items"][0], str)

    # 整条审计日志必须仍是严格 JSON。
    json.dumps(record, ensure_ascii=False, allow_nan=False)


def test_guard_audit_failure_does_not_break_tool_call():
    """审计 logger 抛异常时工具仍正常返回结果。"""

    class _BrokenLogger:
        """模拟日志写入失败的 logger。"""

        def info(self, message: str) -> None:
            raise OSError("audit sink unavailable")

    @tool_guard(timeout_seconds=2.0, logger=_BrokenLogger())
    def sample_tool() -> int:
        return 42

    assert sample_tool() == 42


# ---------------------------------------------------------------------------
# 真实工具集成：确认四个工具都已套用守卫
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    ("func", "invalid_call"),
    [
        (get_financials, lambda: get_financials("abc")),
        (
            calc_metrics,
            lambda: calc_metrics("abc", ["roe"], "2025-12-31"),
        ),
        (screen_stocks, lambda: screen_stocks([])),
        (search_disclosures, lambda: search_disclosures("")),
    ],
    ids=[
        "get_financials",
        "calc_metrics",
        "screen_stocks",
        "search_disclosures",
    ],
)
def test_real_tools_are_guarded_and_invalid_args_are_intercepted(
    caplog,
    func,
    invalid_call,
):
    """四个工具均有守卫包装，非法参数在访问数据库或外部服务前被拦截并审计。"""
    assert hasattr(func, "__wrapped__")

    caplog.clear()
    with caplog.at_level(logging.INFO, logger=TOOL_AUDIT_LOGGER_NAME):
        with pytest.raises(ValueError):
            invalid_call()

    records = [
        json.loads(record.getMessage())
        for record in caplog.records
        if record.name == TOOL_AUDIT_LOGGER_NAME
    ]
    assert len(records) == 1
    assert records[0]["tool"] == func.__name__
    assert records[0]["status"] == "invalid_arguments"
    assert records[0]["error_type"] == "ValueError"
