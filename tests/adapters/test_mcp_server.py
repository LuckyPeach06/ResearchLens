"""MCP 适配层测试。

测试使用 mcp SDK 的内存 Client(mcp) 直接连接 server 对象：
- 不启动子进程、不监听端口；
- 不访问网络；
- 通过 monkeypatch 替换内部工具函数，不读取真实 DuckDB。

MCP 是可选依赖：未安装 mcp 时整个测试文件自动跳过，保证核心测试
不依赖 MCP SDK。
"""

import asyncio
import json
import subprocess
import sys
from pathlib import Path

import pytest

pytest.importorskip("mcp")

from mcp import Client

import app.mcp_server as mcp_server


PROJECT_ROOT = Path(__file__).resolve().parents[2]


# ---------------------------------------------------------------------------
# 辅助函数
# ---------------------------------------------------------------------------

def _run(coro):
    """在同步 pytest 用例中运行异步场景。"""
    return asyncio.run(coro)


async def _call_tool(name: str, arguments: dict):
    """通过内存 MCP 客户端调用单个工具并返回 CallToolResult。"""
    async with Client(mcp_server.mcp, raise_exceptions=True) as client:
        return await client.call_tool(name, arguments)


async def _list_tools():
    """通过内存 MCP 客户端获取工具列表。"""
    async with Client(mcp_server.mcp, raise_exceptions=True) as client:
        result = await client.list_tools()
        return result.tools


# ---------------------------------------------------------------------------
# 工具发现与 schema
# ---------------------------------------------------------------------------

def test_mcp_lists_registered_tools_and_schemas():
    """工具列表包含两个工具，输入 schema 与参数默认值正确。"""
    tools = _run(_list_tools())
    by_name = {tool.name: tool for tool in tools}

    assert set(by_name) == {"get_financials", "calc_metrics"}

    get_financials = by_name["get_financials"]
    assert get_financials.input_schema["required"] == ["code"]
    assert get_financials.input_schema["properties"]["code"]["type"] == "string"
    assert get_financials.input_schema["properties"]["periods"]["default"] == 4
    assert get_financials.annotations.read_only_hint is True
    assert get_financials.annotations.open_world_hint is False

    calc_metrics = by_name["calc_metrics"]
    assert calc_metrics.input_schema["required"] == ["code", "metrics", "period"]
    assert calc_metrics.input_schema["properties"]["metrics"]["type"] == "array"
    assert calc_metrics.annotations.read_only_hint is True
    assert calc_metrics.annotations.open_world_hint is False


# ---------------------------------------------------------------------------
# 工具转发与结构化返回
# ---------------------------------------------------------------------------

def test_mcp_get_financials_delegates_and_returns_structured(monkeypatch):
    """get_financials 透传参数，并把 dict 返回同时写入内容和结构化结果。"""
    calls: list[tuple] = []
    expected = {
        "code": "601088",
        "company_name": "中国神华",
        "periods": [{"period": "2025-12-31", "revenue": 1000.0}],
    }

    def fake_get_financials(code, periods=4):
        calls.append((code, periods))
        return expected

    monkeypatch.setattr(mcp_server, "_get_financials", fake_get_financials)

    result = _run(
        _call_tool(
            "get_financials",
            {"code": "601088", "periods": 2},
        )
    )

    assert result.is_error is False
    assert calls == [("601088", 2)]
    assert result.structured_content == expected
    content_text = "".join(block.text for block in result.content)
    assert json.loads(content_text) == expected


def test_mcp_get_financials_uses_default_periods(monkeypatch):
    """省略 periods 时使用默认值 4。"""
    calls: list[tuple] = []

    def fake_get_financials(code, periods=4):
        calls.append((code, periods))
        return {"code": code, "company_name": None, "periods": []}

    monkeypatch.setattr(mcp_server, "_get_financials", fake_get_financials)

    result = _run(_call_tool("get_financials", {"code": "601088"}))

    assert result.is_error is False
    assert calls == [("601088", 4)]


def test_mcp_calc_metrics_delegates_and_returns_structured(monkeypatch):
    """calc_metrics 透传 code/metrics/period，并返回结构化结果。"""
    calls: list[dict] = []
    expected = {
        "code": "601088",
        "company_name": "中国神华",
        "period": "2025-12-31",
        "metrics": {"roe": {"value": 0.1, "formula": "net_profit / equity"}},
    }

    def fake_calc_metrics(code, metrics, period):
        calls.append({"code": code, "metrics": metrics, "period": period})
        return expected

    monkeypatch.setattr(mcp_server, "_calc_metrics", fake_calc_metrics)

    result = _run(
        _call_tool(
            "calc_metrics",
            {
                "code": "601088",
                "metrics": ["roe", "pe"],
                "period": "2025-12-31",
            },
        )
    )

    assert result.is_error is False
    assert calls == [
        {"code": "601088", "metrics": ["roe", "pe"], "period": "2025-12-31"}
    ]
    assert result.structured_content == expected
    content_text = "".join(block.text for block in result.content)
    assert json.loads(content_text) == expected


# ---------------------------------------------------------------------------
# 异常语义
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "error",
    [
        ValueError("code 必须是 6 位数字字符串"),
        RuntimeError("财务数据库不存在：data/missing.duckdb"),
    ],
)
def test_mcp_expected_errors_become_tool_errors(monkeypatch, error):
    """工具层 ValueError / RuntimeError 转为模型可读的 ToolError。"""
    def fake_get_financials(code, periods=4):
        raise error

    monkeypatch.setattr(mcp_server, "_get_financials", fake_get_financials)

    result = _run(_call_tool("get_financials", {"code": "bad"}))

    assert result.is_error is True
    assert result.structured_content is None
    content_text = "".join(block.text for block in result.content)
    assert str(error) in content_text


def test_mcp_unexpected_exception_does_not_leak_details(monkeypatch):
    """未预期异常不向客户端泄漏内部异常文本。"""
    def fake_get_financials(code, periods=4):
        raise KeyError("secret-internal-detail")

    monkeypatch.setattr(mcp_server, "_get_financials", fake_get_financials)

    result = _run(_call_tool("get_financials", {"code": "601088"}))

    assert result.is_error is True
    content_text = "".join(block.text for block in result.content)
    assert "secret-internal-detail" not in content_text


# ---------------------------------------------------------------------------
# 与主链路隔离
# ---------------------------------------------------------------------------

def test_importing_mcp_server_does_not_start_server():
    """导入 app.mcp_server 只注册工具，不会阻塞启动 stdio 服务。"""
    completed = subprocess.run(
        [sys.executable, "-c", "import app.mcp_server; print('imported')"],
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
        timeout=15,
        check=False,
    )

    assert completed.returncode == 0, completed.stderr
    assert completed.stdout.strip() == "imported"


def test_core_tools_do_not_require_mcp_package():
    """屏蔽 mcp 模块后，核心数据层和工具层仍可正常导入。"""
    code = (
        "import sys\n"
        "sys.modules['mcp'] = None\n"
        "import app.data.db\n"
        "import app.tools.financials\n"
        "import app.tools.metrics\n"
        "print('ok')\n"
    )
    completed = subprocess.run(
        [sys.executable, "-c", code],
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
        timeout=15,
        check=False,
    )

    assert completed.returncode == 0, completed.stderr
    assert completed.stdout.strip() == "ok"
