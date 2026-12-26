"""离线压测脚本测试。

全部使用进程内 ASGI 应用与假图，不访问真实 LLM、外部网络或项目主库：

1. 分位数计算的线性插值；
2. 并发 /chat 请求下的状态码分布、限流 429、Retry-After 与零 5xx；
3. 未超过限流阈值时全部放行；
4. CLI 退出码、中文报告与 JSON 结构化输出；
5. 非法参数返回退出码 2。
"""

from __future__ import annotations

import asyncio
import json

import pytest

from scripts import load_test


def test_percentile_linear_interpolation():
    """分位数按 rank=(n-1)*p/100 线性插值；空序列返回 0。"""
    values = [100, 200, 300, 400]

    assert load_test.percentile([], 50) == 0.0
    assert load_test.percentile(values, 0) == 100.0
    assert load_test.percentile(values, 50) == pytest.approx(250.0)
    assert load_test.percentile(values, 95) == pytest.approx(385.0)
    assert load_test.percentile(values, 100) == 400.0
    with pytest.raises(ValueError):
        load_test.percentile(values, 101)


def test_run_load_test_rate_limits_concurrent_chat_requests():
    """并发超过限流阈值时：前 N 个 200、其余 429 带 Retry-After，无 5xx/异常。"""
    result = asyncio.run(
        load_test.run_load_test(
            requests=12,
            concurrency=4,
            rate_limit=4,
            rate_limit_window_seconds=60.0,
            delay_ms=0.0,
            timeout_seconds=5.0,
        )
    )

    assert result["total_requests"] == 12
    assert result["status_counts"] == {"200": 4, "429": 8}
    assert result["success_count"] == 4
    assert result["rate_limited_count"] == 8
    assert result["retry_after_present_count"] == 8
    assert result["server_error_count"] == 0
    assert result["exception_count"] == 0
    assert result["exceptions"] == []
    assert result["qps"] > 0
    assert all(result["checks"].values())
    latency = result["latency_ms"]
    assert latency["average"] >= 0
    assert latency["min"] <= latency["p50"] <= latency["p95"] <= latency["max"]


def test_run_load_test_under_limit_all_succeed():
    """请求数不超过限流阈值时全部 200，不出现 429。"""
    result = asyncio.run(
        load_test.run_load_test(
            requests=4,
            concurrency=2,
            rate_limit=10,
            rate_limit_window_seconds=60.0,
            delay_ms=0.0,
            timeout_seconds=5.0,
        )
    )

    assert result["status_counts"] == {"200": 4}
    assert result["rate_limited_count"] == 0
    assert result["server_error_count"] == 0
    assert result["exception_count"] == 0
    assert all(result["checks"].values())


def test_run_load_test_rejects_invalid_arguments():
    """非法参数在创建应用前抛 ValueError。"""
    with pytest.raises(ValueError):
        asyncio.run(load_test.run_load_test(requests=0))
    with pytest.raises(ValueError):
        asyncio.run(load_test.run_load_test(rate_limit=0))
    with pytest.raises(ValueError):
        asyncio.run(load_test.run_load_test(delay_ms=-1))


def test_cli_prints_report_and_writes_json(tmp_path, capsys):
    """CLI 正常返回 0，打印中文报告并写出结构化 JSON。"""
    output_path = tmp_path / "load_result.json"
    exit_code = load_test.main(
        [
            "--requests",
            "6",
            "--concurrency",
            "2",
            "--rate-limit",
            "2",
            "--rate-limit-window",
            "60",
            "--delay-ms",
            "0",
            "--json-output",
            str(output_path),
        ]
    )

    assert exit_code == 0
    captured = capsys.readouterr().out
    assert "压测配置：" in captured
    assert "QPS" in captured
    assert "检查结论：全部通过" in captured
    assert output_path.is_file()

    saved = json.loads(output_path.read_text(encoding="utf-8"))
    assert saved["status_counts"] == {"200": 2, "429": 4}
    assert saved["rate_limited_count"] == 4
    assert saved["server_error_count"] == 0
    assert all(saved["checks"].values())


def test_cli_rejects_invalid_arguments(capsys):
    """非法参数返回退出码 2 并在 stderr 提示。"""
    assert load_test.main(["--requests", "0"]) == 2
    assert load_test.main(["--delay-ms", "-1"]) == 2
    captured = capsys.readouterr()
    assert "参数不合法" in captured.err
