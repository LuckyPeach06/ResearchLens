"""离线可复现 API 压测与限流验证脚本。

用途
----
在进程内创建 FastAPI 应用（``create_app`` + 假图），通过 ``httpx.ASGITransport``
并发发送 ``POST /chat`` 请求，验证：

1. 并发请求下服务不崩溃、无 5xx / 未捕获异常；
2. 按 IP 内存滑动窗口限流按配置生效：允许数量符合上限，超限返回 429 且带
   ``Retry-After`` 响应头；
3. 输出可复现的压测指标：状态码分布、总耗时、QPS、延迟平均值 / P50 / P95 / P99。

边界
----
- 默认使用进程内假图，不调用真实 LLM、Qdrant、Embedding 或外部网络，不消耗
  token，结果可重复运行；
- 测试用临时 SQLite 文件保存登录用户与会话，运行结束后自动清理；
- 当前限流器是单进程内存实现，因此压测结论只适用于单实例；多 worker /
  分布式限制结论需要后续 Redis 等共享限流实现后再压测；
- 脚本不修改现有限流与请求守卫逻辑，只做调用与统计。

用法：
    python scripts/load_test.py
    python scripts/load_test.py --requests 60 --concurrency 10 --rate-limit 20
    python scripts/load_test.py --json-output result/load_test.json
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import shutil
import statistics
import sys
import tempfile
import time
import uuid
from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from typing import Any

# 允许直接运行 "python scripts/load_test.py" 时从项目根目录导入 app 包。
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import httpx

from app.config import Settings
from app.main import create_app


DEFAULT_REQUESTS = 30
DEFAULT_CONCURRENCY = 5
DEFAULT_RATE_LIMIT = 10
DEFAULT_RATE_LIMIT_WINDOW_SECONDS = 60.0
DEFAULT_DELAY_MS = 10.0
DEFAULT_TIMEOUT_SECONDS = 10.0

__all__ = [
    "DEFAULT_CONCURRENCY",
    "DEFAULT_DELAY_MS",
    "DEFAULT_RATE_LIMIT",
    "DEFAULT_RATE_LIMIT_WINDOW_SECONDS",
    "DEFAULT_REQUESTS",
    "DEFAULT_TIMEOUT_SECONDS",
    "LoadTestGraph",
    "main",
    "parse_args",
    "percentile",
    "run_load_test",
]


class _FakeSnapshot:
    """最小状态快照，模拟 ``graph.get_state().values``。"""

    def __init__(self, values: dict[str, Any]) -> None:
        self.values = values


class LoadTestGraph:
    """压测用假图：可配置模拟耗时，返回固定的 SSE 节点更新与最终状态。"""

    def __init__(self, delay_ms: float = 0.0) -> None:
        self.delay_ms = max(0.0, float(delay_ms))

    def stream(
        self,
        payload: dict[str, Any],
        config: dict[str, Any] | None = None,
        *,
        stream_mode: str | None = None,
    ):
        if self.delay_ms > 0:
            time.sleep(self.delay_ms / 1000.0)
        yield {"router": {"intent": "fact"}}
        yield {"answer": {"answer": "压测回答"}}

    def get_state(self, config: dict[str, Any] | None = None) -> _FakeSnapshot:
        return _FakeSnapshot(
            {
                "messages": [],
                "answer": "压测回答",
                "citations": [],
                "notices": [],
                "verify_passed": True,
                "retry_count": 0,
                "intent": "fact",
            }
        )


def percentile(values: Sequence[float], percent: float) -> float:
    """线性插值计算分位数。

    参数
    ----
    values:
        数值序列；空序列返回 0.0。
    percent:
        百分位（0~100），例如 50 / 95 / 99。

    返回
    ----
    float
        按 ``rank = (n - 1) * percent / 100`` 线性插值得到的分位数值。
    """
    if not values:
        return 0.0
    if not 0 <= percent <= 100:
        raise ValueError("percent 必须在 0 到 100 之间")
    ordered = sorted(float(value) for value in values)
    if len(ordered) == 1:
        return ordered[0]
    rank = (len(ordered) - 1) * percent / 100.0
    lower = math.floor(rank)
    upper = math.ceil(rank)
    if lower == upper:
        return ordered[lower]
    fraction = rank - lower
    return ordered[lower] + (ordered[upper] - ordered[lower]) * fraction


def _build_app(rate_limit: int, window_seconds: float, delay_ms: float):
    """创建使用临时 SQLite 与假图的 FastAPI 应用（离线压测用）。"""
    temp_dir = tempfile.mkdtemp(prefix="rl-loadtest-")
    config = Settings(
        _env_file=None,
        app_name="ResearchLens-LoadTest",
        app_version="0.1.0",
        app_db_path=str(Path(temp_dir) / "app_state.db"),
        chat_timeout_seconds=max(5.0, DEFAULT_TIMEOUT_SECONDS),
        chat_heartbeat_seconds=1.0,
        api_rate_limit_enabled=True,
        api_rate_limit_requests=rate_limit,
        api_rate_limit_window_seconds=window_seconds,
        api_max_retries=0,
    )
    graph = LoadTestGraph(delay_ms)
    return create_app(config, graph_factory=lambda: graph), temp_dir


async def _send_chat(
    client: httpx.AsyncClient,
    *,
    index: int,
    timeout_seconds: float,
) -> dict[str, Any]:
    """发送一条 /chat 请求并记录耗时、状态码与 Retry-After。"""
    started = time.perf_counter()
    try:
        response = await client.post(
            "/chat",
            json={
                "question": "中国神华 2025 年营收是多少？",
                "thread_id": f"load-{index:04d}",
            },
            timeout=timeout_seconds,
        )
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        return {
            "index": index,
            "status_code": response.status_code,
            "elapsed_ms": elapsed_ms,
            "retry_after": response.headers.get("retry-after"),
            "error": None,
        }
    except Exception as exc:  # noqa: BLE001 - 压测需记录每个请求异常
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        return {
            "index": index,
            "status_code": None,
            "elapsed_ms": elapsed_ms,
            "retry_after": None,
            "error": f"{type(exc).__name__}: {exc}",
        }


async def run_load_test(
    *,
    requests: int = DEFAULT_REQUESTS,
    concurrency: int = DEFAULT_CONCURRENCY,
    rate_limit: int = DEFAULT_RATE_LIMIT,
    rate_limit_window_seconds: float = DEFAULT_RATE_LIMIT_WINDOW_SECONDS,
    delay_ms: float = DEFAULT_DELAY_MS,
    timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS,
) -> dict[str, Any]:
    """执行一次离线并发压测并返回结构化指标。

    参数
    ----
    requests:
        总请求数（正整数）。
    concurrency:
        最大并发请求数（正整数）。
    rate_limit:
        /chat 限流窗口内允许的最大请求数（正整数）。
    rate_limit_window_seconds:
        限流滑动窗口长度（秒，正数）。
    delay_ms:
        假图单次耗时（毫秒，非负数），用于模拟下游处理延迟。
    timeout_seconds:
        单个请求超时时间（秒，正数）。

    返回
    ----
    dict[str, Any]
        包含配置、耗时、QPS、状态码分布、延迟分位、异常统计与检查结果。
    """
    if requests <= 0 or concurrency <= 0 or rate_limit <= 0:
        raise ValueError("requests / concurrency / rate_limit 必须是正整数")
    if rate_limit_window_seconds <= 0 or timeout_seconds <= 0:
        raise ValueError("rate_limit_window_seconds / timeout_seconds 必须是正数")
    if delay_ms < 0:
        raise ValueError("delay_ms 必须是非负数")

    application, temp_dir = _build_app(
        rate_limit,
        rate_limit_window_seconds,
        delay_ms,
    )
    try:
        transport = httpx.ASGITransport(app=application)
        async with httpx.AsyncClient(
            transport=transport,
            base_url="http://loadtest",
        ) as client:
            username = f"load_{uuid.uuid4().hex[:8]}"
            registered = await client.post(
                "/auth/register",
                json={"username": username, "password": "loadtest-pw"},
            )
            if registered.status_code != 201:
                raise RuntimeError(
                    f"压测用户注册失败：status={registered.status_code}"
                )

            semaphore = asyncio.Semaphore(concurrency)

            async def worker(index: int) -> dict[str, Any]:
                async with semaphore:
                    return await _send_chat(
                        client,
                        index=index,
                        timeout_seconds=timeout_seconds,
                    )

            started = time.perf_counter()
            results = await asyncio.gather(
                *(worker(index) for index in range(requests))
            )
            total_elapsed = max(time.perf_counter() - started, 1e-9)
    finally:
        # 清理临时 SQLite 所在目录；应用对象随函数返回释放。
        shutil.rmtree(temp_dir, ignore_errors=True)

    status_counts = Counter(
        str(item["status_code"])
        for item in results
        if item["status_code"] is not None
    )
    latencies = [item["elapsed_ms"] for item in results]
    exception_results = [item for item in results if item["error"] is not None]
    rate_limited_results = [
        item for item in results if item["status_code"] == 429
    ]
    server_error_results = [
        item
        for item in results
        if item["status_code"] is not None and item["status_code"] >= 500
    ]
    success_count = status_counts.get("200", 0)
    retry_after_present = sum(
        1
        for item in rate_limited_results
        if item["retry_after"] not in (None, "")
    )

    # 压测验收条件：无异常/无 5xx、请求数对账、限流数量符合预期且 429 带 Retry-After。
    checks = {
        "no_exceptions": len(exception_results) == 0,
        "no_server_errors": len(server_error_results) == 0,
        "all_requests_accounted": len(results) == requests,
        "limit_expected_when_over": (
            len(rate_limited_results) > 0
            if requests > rate_limit
            else len(rate_limited_results) == 0
        ),
        "retry_after_on_429": (
            retry_after_present == len(rate_limited_results)
        ),
    }

    return {
        "config": {
            "requests": requests,
            "concurrency": concurrency,
            "rate_limit": rate_limit,
            "rate_limit_window_seconds": rate_limit_window_seconds,
            "delay_ms": delay_ms,
            "timeout_seconds": timeout_seconds,
        },
        "total_requests": len(results),
        "elapsed_ms": total_elapsed * 1000.0,
        "qps": len(results) / total_elapsed,
        "status_counts": dict(sorted(status_counts.items())),
        "success_count": success_count,
        "rate_limited_count": len(rate_limited_results),
        "retry_after_present_count": retry_after_present,
        "server_error_count": len(server_error_results),
        "exception_count": len(exception_results),
        "exceptions": [
            item["error"] for item in exception_results[:10]
        ],
        "latency_ms": {
            "average": statistics.fmean(latencies) if latencies else 0.0,
            "p50": percentile(latencies, 50),
            "p95": percentile(latencies, 95),
            "p99": percentile(latencies, 99),
            "min": min(latencies) if latencies else 0.0,
            "max": max(latencies) if latencies else 0.0,
        },
        "checks": checks,
    }


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """解析命令行参数。"""
    parser = argparse.ArgumentParser(
        description="离线可复现 API 并发压测与限流验证（进程内假图，不调真实 LLM）"
    )
    parser.add_argument(
        "--requests",
        type=int,
        default=DEFAULT_REQUESTS,
        help=f"总请求数，默认 {DEFAULT_REQUESTS}",
    )
    parser.add_argument(
        "--concurrency",
        type=int,
        default=DEFAULT_CONCURRENCY,
        help=f"并发请求数，默认 {DEFAULT_CONCURRENCY}",
    )
    parser.add_argument(
        "--rate-limit",
        type=int,
        default=DEFAULT_RATE_LIMIT,
        help=f"/chat 窗口内允许请求数，默认 {DEFAULT_RATE_LIMIT}",
    )
    parser.add_argument(
        "--rate-limit-window",
        type=float,
        default=DEFAULT_RATE_LIMIT_WINDOW_SECONDS,
        help=(
            "限流窗口秒数，默认 "
            f"{DEFAULT_RATE_LIMIT_WINDOW_SECONDS:g}"
        ),
    )
    parser.add_argument(
        "--delay-ms",
        type=float,
        default=DEFAULT_DELAY_MS,
        help=f"假图单次耗时（毫秒），默认 {DEFAULT_DELAY_MS:g}",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=DEFAULT_TIMEOUT_SECONDS,
        help=f"单请求超时秒数，默认 {DEFAULT_TIMEOUT_SECONDS:g}",
    )
    parser.add_argument(
        "--json-output",
        default=None,
        help="可选：把结构化压测结果写入 JSON 文件",
    )
    return parser.parse_args(argv)


def _print_report(result: dict[str, Any]) -> None:
    """把压测结果打印成可读中文报告。"""
    config = result["config"]
    latency = result["latency_ms"]
    status_text = "，".join(
        f"{code}={count}"
        for code, count in result["status_counts"].items()
    ) or "无"
    print(
        "压测配置："
        f"requests={config['requests']}，"
        f"concurrency={config['concurrency']}，"
        f"rate_limit={config['rate_limit']}/{config['rate_limit_window_seconds']:g}s，"
        f"delay={config['delay_ms']:g}ms"
    )
    print(
        f"执行结果：{result['total_requests']} 个请求，"
        f"总耗时 {result['elapsed_ms']:.2f}ms，QPS {result['qps']:.2f}"
    )
    print(f"状态码分布：{status_text}")
    print(
        "延迟："
        f"平均 {latency['average']:.2f}ms，"
        f"P50 {latency['p50']:.2f}ms，"
        f"P95 {latency['p95']:.2f}ms，"
        f"P99 {latency['p99']:.2f}ms，"
        f"最小 {latency['min']:.2f}ms，最大 {latency['max']:.2f}ms"
    )
    print(
        f"稳定性：成功 {result['success_count']}，"
        f"限流 429 {result['rate_limited_count']}"
        f"（带 Retry-After {result['retry_after_present_count']}），"
        f"5xx {result['server_error_count']}，"
        f"异常 {result['exception_count']}"
    )
    all_passed = all(result["checks"].values())
    print(f"检查结论：{'全部通过' if all_passed else '存在未通过项'}（{result['checks']}）")


def main(argv: Sequence[str] | None = None) -> int:
    """命令行入口：0 压测通过，1 压测失败，2 参数/运行前错误。"""
    args = parse_args(argv)
    try:
        if (
            args.requests <= 0
            or args.concurrency <= 0
            or args.rate_limit <= 0
            or args.rate_limit_window <= 0
            or args.timeout <= 0
        ):
            raise ValueError(
                "requests / concurrency / rate_limit / rate_limit_window / timeout 必须为正数"
            )
        if args.delay_ms < 0:
            raise ValueError("delay_ms 必须是非负数")
        result = asyncio.run(
            run_load_test(
                requests=args.requests,
                concurrency=args.concurrency,
                rate_limit=args.rate_limit,
                rate_limit_window_seconds=args.rate_limit_window,
                delay_ms=args.delay_ms,
                timeout_seconds=args.timeout,
            )
        )
    except ValueError as exc:
        print(f"参数不合法：{exc}", file=sys.stderr)
        return 2
    except Exception as exc:  # noqa: BLE001 - CLI 兜底返回非零退出码
        print(f"压测执行失败：{type(exc).__name__}: {exc}", file=sys.stderr)
        return 1

    _print_report(result)
    # 可选落盘结构化结果，便于人工比较不同并发参数下的延迟与状态码分布。
    if args.json_output:
        output_path = Path(args.json_output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(
            json.dumps(result, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        print(f"结构化结果已写入：{output_path}")
    return 0 if all(result["checks"].values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
