"""网络工具：可选的 IPv4 优先 HTTP 客户端构造。

背景
----
部分 Windows / 路由环境会出现“系统拿到了 IPv6 地址、但 IPv6 出口不可达”的
半通状态：DNS 同时返回 AAAA 与 A 记录，httpx / OpenAI SDK 默认优先尝试 IPv6，
每个连接都要等 IPv6 超时后才回退 IPv4，导致 Embedding / Rerank / LLM 请求
凭空慢十几秒甚至触发超时。

本模块提供可选开关 ``NETWORK_PREFER_IPV4``（默认 ``False``）：

- ``False``：完全保持系统默认行为（双栈，优先 IPv6），不影响正常环境；
- ``True``：项目内创建的 httpx 客户端绑定本地 IPv4 地址 ``0.0.0.0``，
  只让应用内的外部 HTTP 请求走 IPv4；不修改操作系统网络配置，也不影响
  机器上其他程序。

使用范围
--------
- ``app/rag/embedding.py``（DashScope Embedding）
- ``app/rag/reranker.py``（DashScope Rerank）
- ``app/llm.py``（ChatOpenAI，经 ``http_client`` 注入）

Qdrant 当前云端域名本身只有 IPv4 记录，无需额外处理。
"""

from __future__ import annotations

from typing import Any

import httpx

from app.config import settings

# 绑定本地 IPv4 通配地址：所有套接字使用 AF_INET，避免优先尝试不可达的 IPv6。
IPV4_LOCAL_ADDRESS = "0.0.0.0"

__all__ = [
    "IPV4_LOCAL_ADDRESS",
    "build_http_transport",
    "create_http_client",
    "prefer_ipv4_enabled",
]


def prefer_ipv4_enabled(config: Any = None) -> bool:
    """返回当前是否开启项目内 IPv4 优先。

    参数
    ----
    config:
        可选配置对象；传 None 时读取模块导入的全局 ``settings``。各调用模块
        传入自身使用的配置对象，便于测试替换 settings 时保持一致。

    返回
    ----
    bool
        读取 ``network_prefer_ipv4``；属性缺失或为假值时返回 False，
        保持默认的双栈行为。
    """
    source = settings if config is None else config
    return bool(getattr(source, "network_prefer_ipv4", False))


def build_http_transport(
    *,
    prefer_ipv4: bool | None = None,
) -> httpx.HTTPTransport | None:
    """按配置构造 httpx 传输层。

    参数
    ----
    prefer_ipv4:
        是否强制 IPv4；传 None 时按全局配置判断。

    返回
    ----
    httpx.HTTPTransport | None
        开启 IPv4 优先时返回 ``local_address="0.0.0.0"`` 的传输层；
        关闭时返回 None，让 ``httpx.Client`` 使用默认传输层（系统默认选择）。
    """
    enabled = prefer_ipv4_enabled() if prefer_ipv4 is None else bool(prefer_ipv4)
    if not enabled:
        # 关闭时返回 None，让 httpx 使用系统默认双栈传输层。
        return None
    return httpx.HTTPTransport(local_address=IPV4_LOCAL_ADDRESS)


def create_http_client(
    *,
    timeout: Any = None,
    headers: Any = None,
    follow_redirects: bool = False,
    prefer_ipv4: bool | None = None,
) -> httpx.Client:
    """创建应用内统一的外部 HTTP 客户端。

    参数
    ----
    timeout:
        传给 ``httpx.Client`` 的超时设置（float 或 ``httpx.Timeout``）；
        为 None 时使用 httpx 默认值。
    headers:
        可选的默认请求头。
    follow_redirects:
        是否自动跟随重定向，默认 False。
    prefer_ipv4:
        是否强制 IPv4；传 None 时按全局配置判断。

    返回
    ----
    httpx.Client
        按 ``NETWORK_PREFER_IPV4`` 决定是否绑定 IPv4 本地地址的客户端，
        调用方负责使用 ``with`` 关闭。

    说明
    ----
    只影响本客户端发起的连接；不会修改全局 socket 行为或系统网络配置。
    """
    transport = build_http_transport(prefer_ipv4=prefer_ipv4)
    kwargs: dict[str, Any] = {
        "headers": headers,
        "follow_redirects": follow_redirects,
    }
    # 只在显式配置或调用方传入时覆盖 timeout/transport，其余保持 httpx 默认。
    if timeout is not None:
        kwargs["timeout"] = timeout
    if transport is not None:
        kwargs["transport"] = transport
    return httpx.Client(**kwargs)
