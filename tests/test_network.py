"""网络配置与 IPv4 优先测试。

测试目标：
1. ``NETWORK_PREFER_IPV4`` 配置默认关闭，可通过环境变量开启；
2. ``prefer_ipv4_enabled`` / ``build_http_transport`` / ``create_http_client``
   在该开关为 true 时绑定 ``0.0.0.0``（强制 IPv4），关闭时返回默认行为；
3. Embedding、Rerank、LLM 三个外部调用入口都按开关决定是否使用 IPv4 客户端；
4. 不访问真实外部服务（全部使用假客户端 / 假响应）。

说明：该开关只影响本项目进程内的外部 HTTP 客户端，不修改操作系统网络配置。
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import httpx
import pytest

import app.common.network as network_module
import app.llm as llm_module
import app.rag.embedding as embedding_module
import app.rag.reranker as reranker_module
from app.common.network import (
    IPV4_LOCAL_ADDRESS,
    build_http_transport,
    create_http_client,
    prefer_ipv4_enabled,
)
from app.config import Settings
from app.llm import get_llm, reset_llm_cache


# ---------------------------------------------------------------------------
# 配置与工具函数
# ---------------------------------------------------------------------------


def test_network_prefer_ipv4_config_default_and_env(monkeypatch):
    """默认关闭；NETWORK_PREFER_IPV4 环境变量可开启 / 关闭。"""
    assert Settings(_env_file=None).network_prefer_ipv4 is False

    monkeypatch.setenv("NETWORK_PREFER_IPV4", "true")
    assert Settings(_env_file=None).network_prefer_ipv4 is True

    monkeypatch.setenv("NETWORK_PREFER_IPV4", "false")
    assert Settings(_env_file=None).network_prefer_ipv4 is False


def test_prefer_ipv4_enabled_reads_config_object():
    """prefer_ipv4_enabled 读取配置对象，缺失属性时按关闭处理。"""
    assert prefer_ipv4_enabled(SimpleNamespace(network_prefer_ipv4=True)) is True
    assert prefer_ipv4_enabled(SimpleNamespace(network_prefer_ipv4=False)) is False
    assert prefer_ipv4_enabled(SimpleNamespace()) is False
    assert IPV4_LOCAL_ADDRESS == "0.0.0.0"


def test_build_http_transport_disabled_returns_none():
    """关闭开关时返回 None，保持 httpx 默认双栈行为。"""
    assert build_http_transport(prefer_ipv4=False) is None


def test_build_http_transport_enabled_binds_ipv4(monkeypatch):
    """开启开关时构造绑定 0.0.0.0 的 HTTPTransport。"""
    captured: dict[str, Any] = {}

    class FakeTransport:
        def __init__(self, **kwargs: Any) -> None:
            captured.update(kwargs)

    monkeypatch.setattr(network_module.httpx, "HTTPTransport", FakeTransport)

    transport = build_http_transport(prefer_ipv4=True)

    assert isinstance(transport, FakeTransport)
    assert captured == {"local_address": "0.0.0.0"}


def test_create_http_client_options_and_transport(monkeypatch):
    """create_http_client 保留超时 / 请求头 / 重定向，并按开关附加 IPv4 传输层。"""
    captured_clients: list[dict[str, Any]] = []

    class FakeClient:
        def __init__(self, **kwargs: Any) -> None:
            self.kwargs = kwargs
            captured_clients.append(kwargs)

    class FakeTransport:
        def __init__(self, **kwargs: Any) -> None:
            self.kwargs = kwargs

    monkeypatch.setattr(network_module.httpx, "Client", FakeClient)
    monkeypatch.setattr(network_module.httpx, "HTTPTransport", FakeTransport)

    disabled = create_http_client(timeout=12.0, prefer_ipv4=False)
    assert disabled.kwargs["timeout"] == 12.0
    assert disabled.kwargs["follow_redirects"] is False
    assert disabled.kwargs["headers"] is None
    assert "transport" not in disabled.kwargs

    enabled = create_http_client(
        timeout=httpx.Timeout(5.0),
        headers={"X-Test": "1"},
        follow_redirects=True,
        prefer_ipv4=True,
    )
    assert enabled.kwargs["headers"] == {"X-Test": "1"}
    assert enabled.kwargs["follow_redirects"] is True
    assert isinstance(enabled.kwargs["transport"], FakeTransport)
    assert enabled.kwargs["transport"].kwargs == {"local_address": "0.0.0.0"}


def test_create_http_client_enabled_real_transport():
    """开启开关时可真实创建绑定 IPv4 的 httpx.Client 并正常关闭。"""
    client = create_http_client(timeout=1.0, prefer_ipv4=True)
    try:
        assert isinstance(client, httpx.Client)
    finally:
        client.close()


# ---------------------------------------------------------------------------
# 三个外部调用入口接入
# ---------------------------------------------------------------------------


def test_embedding_uses_ipv4_client_when_enabled(monkeypatch):
    """Embedding 按开关向 create_http_client 传递 prefer_ipv4 与超时。"""
    captured: dict[str, Any] = {}

    class FakeResponse:
        def raise_for_status(self) -> None:
            return None

        def json(self) -> dict[str, Any]:
            return {
                "data": [
                    {"index": 0, "embedding": [0.0] * embedding_module.EMBEDDING_DIMENSION}
                ]
            }

    class FakeClient:
        def __init__(self, **kwargs: Any) -> None:
            captured["client_kwargs"] = kwargs

        def __enter__(self) -> "FakeClient":
            return self

        def __exit__(self, *args: Any) -> bool:
            return False

        def post(self, endpoint: str, **kwargs: Any) -> FakeResponse:
            captured["endpoint"] = endpoint
            captured["post_kwargs"] = kwargs
            return FakeResponse()

    monkeypatch.setattr(embedding_module, "prefer_ipv4_enabled", lambda config: True)
    monkeypatch.setattr(embedding_module, "create_http_client", FakeClient)
    monkeypatch.setattr(embedding_module.settings, "embed_api_key", "test-embed-key")
    monkeypatch.setattr(
        embedding_module.settings,
        "embed_base_url",
        "https://example.test/v1",
    )
    monkeypatch.setattr(embedding_module.settings, "embed_model", "text-embedding-v4")

    vectors = embedding_module.embed_texts(["测试文本"])

    assert vectors == [[0.0] * embedding_module.EMBEDDING_DIMENSION]
    assert captured["client_kwargs"]["timeout"] is embedding_module.EMBED_TIMEOUT
    assert captured["client_kwargs"]["prefer_ipv4"] is True
    assert captured["endpoint"] == "https://example.test/v1/embeddings"


def test_reranker_uses_ipv4_client_when_enabled(monkeypatch):
    """Rerank 开启 IPv4 优先时改用带传输层的客户端（而非 httpx.post）。"""
    captured: dict[str, Any] = {}

    class FakeResponse:
        def raise_for_status(self) -> None:
            return None

        def json(self) -> dict[str, Any]:
            return {"output": {"results": [{"index": 0, "relevance_score": 0.9}]}}

    class FakeClient:
        def __init__(self, **kwargs: Any) -> None:
            captured["client_kwargs"] = kwargs

        def __enter__(self) -> "FakeClient":
            return self

        def __exit__(self, *args: Any) -> bool:
            return False

        def post(self, url: str, **kwargs: Any) -> FakeResponse:
            captured["url"] = url
            captured["post_kwargs"] = kwargs
            return FakeResponse()

    monkeypatch.setattr(reranker_module, "prefer_ipv4_enabled", lambda config: True)
    monkeypatch.setattr(reranker_module, "create_http_client", FakeClient)
    monkeypatch.setattr(reranker_module.settings, "rerank_model", "gte-rerank-v2")
    monkeypatch.setattr(
        reranker_module.settings,
        "rerank_base_url",
        "https://example.test/rerank",
    )

    results = reranker_module._request_rerank(
        "测试查询",
        ["测试文档"],
        "test-rerank-key",
        1,
    )

    assert results == [(0, 0.9)]
    assert captured["client_kwargs"]["timeout"] is reranker_module.RERANK_TIMEOUT
    assert captured["client_kwargs"]["prefer_ipv4"] is True
    assert captured["url"] == "https://example.test/rerank"
    assert captured["post_kwargs"]["json"]["input"]["query"] == "测试查询"


def test_llm_passes_ipv4_http_client_when_enabled(monkeypatch):
    """LLM 开启 IPv4 优先时为 ChatOpenAI 注入 http_client。"""
    reset_llm_cache()
    captured: dict[str, Any] = {}
    instances: list[Any] = []

    class FakeChatOpenAI:
        def __init__(self, **kwargs: Any) -> None:
            self.kwargs = kwargs
            instances.append(self)

    monkeypatch.setattr(llm_module, "ChatOpenAI", FakeChatOpenAI)
    monkeypatch.setattr(
        llm_module,
        "settings",
        SimpleNamespace(
            llm_api_key="test-key",
            llm_base_url="https://example.test/v1",
            llm_model_id="test-model",
            network_prefer_ipv4=True,
        ),
    )

    def fake_create_http_client(*, timeout: Any = None, prefer_ipv4: Any = None) -> str:
        captured["timeout"] = timeout
        captured["prefer_ipv4"] = prefer_ipv4
        return "fake-http-client"

    monkeypatch.setattr(llm_module, "create_http_client", fake_create_http_client)

    try:
        llm = get_llm()

        assert llm is instances[0]
        assert llm.kwargs["http_client"] == "fake-http-client"
        assert captured == {
            "timeout": llm_module.DEFAULT_TIMEOUT_SECONDS,
            "prefer_ipv4": True,
        }
    finally:
        reset_llm_cache()


def test_llm_disabled_keeps_default_kwargs(monkeypatch):
    """关闭开关时不给 ChatOpenAI 注入 http_client，保持默认行为。"""
    reset_llm_cache()
    instances: list[Any] = []

    class FakeChatOpenAI:
        def __init__(self, **kwargs: Any) -> None:
            self.kwargs = kwargs
            instances.append(self)

    monkeypatch.setattr(llm_module, "ChatOpenAI", FakeChatOpenAI)
    monkeypatch.setattr(
        llm_module,
        "settings",
        SimpleNamespace(
            llm_api_key="test-key",
            llm_base_url="https://example.test/v1",
            llm_model_id="test-model",
            network_prefer_ipv4=False,
        ),
    )

    try:
        llm = get_llm()
        assert "http_client" not in llm.kwargs
    finally:
        reset_llm_cache()
