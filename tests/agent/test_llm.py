"""LLM 调用封装测试。

所有测试都通过 monkeypatch 替换 ``app.llm.ChatOpenAI`` 和 ``app.llm.settings``，
不访问 DeepSeek/OpenAI 端点，也不读取真实 ``.env``。
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

import app.llm as llm_module
from app.llm import (
    DEFAULT_MAX_RETRIES,
    DEFAULT_TEMPERATURE,
    DEFAULT_TIMEOUT_SECONDS,
    LLMResponse,
    get_llm,
    invoke_llm,
    reset_llm_cache,
)


# ---------------------------------------------------------------------------
# 测试辅助
# ---------------------------------------------------------------------------

def _make_settings(**overrides) -> SimpleNamespace:
    """构造带默认值的假 settings 对象。"""
    values = {
        "llm_api_key": "test-key-secret",
        "llm_base_url": "https://example.test/v1",
        "llm_model_id": "test-model",
    }
    values.update(overrides)
    return SimpleNamespace(**values)


def _install_fake_chat(
    monkeypatch: pytest.MonkeyPatch,
    *,
    settings_overrides: dict | None = None,
):
    """安装 fake ChatOpenAI 和假 settings，返回 (fake_cls, instances)。"""

    class FakeChatOpenAI:
        instances: list = []
        next_response: object = None
        next_error: Exception | None = None

        def __init__(self, **kwargs) -> None:
            self.kwargs = kwargs
            self.calls: list[str] = []
            type(self).instances.append(self)

        def invoke(self, prompt: str) -> object:
            self.calls.append(prompt)
            if type(self).next_error is not None:
                raise type(self).next_error
            return type(self).next_response

    monkeypatch.setattr(llm_module, "ChatOpenAI", FakeChatOpenAI)
    monkeypatch.setattr(
        llm_module,
        "settings",
        _make_settings(**(settings_overrides or {})),
    )
    return FakeChatOpenAI, FakeChatOpenAI.instances


@pytest.fixture(autouse=True)
def _clear_llm_cache():
    """每个测试前后清空客户端缓存，避免测试之间相互影响。"""
    reset_llm_cache()
    yield
    reset_llm_cache()


# ---------------------------------------------------------------------------
# get_llm：配置读取、参数覆盖与缓存
# ---------------------------------------------------------------------------

def test_get_llm_reads_settings_and_caches_client(monkeypatch):
    """默认参数从 settings 读取，相同配置复用同一个客户端实例。"""
    fake_cls, instances = _install_fake_chat(
        monkeypatch,
        settings_overrides={
            "llm_api_key": "  key-123  ",
            "llm_base_url": "  https://example.test/v1  ",
            "llm_model_id": "  model-a  ",
        },
    )

    first = get_llm()
    second = get_llm()

    assert first is second
    assert len(instances) == 1
    assert fake_cls.next_response is None
    assert instances[0].kwargs == {
        "model": "model-a",
        "api_key": "key-123",
        "base_url": "https://example.test/v1",
        "temperature": DEFAULT_TEMPERATURE,
        "timeout": DEFAULT_TIMEOUT_SECONDS,
        "max_retries": DEFAULT_MAX_RETRIES,
    }


def test_get_llm_supports_call_level_overrides(monkeypatch):
    """单次覆盖 model/temperature/timeout/max_retries 时创建独立配置客户端。"""
    _, instances = _install_fake_chat(monkeypatch)

    override_llm = get_llm(
        model="override-model",
        temperature=0.3,
        timeout=5.0,
        max_retries=0,
    )
    default_llm = get_llm()

    assert override_llm is not default_llm
    assert len(instances) == 2
    assert instances[0].kwargs["model"] == "override-model"
    assert instances[0].kwargs["temperature"] == 0.3
    assert instances[0].kwargs["timeout"] == 5.0
    assert instances[0].kwargs["max_retries"] == 0
    assert instances[1].kwargs["model"] == "test-model"


@pytest.mark.parametrize(
    ("field", "env_name"),
    [
        ("llm_api_key", "LLM_API_KEY"),
        ("llm_base_url", "LLM_BASE_URL"),
        ("llm_model_id", "LLM_MODEL_ID"),
    ],
    ids=["api-key", "base-url", "model-id"],
)
def test_get_llm_rejects_missing_settings(monkeypatch, field, env_name):
    """必填配置为空或只有空白时抛 RuntimeError，不创建客户端。"""
    _, instances = _install_fake_chat(
        monkeypatch,
        settings_overrides={field: "   "},
    )

    with pytest.raises(RuntimeError, match=env_name):
        get_llm()

    assert instances == []


@pytest.mark.parametrize(
    ("kwargs", "field"),
    [
        ({"timeout": 0}, "timeout"),
        ({"timeout": -1}, "timeout"),
        ({"timeout": float("nan")}, "timeout"),
        ({"timeout": True}, "timeout"),
        ({"temperature": float("inf")}, "temperature"),
        ({"temperature": True}, "temperature"),
        ({"max_retries": -1}, "max_retries"),
        ({"max_retries": True}, "max_retries"),
        ({"model": ""}, "model"),
        ({"model": 123}, "model"),
    ],
)
def test_get_llm_rejects_invalid_override_values(monkeypatch, kwargs, field):
    """非法调用参数在构造客户端前被拒绝，不产生网络客户端。"""
    _, instances = _install_fake_chat(monkeypatch)

    with pytest.raises(ValueError, match=field):
        get_llm(**kwargs)

    assert instances == []


def test_reset_llm_cache_forces_new_client(monkeypatch):
    """清空缓存后会重新创建客户端。"""
    _, instances = _install_fake_chat(monkeypatch)

    first = get_llm()
    reset_llm_cache()
    second = get_llm()

    assert first is not second
    assert len(instances) == 2


# ---------------------------------------------------------------------------
# invoke_llm：正常返回、usage 归一、内容提取
# ---------------------------------------------------------------------------

def test_invoke_llm_returns_content_usage_and_latency(monkeypatch):
    """正常调用返回 LLMResponse，并归一 usage_metadata。"""
    fake_cls, instances = _install_fake_chat(monkeypatch)
    fake_cls.next_response = SimpleNamespace(
        content="analyze",
        usage_metadata={
            "input_tokens": 12,
            "output_tokens": 3,
            "total_tokens": 15,
        },
        response_metadata={"model_name": "deepseek-v4-flash"},
    )

    response = invoke_llm("判断这句话的意图", temperature=0.2)

    assert isinstance(response, LLMResponse)
    assert response.content == "analyze"
    assert response.model == "deepseek-v4-flash"
    assert response.usage == {
        "prompt_tokens": 12,
        "completion_tokens": 3,
        "total_tokens": 15,
    }
    assert response.latency_ms >= 0
    assert instances[0].calls == ["判断这句话的意图"]
    assert instances[0].kwargs["temperature"] == 0.2


def test_invoke_llm_extracts_openai_style_token_usage(monkeypatch):
    """usage_metadata 缺失时兼容 response_metadata.token_usage。"""
    fake_cls, _ = _install_fake_chat(monkeypatch)
    fake_cls.next_response = SimpleNamespace(
        content="ok",
        usage_metadata=None,
        response_metadata={
            "token_usage": {
                "prompt_tokens": 7,
                "completion_tokens": 4,
                "total_tokens": 11,
            }
        },
    )

    response = invoke_llm("hello")

    assert response.usage == {
        "prompt_tokens": 7,
        "completion_tokens": 4,
        "total_tokens": 11,
    }
    # 响应里没有模型名时回退到请求配置的模型名。
    assert response.model == "test-model"


def test_invoke_llm_computes_total_tokens_when_missing(monkeypatch):
    """上游只返回输入/输出 token 时，自动补 total_tokens。"""
    fake_cls, _ = _install_fake_chat(monkeypatch)
    fake_cls.next_response = SimpleNamespace(
        content="ok",
        usage_metadata={"input_tokens": 5, "output_tokens": 6},
        response_metadata={},
    )

    response = invoke_llm("hello")

    assert response.usage == {
        "prompt_tokens": 5,
        "completion_tokens": 6,
        "total_tokens": 11,
    }


def test_invoke_llm_returns_empty_usage_when_missing(monkeypatch):
    """上游完全未返回 usage 时保持空字典，不虚构 0。"""
    fake_cls, _ = _install_fake_chat(monkeypatch)
    fake_cls.next_response = SimpleNamespace(
        content="ok",
        response_metadata={},
    )

    assert invoke_llm("hello").usage == {}


def test_invoke_llm_extracts_text_from_content_blocks(monkeypatch):
    """content 为分段列表时拼接文本块。"""
    fake_cls, _ = _install_fake_chat(monkeypatch)
    fake_cls.next_response = SimpleNamespace(
        content=[
            {"type": "text", "text": "分析"},
            {"type": "text", "text": "结果"},
        ],
        usage_metadata=None,
        response_metadata={},
    )

    assert invoke_llm("hello").content == "分析结果"


@pytest.mark.parametrize("prompt", ["", "   ", None, 123])
def test_invoke_llm_rejects_invalid_prompt(monkeypatch, prompt):
    """空/非字符串 prompt 抛 ValueError，且不创建或调用模型客户端。"""
    _, instances = _install_fake_chat(monkeypatch)

    with pytest.raises(ValueError, match="prompt"):
        invoke_llm(prompt)

    assert instances == []


def test_invoke_llm_wraps_error_and_hides_api_key(monkeypatch):
    """底层调用异常包装为 RuntimeError，保留异常链并脱敏 API Key。"""
    fake_cls, _ = _install_fake_chat(monkeypatch)
    fake_cls.next_error = RuntimeError(
        "upstream failed with key test-key-secret"
    )

    with pytest.raises(RuntimeError, match="LLM 调用失败") as exc_info:
        invoke_llm("你好")

    error = exc_info.value
    assert "test-key-secret" not in str(error)
    assert "***" in str(error)
    assert isinstance(error.__cause__, RuntimeError)
