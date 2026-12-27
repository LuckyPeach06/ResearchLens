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
    stream_llm,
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
        next_stream_chunks: list = []

        def __init__(self, **kwargs) -> None:
            self.kwargs = kwargs
            self.calls: list[str] = []
            type(self).instances.append(self)

        def invoke(self, prompt: str) -> object:
            self.calls.append(prompt)
            if type(self).next_error is not None:
                raise type(self).next_error
            return type(self).next_response

        def stream(self, prompt: str):
            self.calls.append(prompt)
            chunks = list(type(self).next_stream_chunks)

            def generator():
                for chunk in chunks:
                    if isinstance(chunk, BaseException):
                        raise chunk
                    yield chunk

            return generator()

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


# ---------------------------------------------------------------------------
# stream_llm：流式调用、增量回调、usage、异常与回退
# ---------------------------------------------------------------------------

def test_get_llm_stream_usage_flag_creates_separate_cached_client(monkeypatch):
    """stream_usage=True 透传给客户端并独立缓存；默认路径不传该参数。"""
    _, instances = _install_fake_chat(monkeypatch)

    default_client = get_llm()
    streaming_client = get_llm(stream_usage=True)
    streaming_again = get_llm(stream_usage=True)

    assert default_client is not streaming_client
    assert streaming_client is streaming_again
    assert len(instances) == 2
    assert "stream_usage" not in instances[0].kwargs
    assert instances[1].kwargs["stream_usage"] is True


def test_get_llm_rejects_non_bool_stream_usage(monkeypatch):
    """stream_usage 不是布尔值时抛 ValueError，且不创建客户端。"""
    _, instances = _install_fake_chat(monkeypatch)

    with pytest.raises(ValueError, match="stream_usage"):
        get_llm(stream_usage="yes")  # type: ignore[arg-type]

    assert instances == []


def test_stream_llm_emits_deltas_and_aggregates_usage(monkeypatch):
    """流式调用按块回调增量，返回拼接正文、模型、usage 与耗时。"""
    fake_cls, instances = _install_fake_chat(monkeypatch)
    fake_cls.next_stream_chunks = [
        SimpleNamespace(
            content="第一",
            usage_metadata=None,
            response_metadata={},
        ),
        SimpleNamespace(
            content="段回答",
            usage_metadata=None,
            response_metadata={},
        ),
        SimpleNamespace(
            content="",
            usage_metadata={
                "input_tokens": 10,
                "output_tokens": 4,
                "total_tokens": 14,
            },
            response_metadata={"model_name": "deepseek-stream"},
        ),
    ]
    deltas: list[str] = []

    response = stream_llm(
        "请分析",
        on_delta=deltas.append,
        temperature=0.1,
    )

    assert isinstance(response, LLMResponse)
    assert deltas == ["第一", "段回答"]
    assert response.content == "第一段回答"
    assert response.model == "deepseek-stream"
    assert response.usage == {
        "prompt_tokens": 10,
        "completion_tokens": 4,
        "total_tokens": 14,
    }
    assert response.latency_ms >= 0
    assert instances[0].calls == ["请分析"]
    assert instances[0].kwargs["stream_usage"] is True
    assert instances[0].kwargs["temperature"] == 0.1


def test_stream_llm_supports_content_blocks_and_openai_usage(monkeypatch):
    """流式 chunk 支持分段 content 与 response_metadata.token_usage。"""
    fake_cls, _ = _install_fake_chat(monkeypatch)
    fake_cls.next_stream_chunks = [
        SimpleNamespace(
            content=[{"type": "text", "text": "分析"}, {"text": "结果"}],
            usage_metadata=None,
            response_metadata={
                "token_usage": {
                    "prompt_tokens": 6,
                    "completion_tokens": 3,
                    "total_tokens": 9,
                }
            },
        )
    ]
    deltas: list[str] = []

    response = stream_llm("问题", on_delta=deltas.append)

    assert deltas == ["分析结果"]
    assert response.content == "分析结果"
    assert response.usage == {
        "prompt_tokens": 6,
        "completion_tokens": 3,
        "total_tokens": 9,
    }
    # 未返回模型名时回退请求配置的模型名。
    assert response.model == "test-model"


def test_stream_llm_returns_empty_usage_when_missing(monkeypatch):
    """上游未返回 usage 时保持空字典，不虚构 0。"""
    fake_cls, _ = _install_fake_chat(monkeypatch)
    fake_cls.next_stream_chunks = [
        SimpleNamespace(content="ok", response_metadata={})
    ]

    response = stream_llm("hello")

    assert response.content == "ok"
    assert response.usage == {}


def test_stream_llm_ignores_on_delta_callback_error(monkeypatch, caplog):
    """增量回调抛异常只记 warning，不中断流式调用与最终结果。"""
    fake_cls, _ = _install_fake_chat(monkeypatch)
    fake_cls.next_stream_chunks = [
        SimpleNamespace(content="A", response_metadata={}),
        SimpleNamespace(content="B", response_metadata={}),
    ]

    def broken_callback(text: str) -> None:
        raise RuntimeError("渲染失败")

    with caplog.at_level("WARNING", logger="app.llm"):
        response = stream_llm("hi", on_delta=broken_callback)

    assert response.content == "AB"
    assert any("流式增量回调失败" in record.message for record in caplog.records)


def test_stream_llm_wraps_error_and_hides_api_key(monkeypatch):
    """流中途异常包装为 RuntimeError，保留异常链、脱敏 Key 且已发增量不回滚。"""
    fake_cls, _ = _install_fake_chat(monkeypatch)
    fake_cls.next_stream_chunks = [
        SimpleNamespace(content="部分", response_metadata={}),
        RuntimeError("upstream failed with key test-key-secret"),
    ]
    deltas: list[str] = []

    with pytest.raises(RuntimeError, match="LLM 流式调用失败") as exc_info:
        stream_llm("你好", on_delta=deltas.append)

    error = exc_info.value
    assert deltas == ["部分"]
    assert "test-key-secret" not in str(error)
    assert "***" in str(error)
    assert isinstance(error.__cause__, RuntimeError)


def test_stream_llm_closes_underlying_stream(monkeypatch):
    """正常结束与异常退出时都会尽力关闭底层流迭代器。"""
    state = {"closed": 0}

    class FakeStreamClient:
        kwargs: dict = {}

        def __init__(self, **kwargs) -> None:
            self.kwargs = kwargs

        def stream(self, prompt: str):
            def generator():
                try:
                    yield SimpleNamespace(content="块", response_metadata={})
                finally:
                    state["closed"] += 1

            return generator()

    monkeypatch.setattr(llm_module, "ChatOpenAI", FakeStreamClient)
    monkeypatch.setattr(llm_module, "settings", _make_settings())

    response = stream_llm("hi")
    assert response.content == "块"
    assert state["closed"] == 1


def test_stream_llm_falls_back_to_invoke_when_stream_missing(monkeypatch):
    """客户端没有 stream() 时退回 invoke，并把完整正文一次性交给回调。"""
    calls: list[str] = []

    class LegacyClient:
        def invoke(self, prompt: str):
            calls.append(prompt)
            return SimpleNamespace(
                content="整体回答",
                usage_metadata={
                    "input_tokens": 3,
                    "output_tokens": 2,
                    "total_tokens": 5,
                },
                response_metadata={},
            )

    captured_kwargs: dict = {}

    def fake_get_llm(**kwargs):
        captured_kwargs.update(kwargs)
        return LegacyClient()

    monkeypatch.setattr(llm_module, "get_llm", fake_get_llm)
    monkeypatch.setattr(llm_module, "settings", _make_settings())
    deltas: list[str] = []

    response = stream_llm("问题", on_delta=deltas.append)

    assert calls == ["问题"]
    assert captured_kwargs["stream_usage"] is True
    assert deltas == ["整体回答"]
    assert response.content == "整体回答"
    assert response.usage == {
        "prompt_tokens": 3,
        "completion_tokens": 2,
        "total_tokens": 5,
    }


@pytest.mark.parametrize("prompt", ["", "   ", None, 123])
def test_stream_llm_rejects_invalid_prompt(monkeypatch, prompt):
    """空/非字符串 prompt 抛 ValueError，不创建或调用模型客户端。"""
    _, instances = _install_fake_chat(monkeypatch)

    with pytest.raises(ValueError, match="prompt"):
        stream_llm(prompt)

    assert instances == []


def test_stream_llm_rejects_non_callable_on_delta(monkeypatch):
    """on_delta 不是可调用对象时抛 ValueError，不创建客户端。"""
    _, instances = _install_fake_chat(monkeypatch)

    with pytest.raises(ValueError, match="on_delta"):
        stream_llm("问题", on_delta="not-callable")  # type: ignore[arg-type]

    assert instances == []


def test_stream_llm_records_usage_event_and_ignores_record_failure(monkeypatch):
    """流式调用记录 llm_usage；观测记录异常不影响返回结果。"""
    fake_cls, _ = _install_fake_chat(monkeypatch)
    fake_cls.next_stream_chunks = [
        SimpleNamespace(
            content="结果",
            usage_metadata={
                "input_tokens": 8,
                "output_tokens": 2,
                "total_tokens": 10,
            },
            response_metadata={"model_name": "stream-model"},
        )
    ]
    captured: list[dict] = []

    def fake_record(**kwargs):
        captured.append(kwargs)
        raise RuntimeError("观测失败")

    monkeypatch.setattr(llm_module, "record_llm_usage", fake_record)

    response = stream_llm("问题")

    assert response.content == "结果"
    assert captured and captured[0]["model"] == "stream-model"
    assert captured[0]["usage"] == {
        "prompt_tokens": 8,
        "completion_tokens": 2,
        "total_tokens": 10,
    }


def test_stream_llm_usage_is_persisted_in_trace_session(monkeypatch, tmp_path):
    """在 trace_session 内调用 stream_llm 会写入 logs.llm_usage。"""
    from app.data.db import connect, init_schema
    from app.observe.trace import trace_session

    fake_cls, _ = _install_fake_chat(monkeypatch)
    fake_cls.next_stream_chunks = [
        SimpleNamespace(content="流式结果", response_metadata={}),
        SimpleNamespace(
            content="",
            usage_metadata={
                "input_tokens": 11,
                "output_tokens": 5,
                "total_tokens": 16,
            },
            response_metadata={"model_name": "stream-model"},
        ),
    ]
    db_path = tmp_path / "stream_usage.duckdb"
    conn = connect(db_path)
    try:
        init_schema(conn)
    finally:
        conn.close()

    with trace_session(trace_id="trace-stream-usage", db_path=db_path):
        response = stream_llm("记录用量")

    assert response.content == "流式结果"
    conn = connect(db_path)
    try:
        row = conn.execute(
            """
            SELECT model, prompt_tokens, completion_tokens, total_tokens
            FROM logs.llm_usage
            WHERE trace_id = ?
            """,
            ["trace-stream-usage"],
        ).fetchone()
    finally:
        conn.close()
    assert row == ("stream-model", 11, 5, 16)
