"""LLM 调用统一封装。

本模块是 Agent 节点与后续评测模块访问大模型的统一入口，集中处理：

1. **配置读取与校验**：从 ``app.config.settings`` 读取 LLM Key、接口地址
   和模型名，配置缺失时抛出可读的 ``RuntimeError``，不把 Key 写入日志；
2. **客户端创建与缓存**：统一构造 ``ChatOpenAI``，设置默认 temperature、
   超时与重试次数；按配置缓存客户端，避免每次调用重复创建连接池；
3. **统一调用入口**：``invoke_llm()`` 执行一次同步调用，``stream_llm()``
   执行同步流式调用并通过回调逐块产出正文增量；两者都返回结构化
   ``LLMResponse``（回复文本、实际模型、token usage 与调用耗时）；
4. **异常归一**：把底层 SDK/网络异常包装成 ``RuntimeError``，保留原始
   异常链，并对错误信息中的 API Key 做脱敏处理。

职责边界
--------
- 本模块不负责 Prompt 模板和版本管理（属于 ``app/agent/prompts/``）；
- 不负责意图分类、计划生成、答案生成等业务逻辑；
- 不负责业务层的 SSE 协议与答案拼装：``stream_llm()`` 只把模型文本增量
  交给 ``on_delta`` 回调，是否展示、如何重置由调用方决定；
- 不负责 Trace 持久化；``invoke_llm()`` / ``stream_llm()`` 在返回前会尝试
  调用 ``app.observe.usage.record_llm_usage()`` 记录 Token/成本事件（仅当
  当前存在 Trace 会话时生效），观测失败会被忽略，不影响调用结果。
"""

from __future__ import annotations

import logging
import math
import threading
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

from langchain_openai import ChatOpenAI

from app.common.network import create_http_client, prefer_ipv4_enabled
from app.common.validation import validate_non_empty_str, validate_non_negative_int
from app.config import settings
from app.observe.usage import record_llm_usage


logger = logging.getLogger(__name__)

# 默认生成温度：投研场景优先稳定、可复现，默认使用 0。
DEFAULT_TEMPERATURE = 0.0

# 单次 LLM 调用超时上限（秒）。底层 ChatOpenAI 客户端会将该值传递给 HTTP 请求。
DEFAULT_TIMEOUT_SECONDS = 30.0

# 失败时的最大自动重试次数，用于应对短暂网络抖动或限流。
DEFAULT_MAX_RETRIES = 2

# 模型客户端缓存：key 为完整解析后的配置参数，value 为 ChatOpenAI 实例。
# 缓存可复用底层 HTTP 连接池，同时保证不同模型/temperature/流式用量开关
# 的客户端互不干扰。
_LLM_CACHE: dict[
    tuple[str, str, str, float, float, int, bool, bool],
    ChatOpenAI,
] = {}
_LLM_CACHE_LOCK = threading.Lock()

__all__ = [
    "DEFAULT_MAX_RETRIES",
    "DEFAULT_TEMPERATURE",
    "DEFAULT_TIMEOUT_SECONDS",
    "LLMResponse",
    "get_llm",
    "invoke_llm",
    "reset_llm_cache",
    "stream_llm",
]


@dataclass(frozen=True)
class LLMResponse:
    """一次 LLM 调用的结构化返回结果。

    属性
    ----
    content:
        模型返回的文本内容。
    model:
        本次调用使用的模型名；优先取响应元数据中的模型名，缺失时回退为
        请求配置的模型名。
    usage:
        token 用量字典，字段采用 OpenAI 风格命名：
        ``prompt_tokens``、``completion_tokens``、``total_tokens``。
        上游未返回用量时为空字典，不虚构 0。
    latency_ms:
        从发起请求到收到响应的耗时（毫秒，保留 3 位小数）。
    """

    content: str
    model: str
    usage: dict[str, int]
    latency_ms: float


def _require_setting(value: object, env_name: str) -> str:
    """校验 LLM 必填配置并返回去除首尾空白后的字符串。

    参数
    ----
    value:
        从 settings 读取的配置值。
    env_name:
        对应的环境变量名，用于生成错误提示（例如 ``LLM_API_KEY``）。

    返回
    ----
    str
        去除首尾空白后的非空配置值。

    异常
    ----
    RuntimeError
        配置值不是字符串或为空时抛出。
    """
    normalized = value.strip() if isinstance(value, str) else ""
    if not normalized:
        raise RuntimeError(f"LLM 配置缺失：请在 .env 中设置 {env_name}")
    return normalized


def _resolve_model(model: str | None) -> str:
    """解析并校验本次调用使用的模型名。

    参数
    ----
    model:
        可选的模型名覆盖值；传 None 时使用 settings 中的默认模型。

    返回
    ----
    str
        去除首尾空白后的模型名。

    异常
    ----
    ValueError
        显式传入的 model 不是非空字符串时抛出。
    RuntimeError
        默认模型配置缺失时抛出。
    """
    if model is None:
        return _require_setting(settings.llm_model_id, "LLM_MODEL_ID")
    return validate_non_empty_str(model, "model").strip()


def _resolve_temperature(temperature: object) -> float:
    """校验并规范化 temperature 参数。

    参数
    ----
    temperature:
        生成温度；允许 int / float，拒绝 bool、非数值和非有限数值。

    返回
    ----
    float
        规范化后的温度值。

    异常
    ----
    ValueError
        类型或数值不合法时抛出。
    """
    if isinstance(temperature, bool) or not isinstance(temperature, (int, float)):
        raise ValueError("temperature 必须是有限数值")
    normalized = float(temperature)
    if not math.isfinite(normalized):
        raise ValueError("temperature 必须是有限数值")
    return normalized


def _resolve_timeout(timeout: object) -> float:
    """校验并规范化超时时间（秒）。

    参数
    ----
    timeout:
        超时秒数；允许正 int / float，拒绝 bool、非数值、非有限值和 <= 0。

    返回
    ----
    float
        规范化后的超时秒数。

    异常
    ----
    ValueError
        类型或数值不合法时抛出。
    """
    if isinstance(timeout, bool) or not isinstance(timeout, (int, float)):
        raise ValueError("timeout 必须是大于 0 的有限数值")
    normalized = float(timeout)
    if not math.isfinite(normalized) or normalized <= 0:
        raise ValueError("timeout 必须是大于 0 的有限数值")
    return normalized


def get_llm(
    *,
    model: str | None = None,
    temperature: float | None = None,
    timeout: float | None = None,
    max_retries: int | None = None,
    stream_usage: bool = False,
) -> ChatOpenAI:
    """获取配置好的 ChatOpenAI 客户端。

    参数
    ----
    model:
        可选模型名覆盖；默认使用 ``settings.llm_model_id``。
    temperature:
        可选生成温度覆盖；默认使用 ``DEFAULT_TEMPERATURE``。
    timeout:
        可选超时秒数覆盖；默认使用 ``DEFAULT_TIMEOUT_SECONDS``。
    max_retries:
        可选自动重试次数覆盖；默认使用 ``DEFAULT_MAX_RETRIES``。
    stream_usage:
        是否在流式调用结束时让底层返回 token usage。默认 ``False``，
        此时传给 ``ChatOpenAI`` 的参数与旧版完全一致；为 ``True`` 时
        额外传入 ``stream_usage=True`` 并作为独立客户端缓存。

    返回
    ----
    ChatOpenAI
        配置完成的客户端实例；相同配置参数会复用缓存实例。

    异常
    ----
    ValueError
        model、temperature、timeout、max_retries 或 stream_usage 参数不合法。
    RuntimeError
        LLM_API_KEY、LLM_BASE_URL 或 LLM_MODEL_ID 配置缺失时抛出。
    """
    resolved_model = _resolve_model(model)
    resolved_api_key = _require_setting(settings.llm_api_key, "LLM_API_KEY")
    resolved_base_url = _require_setting(settings.llm_base_url, "LLM_BASE_URL")
    resolved_temperature = _resolve_temperature(
        DEFAULT_TEMPERATURE if temperature is None else temperature
    )
    resolved_timeout = _resolve_timeout(
        DEFAULT_TIMEOUT_SECONDS if timeout is None else timeout
    )
    resolved_max_retries = validate_non_negative_int(
        DEFAULT_MAX_RETRIES if max_retries is None else max_retries,
        "max_retries",
    )
    if not isinstance(stream_usage, bool):
        raise ValueError("stream_usage 必须是布尔值")

    prefer_ipv4 = prefer_ipv4_enabled(settings)
    cache_key = (
        resolved_model,
        resolved_api_key,
        resolved_base_url,
        resolved_temperature,
        resolved_timeout,
        resolved_max_retries,
        prefer_ipv4,
        stream_usage,
    )

    # 缓存查看和创建放在同一把锁内：FastAPI 多线程并发调用时不会重复
    # 创建多个客户端，也不会把半初始化对象暴露给其他线程。
    with _LLM_CACHE_LOCK:
        cached = _LLM_CACHE.get(cache_key)
        if cached is not None:
            return cached

        llm_kwargs: dict[str, Any] = {
            "model": resolved_model,
            "api_key": resolved_api_key,
            "base_url": resolved_base_url,
            "temperature": resolved_temperature,
            "timeout": resolved_timeout,
            "max_retries": resolved_max_retries,
        }
        if stream_usage:
            # 流式调用需要底层在结束块附带 usage；默认非流式路径不传该参数，
            # 保持旧客户端的构造参数与缓存行为不变。
            llm_kwargs["stream_usage"] = True
        if prefer_ipv4:
            # 开启 NETWORK_PREFER_IPV4 时为 SDK 注入绑定 IPv4 的 httpx 客户端，
            # 避免优先连接不可达的 IPv6 地址；默认关闭保持 SDK 原行为。
            llm_kwargs["http_client"] = create_http_client(
                timeout=resolved_timeout,
                prefer_ipv4=True,
            )

        llm = ChatOpenAI(**llm_kwargs)
        _LLM_CACHE[cache_key] = llm
        return llm


def reset_llm_cache() -> None:
    """清空 LLM 客户端缓存。

    主要用于测试隔离：不同测试更换 settings 或 fake ChatOpenAI 后，
    清空缓存可避免命中上一个测试创建的客户端实例。
    """
    with _LLM_CACHE_LOCK:
        _LLM_CACHE.clear()


def _sanitize_error_text(text: str, api_key: str) -> str:
    """对错误信息中的 API Key 做脱敏。

    参数
    ----
    text:
        原始异常信息。
    api_key:
        当前配置的 API Key；为空字符串时不做替换。

    返回
    ----
    str
        将出现的 API Key 替换为 ``***`` 后的文本。
    """
    if api_key and api_key in text:
        return text.replace(api_key, "***")
    return text


def _extract_content(message: Any) -> str:
    """从 LangChain 返回的 AIMessage（或兼容对象）中提取文本内容。

    参数
    ----
    message:
        模型返回值。通常为 ``AIMessage``，也兼容测试替身或纯字符串。

    返回
    ----
    str
        提取出的文本内容；当 content 是分段列表时拼接各文本块。
    """
    content = getattr(message, "content", message)
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, Mapping) and isinstance(block.get("text"), str):
                parts.append(block["text"])
        return "".join(parts)
    return str(content)


def _coerce_token_count(value: object) -> int | None:
    """把上游 usage 字段转换成非负整数，不合法值返回 None。

    参数
    ----
    value:
        上游返回的 token 数值，可能是 int / float / None / 其他类型。

    返回
    ----
    int | None
        非负整数；bool、负值、非数值、非有限浮点数返回 None。
    """
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value if value >= 0 else None
    if isinstance(value, float):
        if not math.isfinite(value) or value < 0:
            return None
        return int(value)
    return None


def _normalize_usage_mapping(
    mapping: object,
    *,
    input_keys: tuple[str, ...],
    output_keys: tuple[str, ...],
) -> dict[str, int]:
    """把不同命名风格的 usage 字典归一为 prompt/completion/total 三字段。

    参数
    ----
    mapping:
        上游 usage 字典，可能使用 input/output 命名或 prompt/completion 命名。
    input_keys:
        输入 token 的候选字段名，按优先级排列。
    output_keys:
        输出 token 的候选字段名，按优先级排列。

    返回
    ----
    dict[str, int]
        归一后的 token 用量；仅在能拿到有效值时写入对应字段。
        如果只有输入/输出两项，会自动计算 total_tokens。
    """
    if not isinstance(mapping, Mapping):
        return {}

    prompt_tokens: int | None = None
    for key in input_keys:
        prompt_tokens = _coerce_token_count(mapping.get(key))
        if prompt_tokens is not None:
            break

    completion_tokens: int | None = None
    for key in output_keys:
        completion_tokens = _coerce_token_count(mapping.get(key))
        if completion_tokens is not None:
            break

    total_tokens = _coerce_token_count(mapping.get("total_tokens"))
    if (
        total_tokens is None
        and prompt_tokens is not None
        and completion_tokens is not None
    ):
        total_tokens = prompt_tokens + completion_tokens

    usage: dict[str, int] = {}
    if prompt_tokens is not None:
        usage["prompt_tokens"] = prompt_tokens
    if completion_tokens is not None:
        usage["completion_tokens"] = completion_tokens
    if total_tokens is not None:
        usage["total_tokens"] = total_tokens
    return usage


def _extract_usage(message: Any) -> dict[str, int]:
    """从模型响应中提取并归一 token 用量。

    参数
    ----
    message:
        LangChain AIMessage 或兼容对象。

    返回
    ----
    dict[str, int]
        归一后的 usage 字典（``prompt_tokens / completion_tokens / total_tokens``）；
        上游没有提供用量时返回空字典。

    说明
    ----
    优先读取 LangChain 标准字段 ``usage_metadata``（input/output 命名）；
    若为空，再兼容 OpenAI 风格 ``response_metadata.token_usage`` /
    ``response_metadata.usage``（prompt/completion 命名）。
    """
    usage_metadata = getattr(message, "usage_metadata", None)
    normalized = _normalize_usage_mapping(
        usage_metadata,
        input_keys=("input_tokens", "prompt_tokens"),
        output_keys=("output_tokens", "completion_tokens"),
    )
    if normalized:
        return normalized

    response_metadata = getattr(message, "response_metadata", None)
    if isinstance(response_metadata, Mapping):
        for key in ("token_usage", "usage"):
            normalized = _normalize_usage_mapping(
                response_metadata.get(key),
                input_keys=("prompt_tokens", "input_tokens"),
                output_keys=("completion_tokens", "output_tokens"),
            )
            if normalized:
                return normalized
    return {}


def _extract_model_name(message: Any, fallback: str) -> str:
    """提取响应中的实际模型名，缺失时回退到请求模型名。

    参数
    ----
    message:
        模型响应对象。
    fallback:
        请求时使用的模型名。

    返回
    ----
    str
        响应元数据中的模型名，或回退值。
    """
    response_metadata = getattr(message, "response_metadata", None)
    if isinstance(response_metadata, Mapping):
        for key in ("model_name", "model"):
            model_name = response_metadata.get(key)
            if isinstance(model_name, str) and model_name:
                return model_name
    return fallback


def invoke_llm(
    prompt: str,
    *,
    model: str | None = None,
    temperature: float | None = None,
    timeout: float | None = None,
    max_retries: int | None = None,
) -> LLMResponse:
    """调用 LLM 并返回结构化的文本、用量和耗时信息。

    参数
    ----
    prompt:
        发送给模型的文本，必须是非空字符串。后续如需多轮消息列表，
        应通过模板层拼接或扩展本模块的调用入口。
    model / temperature / timeout / max_retries:
        可选的单次调用覆盖参数，含义与 :func:`get_llm` 相同。

    返回
    ----
    LLMResponse
        包含回复内容、模型名、归一后的 token usage 与耗时。

    异常
    ----
    ValueError
        prompt 为空，或覆盖参数不合法时抛出。
    RuntimeError
        LLM 配置缺失，或模型调用失败（网络、超时、限流、鉴权等）时抛出；
        错误信息中不会包含 API Key。

    说明
    ----
    1. 底层 ``ChatOpenAI`` 已配置 ``timeout`` 与 ``max_retries``，
       对短暂网络抖动自动重试；
    2. 本函数不解析业务 JSON，也不做 Prompt 业务判断，节点拿到
       ``LLMResponse.content`` 后自行解析和兜底。
    """
    normalized_prompt = validate_non_empty_str(prompt, "prompt")
    resolved_model = _resolve_model(model)
    llm = get_llm(
        model=resolved_model,
        temperature=temperature,
        timeout=timeout,
        max_retries=max_retries,
    )

    started = time.perf_counter()
    try:
        message = llm.invoke(normalized_prompt)
    except Exception as exc:
        api_key = (
            settings.llm_api_key.strip()
            if isinstance(settings.llm_api_key, str)
            else ""
        )
        error_text = _sanitize_error_text(str(exc), api_key)
        raise RuntimeError(
            f"LLM 调用失败（model={resolved_model}）："
            f"{type(exc).__name__}: {error_text}"
        ) from exc

    latency_ms = round((time.perf_counter() - started) * 1000.0, 3)
    content = _extract_content(message)
    usage = _extract_usage(message)
    actual_model = _extract_model_name(message, resolved_model)

    response = LLMResponse(
        content=content,
        model=actual_model,
        usage=usage,
        latency_ms=latency_ms,
    )
    try:
        # 旁路观测：只有当前处于 Trace 会话时才记录 Token/成本事件；
        # 记录失败不得影响 LLM 调用结果。
        record_llm_usage(
            model=actual_model,
            usage=usage,
            latency_ms=latency_ms,
        )
    except Exception:  # noqa: BLE001 - 观测失败不得影响 LLM 调用
        pass
    return response


def stream_llm(
    prompt: str,
    *,
    on_delta: Callable[[str], None] | None = None,
    model: str | None = None,
    temperature: float | None = None,
    timeout: float | None = None,
    max_retries: int | None = None,
) -> LLMResponse:
    """以同步流式方式调用 LLM，并在返回时汇总为完整的结构化响应。

    参数
    ----
    prompt:
        发送给模型的文本，必须是非空字符串。
    on_delta:
        可选增量回调，每收到一块非空文本就调用一次，参数为该块文本；
        回调异常只记录 warning 并被忽略，不影响模型调用与最终结果；
        为 None 时不对外发送增量。
    model / temperature / timeout / max_retries:
        可选的单次调用覆盖参数，含义与 :func:`get_llm` 相同。

    返回
    ----
    LLMResponse
        包含完整回复文本（所有增量拼接）、实际模型名、归一后的 token
        usage 与整次调用的耗时（毫秒）。

    异常
    ----
    ValueError
        prompt 为空、on_delta 不是可调用对象，或覆盖参数不合法时抛出。
    RuntimeError
        LLM 配置缺失，或流式调用失败（网络、超时、限流、鉴权等）时抛出；
        错误信息中不会包含 API Key，已发出的增量不会回滚，由调用方按
        reset / error 语义处理。

    说明
    ----
    1. 使用带 ``stream_usage=True`` 的独立客户端缓存调用 ``llm.stream()``，
       以便在最后一块拿到 token usage；如果底层客户端没有 ``stream()``
       方法（测试替身等），退回 ``invoke()`` 并一次性把完整正文交给
       ``on_delta``；
    2. usage 以最后一个非空值为准，模型名优先取响应元数据，缺失时回退
       请求模型名；上游未返回 usage 时保持空字典，不虚构 0；
    3. 返回前与 ``invoke_llm()`` 一样调用 ``record_llm_usage()``，让流式
       调用也进入 ``logs.llm_usage`` 统计，观测失败被忽略；
    4. 无论正常结束还是异常退出，都会尽力关闭底层流迭代器。
    """
    normalized_prompt = validate_non_empty_str(prompt, "prompt")
    if on_delta is not None and not callable(on_delta):
        raise ValueError("on_delta 必须是可调用对象")
    resolved_model = _resolve_model(model)
    llm = get_llm(
        model=resolved_model,
        temperature=temperature,
        timeout=timeout,
        max_retries=max_retries,
        stream_usage=True,
    )
    api_key = (
        settings.llm_api_key.strip()
        if isinstance(settings.llm_api_key, str)
        else ""
    )

    def emit_delta(text: str) -> None:
        """安全地把增量交给调用方回调；回调失败不得打断模型流。"""
        if not text or on_delta is None:
            return
        try:
            on_delta(text)
        except Exception as exc:  # noqa: BLE001 - 展示回调是旁路能力
            logger.warning(
                "流式增量回调失败（已忽略）：%s",
                type(exc).__name__,
            )

    started = time.perf_counter()
    parts: list[str] = []
    usage: dict[str, int] = {}
    actual_model = resolved_model

    try:
        stream_method = getattr(llm, "stream", None)
        if callable(stream_method):
            iterator = stream_method(normalized_prompt)
            try:
                for chunk in iterator:
                    chunk_text = _extract_content(chunk)
                    if chunk_text:
                        parts.append(chunk_text)
                        emit_delta(chunk_text)
                    chunk_usage = _extract_usage(chunk)
                    if chunk_usage:
                        usage = chunk_usage
                    actual_model = _extract_model_name(
                        chunk,
                        actual_model,
                    )
            finally:
                close = getattr(iterator, "close", None)
                if callable(close):
                    try:
                        close()
                    except Exception:  # noqa: BLE001 - 关闭流失败可忽略
                        pass
        else:
            # 兼容没有实现 stream() 的客户端替身：退回一次性调用并整体回调。
            message = llm.invoke(normalized_prompt)
            content = _extract_content(message)
            if content:
                parts.append(content)
                emit_delta(content)
            usage = _extract_usage(message)
            actual_model = _extract_model_name(message, resolved_model)
    except Exception as exc:
        error_text = _sanitize_error_text(str(exc), api_key)
        raise RuntimeError(
            f"LLM 流式调用失败（model={resolved_model}）："
            f"{type(exc).__name__}: {error_text}"
        ) from exc

    latency_ms = round((time.perf_counter() - started) * 1000.0, 3)
    response = LLMResponse(
        content="".join(parts),
        model=actual_model,
        usage=usage,
        latency_ms=latency_ms,
    )
    try:
        # 旁路观测：与 invoke_llm 一致，流式调用结束也记录 token / 成本。
        record_llm_usage(
            model=actual_model,
            usage=usage,
            latency_ms=latency_ms,
        )
    except Exception:  # noqa: BLE001 - 观测失败不得影响 LLM 调用
        pass
    return response
