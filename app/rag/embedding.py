"""Embedding 接口封装：DashScope text-embedding-v4（OpenAI 兼容端点）。

职责：
    - 读取 .env 中的 embed_api_key / embed_base_url / embed_model；
    - 调用 /embeddings 接口生成 1024 维向量；
    - 支持单条和批量文本，批量请求按 batch_size 自动分批；
    - 校验返回数量、index 顺序和向量维度。

本模块只负责生成向量，不写 Qdrant、不读 JSONL、不做 BM25。
"""

from __future__ import annotations

import httpx

from app.common.network import create_http_client, prefer_ipv4_enabled
from app.common.validation import validate_positive_int
from app.config import settings

# 项目统一使用 1024 维向量；返回维度不符时直接报错，避免写入错误集合。
EMBEDDING_DIMENSION = 1024

# 单次请求的文本数量上限。批量文本超过该值时自动拆成多次请求。
DEFAULT_BATCH_SIZE = 10

# 连接和读取分开设置：连接慢时尽快失败，读取给足批量 embedding 时间。
EMBED_TIMEOUT = httpx.Timeout(60.0, connect=15.0)


def _build_embedding_endpoint() -> str:
    """根据配置拼出 Embedding 接口的完整 URL。

    返回：
        以 /embeddings 结尾的完整地址。

    异常：
        RuntimeError: 未配置 embed_base_url。

    说明：
        embed_base_url 通常是 https://.../compatible-mode/v1；
        如果调用方已经把完整 /embeddings 地址写进配置，则直接使用。
    """
    base_url = str(settings.embed_base_url or "").strip().rstrip("/")
    if not base_url:
        raise RuntimeError("未配置 embed_base_url，无法调用 Embedding 接口")

    # 兼容配置里已写完整 /embeddings 路径的情况，避免重复拼接。
    if base_url.endswith("/embeddings"):
        return base_url
    return f"{base_url}/embeddings"


def _parse_embedding_response(
    payload: object,
    expected_count: int,
) -> list[list[float]]:
    """解析并校验 Embedding 接口响应。

    参数：
        payload: 接口返回的 JSON 对象。
        expected_count: 本次请求的输入文本数量。

    返回：
        list[list[float]]，按输入顺序排列的向量列表。

    异常：
        RuntimeError: 响应结构不合法、返回数量不符、index 异常、
            向量维度不是 1024，或向量包含非数值元素。
    """
    if not isinstance(payload, dict):
        raise RuntimeError("Embedding 接口返回的不是 JSON 对象")

    items = payload.get("data")
    if not isinstance(items, list):
        raise RuntimeError("Embedding 接口返回缺少 data 列表")
    if len(items) != expected_count:
        raise RuntimeError(
            f"Embedding 返回数量不匹配：期望 {expected_count}，实际 {len(items)}"
        )

    # 响应里的 index 表示对应输入文本的位置；先收集再按 index 排序。
    indexed_items: list[tuple[int, object]] = []
    for item in items:
        if not isinstance(item, dict):
            raise RuntimeError("Embedding 返回的 data 元素不是对象")
        index = item.get("index")
        if (
            not isinstance(index, int)
            or isinstance(index, bool)
            or index < 0
            or index >= expected_count
        ):
            raise RuntimeError(f"Embedding 返回的 index 不合法：{index!r}")
        indexed_items.append((index, item))

    # 服务端可能乱序返回 data，必须按 index 还原为输入顺序并校验无缺号。
    indexed_items.sort(key=lambda pair: pair[0])
    indexes = [index for index, _ in indexed_items]
    if indexes != list(range(expected_count)):
        raise RuntimeError(
            f"Embedding 返回的 index 不连续：{indexes}"
        )

    vectors: list[list[float]] = []
    for _, item in indexed_items:
        # 维度必须与 Qdrant 集合配置一致，否则写入后无法检索。
        embedding = item.get("embedding")
        if not isinstance(embedding, list):
            raise RuntimeError("Embedding 返回的 embedding 不是列表")
        if len(embedding) != EMBEDDING_DIMENSION:
            raise RuntimeError(
                f"Embedding 向量维度不是 {EMBEDDING_DIMENSION}："
                f"实际 {len(embedding)}"
            )
        try:
            vector = [float(value) for value in embedding]
        except (TypeError, ValueError) as exc:
            raise RuntimeError("Embedding 向量包含非数值元素") from exc
        vectors.append(vector)

    return vectors


def _request_embeddings(
    client: httpx.Client,
    endpoint: str,
    api_key: str,
    texts: list[str],
) -> list[list[float]]:
    """向 Embedding 接口发送一次批量请求并返回向量列表。

    参数：
        client: 复用的 httpx.Client。
        endpoint: /embeddings 完整 URL。
        api_key: DashScope API Key。
        texts: 本次请求的文本列表。

    返回：
        list[list[float]]，与 texts 顺序一致的 1024 维向量。

    异常：
        RuntimeError: HTTP 请求失败、响应不是 JSON 或结构校验失败。
    """
    request_payload = {
        "model": settings.embed_model,
        "input": texts,
        "dimensions": EMBEDDING_DIMENSION,
        "encoding_format": "float",
    }
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }

    try:
        response = client.post(
            endpoint,
            headers=headers,
            json=request_payload,
        )
        response.raise_for_status()
    except httpx.HTTPStatusError as exc:
        # 截取一段响应体，便于定位模型名、维度或配额问题；不包含 API Key。
        status_code = exc.response.status_code
        response_text = exc.response.text[:500]
        raise RuntimeError(
            f"Embedding 请求失败（HTTP {status_code}）：{response_text}"
        ) from exc
    except httpx.HTTPError as exc:
        raise RuntimeError(f"Embedding 请求失败：{exc}") from exc

    try:
        response_payload = response.json()
    except ValueError as exc:
        raise RuntimeError("Embedding 接口返回的不是合法 JSON") from exc

    return _parse_embedding_response(response_payload, len(texts))


def embed_texts(
    texts: list[str],
    batch_size: int = DEFAULT_BATCH_SIZE,
) -> list[list[float]]:
    """批量生成文本向量。

    参数：
        texts: 待向量化的文本列表，每项必须是非空字符串。
        batch_size: 单次请求最多发送多少条文本，默认 10。

    返回：
        list[list[float]]，与输入顺序一致的 1024 维向量列表；
        输入为空列表时返回空列表。

    异常：
        ValueError: texts 不是列表、包含非字符串或空字符串，
            或 batch_size 不是正整数。
        RuntimeError: 未配置 API Key/地址/模型，HTTP 请求失败，
            或接口响应结构/数量/维度不符合预期。
    """
    if not isinstance(texts, list):
        raise ValueError("texts 必须是字符串列表")
    batch_size = validate_positive_int(batch_size, "batch_size")

    for index, text in enumerate(texts):
        if not isinstance(text, str):
            raise ValueError(f"第 {index} 条文本必须是字符串")
        if not text.strip():
            raise ValueError(f"第 {index} 条文本不能为空")

    if not texts:
        return []

    api_key = str(settings.embed_api_key or "").strip()
    if not api_key:
        raise RuntimeError("未配置 embed_api_key，无法调用 Embedding 接口")
    if not str(settings.embed_model or "").strip():
        raise RuntimeError("未配置 embed_model，无法调用 Embedding 接口")

    endpoint = _build_embedding_endpoint()
    all_vectors: list[list[float]] = []

    # 批量请求可能超过服务端限制，这里按 batch_size 分批，保持原始顺序合并；
    # create_http_client 根据 NETWORK_PREFER_IPV4 决定是否强制走 IPv4。
    prefer_ipv4 = prefer_ipv4_enabled(settings)
    with create_http_client(timeout=EMBED_TIMEOUT, prefer_ipv4=prefer_ipv4) as client:
        # 按 batch_size 分批请求并保持原始顺序拼接，避免超过服务端单次限制。
        for start in range(0, len(texts), batch_size):
            batch = texts[start:start + batch_size]
            batch_vectors = _request_embeddings(
                client=client,
                endpoint=endpoint,
                api_key=api_key,
                texts=batch,
            )
            all_vectors.extend(batch_vectors)

    return all_vectors


def embed_text(text: str) -> list[float]:
    """生成单条文本的 1024 维向量。

    参数：
        text: 非空文本字符串。

    返回：
        list[float]，长度为 1024 的向量。

    异常：
        ValueError: text 不是非空字符串。
        RuntimeError: 配置缺失、请求失败或响应维度不符。
    """
    if not isinstance(text, str) or not text.strip():
        raise ValueError("text 必须是非空字符串")

    return embed_texts([text])[0]
