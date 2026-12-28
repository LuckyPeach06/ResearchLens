"""Qdrant 向量库集合管理。

职责：
    - 读取 .env 中的 Qdrant 配置并创建客户端；
    - 确保项目集合存在，向量维度为 1024、距离度量为 Cosine；
    - 集合已存在时校验配置是否一致，避免后续写入/检索口径不一致。

本模块只管理集合，不负责 chunk 向量化和批量写入。
"""

from __future__ import annotations

from qdrant_client import QdrantClient
from qdrant_client.http import models

from app.config import settings

# 与 embedding 模型 text-embedding-v4 的输出维度保持一致。
VECTOR_SIZE = 1024

# 文本语义检索使用余弦距离。
DISTANCE = models.Distance.COSINE

# 检索过滤需要的 payload 索引字段及其类型。
# code 用 keyword 支持 MatchValue 股票代码过滤；
# report_year 用 integer 支持按年报年度过滤。
REQUIRED_PAYLOAD_INDEXES = (
    ("code", models.PayloadSchemaType.KEYWORD),
    ("report_year", models.PayloadSchemaType.INTEGER),
)

# 单次 Qdrant 请求超时（秒）；云端偶发延迟时避免默认超时过短。
QDRANT_TIMEOUT = 60


def get_qdrant_client() -> QdrantClient:
    """根据 .env 配置创建 Qdrant 客户端。

    返回：
        配置好的 QdrantClient。

    异常：
        RuntimeError: 未配置 qdrant_url。
    """
    url = str(settings.qdrant_url or "").strip()
    if not url:
        raise RuntimeError("未配置 qdrant_url，无法连接 Qdrant")

    api_key = str(settings.qdrant_api_key or "").strip() or None
    return QdrantClient(
        url=url,
        api_key=api_key,
        timeout=QDRANT_TIMEOUT,
    )


def _get_collection_name() -> str:
    """读取并校验配置中的 Qdrant 集合名。

    返回：
        非空的集合名字符串。

    异常：
        RuntimeError: 未配置 qdrant_collection。
    """
    collection_name = str(settings.qdrant_collection or "").strip()
    if not collection_name:
        raise RuntimeError("未配置 qdrant_collection，无法确定目标集合")
    return collection_name


def _validate_collection_config(info: object, collection_name: str) -> None:
    """校验已有集合的向量维度和距离度量。

    参数：
        info: QdrantClient.get_collection() 返回的集合信息。
        collection_name: 集合名称，用于错误信息。

    异常：
        RuntimeError: 集合使用命名向量、不是单向量配置，
            或向量维度/距离度量与项目要求不一致。
    """
    config = getattr(info, "config", None)
    params = getattr(config, "params", None)
    vectors = getattr(params, "vectors", None)

    # 当前项目只使用无名单向量配置；命名向量结构不同，不能静默接受。
    if not isinstance(vectors, models.VectorParams):
        raise RuntimeError(
            f"集合 {collection_name} 不是单向量配置，"
            "当前只支持默认向量空间"
        )

    if vectors.size != VECTOR_SIZE:
        raise RuntimeError(
            f"集合 {collection_name} 向量维度不匹配："
            f"期望 {VECTOR_SIZE}，实际 {vectors.size}"
        )

    if vectors.distance != DISTANCE:
        actual_distance = getattr(vectors.distance, "value", vectors.distance)
        raise RuntimeError(
            f"集合 {collection_name} 距离度量不匹配："
            f"期望 {DISTANCE.value}，实际 {actual_distance}"
        )


def _ensure_payload_indexes(
    client: QdrantClient,
    collection_name: str,
    info: object,
) -> None:
    """确保检索过滤需要的 payload 字段索引存在。

    参数：
        client: 已连接的 Qdrant 客户端。
        collection_name: 目标集合名。
        info: QdrantClient.get_collection() 返回的集合信息，
            其中的 payload_schema 记录当前已有索引。

    异常：
        RuntimeError: 创建 payload index 失败。

    说明：
        当前检索会按 code 和 report_year 过滤；Qdrant 要求过滤字段存在
        对应类型的 payload index。这里逐字段检查 payload_schema，缺失的
        才创建，已有索引不重复创建。
    """
    payload_schema = getattr(info, "payload_schema", None) or {}
    # 只补缺失的 payload index；已有索引不重复创建，保证初始化幂等。
    for field_name, field_schema in REQUIRED_PAYLOAD_INDEXES:
        if field_name in payload_schema:
            continue

        try:
            client.create_payload_index(
                collection_name=collection_name,
                field_name=field_name,
                field_schema=field_schema,
                wait=True,
            )
        except Exception as exc:
            raise RuntimeError(
                f"创建 Qdrant payload 索引失败："
                f"{collection_name}.{field_name}（{exc}）"
            ) from exc


def ensure_collection(recreate: bool = False) -> str:
    """确保项目 Qdrant 集合存在且配置正确。

    参数：
        recreate: 为 True 时，集合已存在也会先删除再重新创建；
            默认 False，只做幂等检查/创建。

    返回：
        项目使用的集合名。

    异常：
        RuntimeError: 未配置集合名或连接失败；
            集合已存在但向量维度/距离度量不匹配；
            创建或校验集合失败。

    说明：
        默认配置为 1024 维、Cosine 距离，与 embedding 模块保持一致；
        同时确保 code 字段存在 keyword payload index、report_year 字段
        存在 integer payload index，供按股票代码和年报年度过滤。
    """
    collection_name = _get_collection_name()
    client = get_qdrant_client()

    try:
        exists = client.collection_exists(collection_name)
    except Exception as exc:
        raise RuntimeError(
            f"检查 Qdrant 集合失败：{collection_name}（{exc}）"
        ) from exc

    # 只有显式指定 recreate=True 才删除已有集合，避免误清空数据。
    if exists and recreate:
        try:
            client.delete_collection(collection_name=collection_name)
        except Exception as exc:
            raise RuntimeError(
                f"删除 Qdrant 集合失败：{collection_name}（{exc}）"
            ) from exc
        exists = False

    if exists:
        try:
            info = client.get_collection(collection_name)
        except Exception as exc:
            raise RuntimeError(
                f"读取 Qdrant 集合信息失败：{collection_name}（{exc}）"
            ) from exc
        _validate_collection_config(info, collection_name)
        # payload index 初始化
        _ensure_payload_indexes(
            client=client,
            collection_name=collection_name,
            info=info,
        )
        return collection_name

    # 集合不存在时按统一维度和 Cosine 距离创建，并立即回读校验配置。
    vectors_config = models.VectorParams(
        size=VECTOR_SIZE,
        distance=DISTANCE,
    )
    try:
        client.create_collection(
            collection_name=collection_name,
            vectors_config=vectors_config,
        )
        # 创建后立即校验一次，确保服务端实际配置与预期一致。
        info = client.get_collection(collection_name)
    except Exception as exc:
        raise RuntimeError(
            f"创建 Qdrant 集合失败：{collection_name}（{exc}）"
        ) from exc

    _validate_collection_config(info, collection_name)
    # payload index 初始化
    _ensure_payload_indexes(
        client=client,
        collection_name=collection_name,
        info=info,
    )
    return collection_name
