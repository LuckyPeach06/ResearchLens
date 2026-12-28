"""dense 向量检索：对用户问题做 embedding，在 Qdrant 中查询最相关的 chunk。

处理链路：
    query
      -> 校验参数
      -> embed_text(query) 生成 1024 维查询向量
      -> Qdrant query_points（可选 code 过滤）
      -> 返回与 BM25 / hybrid / rerank 对齐的 child chunk 结果

说明：
    - 本模块只做 child 粒度的 dense 检索，不做父子回填；
    - 返回结果里的 index_text 会继续传给 hybrid / rerank，用于保持
      公司名、股票代码、年份和章节标题等 Chunk Header 信息一致。
"""

from __future__ import annotations

from qdrant_client.http import models

from app.common.validation import (
    validate_non_empty_str,
    validate_positive_int,
    validate_stock_code,
)
from app.rag.embedding import embed_text
from app.rag.vector_store import ensure_collection, get_qdrant_client


def dense_retrieve(
    query: str,
    top_k: int = 5,
    code: str | None = None,
    year: int | None = None,
) -> list[dict]:
    """使用稠密向量检索与问题最相关的 child chunk。

    参数：
        query: 用户问题，必须是非空字符串。
        top_k: 返回结果数量，默认 5，必须是正整数。
        code: 可选股票代码，6 位数字；传入后只在该公司范围内检索。
        year: 可选年报年份，正整数；传入后只检索该年度年报片段。

    返回：
        list[dict]，按相似度分数从高到低排列。每项包含：
        score、doc_id、code、company_name、report_year、page、section、
        section_index、parent_id、chunk_index、text、index_text。

    异常：
        ValueError: query 为空、top_k 不是正整数、year 不是正整数，
            或 code 不是 6 位数字字符串。
        RuntimeError: embedding 请求失败或 Qdrant 查询失败。

    说明：
        当前返回命中的 child chunk，不做父子回填。
        code/year 过滤在 Qdrant 查询阶段下推，返回的 top_k 是过滤范围内的结果。
    """
    # 1. 参数校验：在调用外部服务前先拦截非法输入。
    query = validate_non_empty_str(query, "query")
    top_k = validate_positive_int(top_k, "top_k")
    if code is not None:
        code = validate_stock_code(code)
    if year is not None:
        year = validate_positive_int(year, "year")

    # 2. 按 code/year 构造 Qdrant 过滤条件。
    #    Qdrant 需要 code 的 keyword 索引和 report_year 的 integer 索引；
    #    两者同时传入时为 AND 关系，都未传时 query_filter=None。
    must_conditions: list[models.FieldCondition] = []
    # code/year 过滤下推到 Qdrant，返回的 top_k 是过滤范围内的前 N 条。
    if code is not None:
        must_conditions.append(
            models.FieldCondition(
                key="code",
                match=models.MatchValue(value=code),
            )
        )
    if year is not None:
        must_conditions.append(
            models.FieldCondition(
                key="report_year",
                match=models.MatchValue(value=year),
            )
        )
    query_filter = models.Filter(must=must_conditions) if must_conditions else None

    # 3. 先把问题转成向量，单独捕获 embedding 异常，方便区分失败环节。
    try:
        vector = embed_text(query)
    except Exception as exc:
        raise RuntimeError(f"embedding 请求失败：{exc}") from exc

    # 4. 查询 Qdrant；with_payload=True 用于带回页码、正文和 index_text。
    try:
        client = get_qdrant_client()
        collection_name = ensure_collection()
        response = client.query_points(
            collection_name=collection_name,
            query=vector,
            query_filter=query_filter,
            limit=top_k,
            with_payload=True,
        )
    except Exception as exc:
        raise RuntimeError(f"Qdrant 请求失败：{exc}") from exc

    # 5. 把 Qdrant point 映射成检索模块统一的结果结构。
    #    payload 缺字段时返回 None，保持与 BM25 / hybrid 输出字段一致。
    # 字段结构与 BM25/hybrid 对齐，便于上层融合、重排和引用校验复用。
    results = []
    for item in response.points:
        payload = item.payload or {}
        results.append(
            {
                "score": item.score,
                "doc_id": payload.get("doc_id"),
                "code": payload.get("code"),
                "company_name": payload.get("company_name"),
                "report_year": payload.get("report_year"),
                "page": payload.get("page"),
                "section": payload.get("section"),
                "section_index": payload.get("section_index"),
                "parent_id": payload.get("parent_id"),
                "text": payload.get("text"),
                "index_text": payload.get("index_text"),
                "chunk_index": payload.get("chunk_index"),
            }
        )

    return results
