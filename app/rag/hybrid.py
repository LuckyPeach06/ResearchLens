"""RRF（Reciprocal Rank Fusion）混合检索。

处理链路：
    dense_retrieve() -> Top candidate_k 候选（语义召回）
    bm25_retrieve()  -> Top candidate_k 候选（关键词召回）
        -> rrf_fuse() 倒数排名融合
        -> 返回 Top top_k 混合结果

RRF 只使用名次，不直接比较 dense 的余弦分数和 BM25 分数：

    RRF_score(d) =
        dense_weight / (k + dense_rank(d))
      + bm25_weight  / (k + bm25_rank(d))
"""

from __future__ import annotations

from app.common.validation import (
    validate_non_empty_str,
    validate_positive_int,
)
from app.rag.bm25 import BM25Index, bm25_retrieve
from app.rag.retriever import dense_retrieve

# RRF 平滑常数默认值；名次越靠前、k 越大，排名之间的分数差越小。
DEFAULT_RRF_K = 60


def _chunk_key(item: dict) -> tuple[str, int]:
    """用 doc_id + chunk_index 唯一标识一个 chunk。

    参数：
        item: dense 或 BM25 返回的单条结果。

    返回：
        (doc_id 字符串, chunk_index 整数)。

    异常：
        ValueError: item 不是字典，或缺少 doc_id / chunk_index。
    """
    if not isinstance(item, dict):
        raise ValueError("检索结果项必须是字典")
    if "doc_id" not in item or "chunk_index" not in item:
        raise ValueError("检索结果项缺少 doc_id 或 chunk_index")
    return (str(item["doc_id"]), int(item["chunk_index"]))


def _validate_rrf_options(
    k: float,
    dense_weight: float,
    bm25_weight: float,
    top_k: int | None,
) -> None:
    """校验 RRF 融合参数。

    参数：
        k: RRF 平滑常数，必须大于 0。
        dense_weight: dense 路权重，必须非负。
        bm25_weight: BM25 路权重，必须非负，且不能与 dense_weight 同时为 0。
        top_k: 最终返回数量；None 表示不截断，否则必须是正整数。

    异常：
        ValueError: 任一参数不合法。
    """
    if not isinstance(k, (int, float)) or isinstance(k, bool) or k <= 0:
        raise ValueError("k 必须大于 0")

    for name, value in (
        ("dense_weight", dense_weight),
        ("bm25_weight", bm25_weight),
    ):
        if (
            not isinstance(value, (int, float))
            or isinstance(value, bool)
            or value < 0
        ):
            raise ValueError(f"{name} 必须是非负数字")

    if dense_weight == 0 and bm25_weight == 0:
        raise ValueError("dense_weight 和 bm25_weight 不能同时为 0")

    if top_k is not None:
        validate_positive_int(top_k, "top_k")


def rrf_fuse(
    dense_results: list[dict],
    bm25_results: list[dict],
    *,
    k: float = DEFAULT_RRF_K,
    dense_weight: float = 1.0,
    bm25_weight: float = 1.0,
    top_k: int | None = None,
) -> list[dict]:
    """用 Reciprocal Rank Fusion 融合 dense 和 BM25 两路结果。

    参数：
        dense_results: dense 检索结果列表，按相关度从高到低。
        bm25_results: BM25 检索结果列表，按相关度从高到低。
        k: RRF 平滑常数，默认 60。
        dense_weight: dense 路权重，默认 1.0。
        bm25_weight: BM25 路权重，默认 1.0。
        top_k: 融合后最多返回多少条；None 表示返回全部。

    返回：
        list[dict]，按 RRF 融合分数从高到低排列。每项包含：
        score、doc_id、code、page、section、section_index、
        parent_id、chunk_index、text、index_text、dense_rank、bm25_rank、
        dense_score、bm25_score。

    异常：
        ValueError: 输入不是列表、结果项缺少关键字段，
            或 k / 权重 / top_k 参数不合法。

    说明：
        - 同一 chunk 用 (doc_id, chunk_index) 去重；
        - 某一路没有召回该 chunk 时，该路贡献为 0；
        - 同一路中同一个 chunk 重复出现时只取第一次出现的名次。
    """
    if not isinstance(dense_results, list) or not isinstance(bm25_results, list):
        raise ValueError("dense_results 和 bm25_results 必须是列表")

    _validate_rrf_options(k, dense_weight, bm25_weight, top_k)

    # 记录每一路中 chunk 的第一次名次和原始分数；重复出现只取首次名次。
    dense_rank_map: dict[tuple[str, int], int] = {}
    dense_score_map: dict[tuple[str, int], object] = {}
    for rank, item in enumerate(dense_results, start=1):
        key = _chunk_key(item)
        if key not in dense_rank_map:
            dense_rank_map[key] = rank
            dense_score_map[key] = item.get("score")

    bm25_rank_map: dict[tuple[str, int], int] = {}
    bm25_score_map: dict[tuple[str, int], object] = {}
    for rank, item in enumerate(bm25_results, start=1):
        key = _chunk_key(item)
        if key not in bm25_rank_map:
            bm25_rank_map[key] = rank
            bm25_score_map[key] = item.get("score")

    # 合并两路结果中的 chunk 元数据；同一 chunk 只保留一份。
    merge_results: dict[tuple[str, int], dict] = {}
    for item in dense_results:
        key = _chunk_key(item)
        if key not in merge_results:
            merge_results[key] = dict(item)

    for item in bm25_results:
        key = _chunk_key(item)
        if key not in merge_results:
            merge_results[key] = dict(item)

    result_list: list[dict] = []
    for key, item in merge_results.items():
        dense_rank = dense_rank_map.get(key)
        bm25_rank = bm25_rank_map.get(key)

        # 某一路未召回该 chunk 时该路贡献为 0；只按名次融合，不混用两路原始分数。
        rrf_score = 0.0
        if dense_rank is not None:
            rrf_score += dense_weight / (k + dense_rank)
        if bm25_rank is not None:
            rrf_score += bm25_weight / (k + bm25_rank)

        result_list.append(
            {
                "doc_id": item.get("doc_id"),
                "code": item.get("code"),
                "company_name": item.get("company_name"),
                "report_year": item.get("report_year"),
                "page": item.get("page"),
                "section": item.get("section"),
                "section_index": item.get("section_index"),
                "parent_id": item.get("parent_id"),
                "chunk_index": item.get("chunk_index"),
                "text": item.get("text"),
                "index_text": item.get("index_text"),
                "dense_rank": dense_rank,
                "bm25_rank": bm25_rank,
                "dense_score": dense_score_map.get(key),
                "bm25_score": bm25_score_map.get(key),
                "score": rrf_score,
            }
        )

    # 排序、截断和返回必须在循环结束后执行。
    result_list.sort(key=lambda item: item["score"], reverse=True)
    if top_k is not None:
        result_list = result_list[:top_k]

    return result_list


def hybrid_retrieve(
    query: str,
    top_k: int = 5,
    candidate_k: int = 20,
    dense_weight: float = 1.0,
    bm25_weight: float = 1.0,
    code: str | None = None,
    bm25_index: BM25Index | None = None,
    k: float = DEFAULT_RRF_K,
    year: int | None = None,
) -> list[dict]:
    """先用 dense 和 BM25 各召回一批候选，再用 RRF 融合返回 Top-K。

    参数：
        query: 用户问题，必须是非空字符串。
        top_k: 融合后最终返回的结果数量，默认 5。
        candidate_k: dense 和 BM25 各自召回的候选数量，默认 20。
        dense_weight: dense 路 RRF 权重，默认 1.0。
        bm25_weight: BM25 路 RRF 权重，默认 1.0。
        code: 可选股票代码，6 位数字；传入后两路都只在该公司内检索。
        year: 可选年报年份，正整数；传入后两路都只在该年度年报内检索。
        bm25_index: 可选，已构建的 BM25Index；为 None 时由 bm25_retrieve 加载。
        k: RRF 平滑常数，默认 60。

    返回：
        list[dict]，融合后的 Top-K 结果，字段见 rrf_fuse()。

    异常：
        ValueError: query、top_k、candidate_k、year 或 RRF 参数非法。
        RuntimeError: dense / BM25 检索失败。
    """
    query = validate_non_empty_str(query, "query")
    top_k = validate_positive_int(top_k, "top_k")
    candidate_k = validate_positive_int(candidate_k, "candidate_k")
    if year is not None:
        year = validate_positive_int(year, "year")
    _validate_rrf_options(k, dense_weight, bm25_weight, top_k)

    # 两路各自独立召回 candidate_k 条，再由 RRF 统一截断到 top_k。
    dense_results = dense_retrieve(
        query=query,
        top_k=candidate_k,
        code=code,
        year=year,
    )
    bm25_results = bm25_retrieve(
        query=query,
        top_k=candidate_k,
        code=code,
        year=year,
        index=bm25_index,
    )

    return rrf_fuse(
        dense_results=dense_results,
        bm25_results=bm25_results,
        k=k,
        dense_weight=dense_weight,
        bm25_weight=bm25_weight,
        top_k=top_k,
    )
