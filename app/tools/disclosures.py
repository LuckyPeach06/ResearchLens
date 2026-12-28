"""公告/年报原文检索工具。

本模块是 Agent 工具层的原文证据检索入口：给定用户问题和可选的股票代码、
年报年度，调用现有 RAG 检索链路（dense + BM25 -> RRF -> Rerank），返回
带页码、章节和原文的公告/年报片段，供 Agent 组织答案和生成引用。

设计说明
--------
1. 只做工具层参数校验和结果整理，不重复实现检索算法；
2. ``code`` / ``year`` 过滤在 RAG 召回层下推（dense 使用 Qdrant filter，
   BM25 在排序前过滤），本模块不做后置过滤或 Chunk Header 解析；
3. 每条结果保留 ``doc_id / page / section / report_year`` 等引用定位字段；
4. 对外返回清理后的片段结构，不返回 ``index_text`` 和内部排名字段；
5. 该工具依赖现有 DashScope Embedding/Rerank 与 Qdrant 服务，不访问
   DuckDB，不写数据库或向量库。
"""

from __future__ import annotations

from typing import Any

from app.common.validation import (
    validate_non_empty_str,
    validate_positive_int,
    validate_stock_code,
)
from app.common.values import to_float_or_none
from app.rag.reranker import rerank_retrieve as _rerank_retrieve
from app.tools.guard import tool_guard


# 混合检索阶段的候选数量默认值。
DEFAULT_CANDIDATE_K = 20

# 单次检索返回的片段数量上限，控制 Rerank 调用和返回上下文长度。
MAX_TOP_K = 20

__all__ = [
    "DEFAULT_CANDIDATE_K",
    "MAX_TOP_K",
    "search_disclosures",
]


def _format_result(item: dict[str, Any]) -> dict[str, Any]:
    """把 RAG 内部检索结果整理为对外稳定的公告片段结构。

    参数
    ----
    item:
        ``rerank_retrieve`` 返回的单条结果，包含候选元数据和重排分数。

    返回
    ----
    dict[str, Any]
        对外返回的片段字典，字段固定为：
        doc_id / code / company_name / report_year / page / section /
        section_index / chunk_index / text / score / rrf_score。

        说明：
        - ``score`` 是最终 Rerank 分数（``rerank_score``）；
        - ``rrf_score`` 是混合检索阶段 RRF 分数（原 ``score``）；
        - ``index_text``、``dense_rank``、``bm25_rank``、``original_rank``
          等内部字段不透出；
        - 数值字段保持 Python 原生类型，可直接 ``json.dumps``。
    """
    return {
        "doc_id": item.get("doc_id"),
        "code": item.get("code"),
        "company_name": item.get("company_name"),
        "report_year": item.get("report_year"),
        "page": item.get("page"),
        "section": item.get("section"),
        "section_index": item.get("section_index"),
        "chunk_index": item.get("chunk_index"),
        "text": item.get("text"),
        "score": to_float_or_none(item.get("rerank_score")),
        "rrf_score": to_float_or_none(item.get("score")),
    }


# 统一工具守卫：参数绑定校验、90 秒超时兜底（包含外部检索服务与 BM25 冷启动）、异常归一和调用审计。
@tool_guard(timeout_seconds=90.0)
def search_disclosures(
    query: str,
    code: str | None = None,
    year: int | None = None,
    top_k: int = 5,
) -> list[dict[str, Any]]:
    """检索公告/年报原文片段，返回带页码的引用信息。

    参数
    ----
    query:
        用户问题或检索关键词，必须是非空字符串。
    code:
        可选股票代码，6 位数字字符串；传入后只检索该公司的公告/年报。
        允许首尾空白，内部会规范化为标准 6 位代码。
    year:
        可选年报年份，正整数；传入后只检索该年度年报。当前语料覆盖
        2020~2025 年报，其他年份会返回空列表。
    top_k:
        最终返回片段数量，默认 5，必须是 1 到 ``MAX_TOP_K`` 的正整数。

    返回
    ----
    list[dict[str, Any]]
        按最终重排分数从高到低排列的片段列表，最多 ``top_k`` 条；
        每条包含：

        - ``doc_id``：公告/年报 ID，用于引用定位；
        - ``code``：股票代码；
        - ``company_name``：公司简称；
        - ``report_year``：年报所属年度；
        - ``page``：PDF 页码，用于生成页码引用；
        - ``section``：章节标题；
        - ``section_index``：章节编号；
        - ``chunk_index``：文档内 chunk 编号；
        - ``text``：公告原文片段；
        - ``score``：最终 Rerank 分数；
        - ``rrf_score``：混合检索 RRF 分数。

        没有检索到候选时返回空列表，不抛异常。

    异常
    ----
    ValueError
        ``query``、``code``、``year`` 或 ``top_k`` 不合法。
    RuntimeError
        Embedding / Qdrant / Rerank 等外部服务调用失败，或相关配置缺失。

    说明
    ----
    - 内部调用 ``rerank_retrieve()``，完成混合检索和 Rerank 重排；
    - ``code`` / ``year`` 的过滤在 RAG 召回层生效，不在工具层做后置过滤；
    - 该工具不修改 Qdrant、DuckDB 或本地数据文件。
    """
    # 1. 先完成全部参数校验，非法输入不触发外部服务调用。
    #    code/year 会交给 rerank_retrieve 下推到 Qdrant/BM25 召回阶段。
    normalized_query = validate_non_empty_str(query, "query")
    normalized_code = validate_stock_code(code) if code is not None else None
    normalized_year = (
        validate_positive_int(year, "year") if year is not None else None
    )
    normalized_top_k = validate_positive_int(
        top_k,
        "top_k",
        max_value=MAX_TOP_K,
    )

    # 2. 混合检索候选数至少覆盖最终需要的片段数。
    candidate_k = max(DEFAULT_CANDIDATE_K, normalized_top_k)

    # 3. 调用 RAG 完整检索链路；code/year 在召回层下推过滤。
    results = _rerank_retrieve(
        query=normalized_query,
        top_k=normalized_top_k,
        candidate_k=candidate_k,
        code=normalized_code,
        year=normalized_year,
    )
    # 统一清洗为对外稳定字段，隐藏 index_text/dense_rank 等内部实现细节。
    return [_format_result(item) for item in results]
