"""Retrieve 节点：调用混合检索获取公告/年报原文证据。

节点负责把用户问题接入工具层的 ``search_disclosures``（内部完成
dense + BM25 召回、RRF 融合与 Rerank 重排），并把结果整理为下游节点
可消费的状态字段：

1. 读取 ``question``、``code`` / ``codes`` 与 ``time_scope``；
2. 仅在 ``time_scope.years`` 为单一明确年份时，将该年份下推为检索过滤条件；
3. 多公司问题（``codes`` 含多个代码）时按公司循环调用检索并按片段去重合并；
   单公司或无 ``codes`` 时维持原有单次检索；
4. 检索非空时，``docs`` 保留工具返回的片段（过滤 Rerank 分数低于
   ``MIN_RERANK_SCORE`` 的低相关片段），``citations`` 按 ``(doc_id, page)``
   去重并保留首次出现顺序，只保留引用定位字段；
5. 问题缺失/空白、检索为空或全部片段低于相关性阈值时，不伪造占位文档，
   而是返回空的 ``docs / citations`` 并在 ``notices`` 中写入提示。

本节点只返回增量状态，不修改传入的 state，也不执行工具调用以外的
数据处理；工具层抛出的异常原样向上传递，由后续重试/降级机制处理。
"""

from __future__ import annotations

from typing import Any

from app.agent.state import ResearchState, TimeScope
from app.tools.disclosures import search_disclosures


# 单次检索返回的片段数量，与 search_disclosures 的默认值保持一致。
DEFAULT_TOP_K = 5

# 最终 Rerank 分数最低阈值：低于该分数的片段视为低相关并丢弃，避免
# 无意义输入（乱码/寒暄等）也拿到 top-k 片段并生成假参考文献。
# 正常投研问题实测分数在 0.16 以上，乱码类问题低于 0.05。
MIN_RERANK_SCORE = 0.10

# 问题缺失、非字符串或全空白时的提示文案。
MISSING_QUESTION_NOTICE = "缺少有效的用户问题，未执行公告/年报检索。"

# 检索结果为空时的提示文案，供 compose 告知用户信息不足。
EMPTY_RESULTS_NOTICE = (
    "未检索到与该问题相关的公告/年报原文，请基于结构化财务数据回答，"
    "或向用户说明信息不足。"
)

__all__ = [
    "DEFAULT_TOP_K",
    "EMPTY_RESULTS_NOTICE",
    "MIN_RERANK_SCORE",
    "MISSING_QUESTION_NOTICE",
    "retrieve",
]


def _resolve_year(time_scope: TimeScope | None) -> int | None:
    """从统一时间范围上下文解析公告检索年份。

    参数
    ----
    time_scope:
        工作流统一的时间范围上下文；可能缺失或为 None。仅当 ``years``
        是长度为 1 的整数列表时返回该年份。

    返回
    ----
    int | None
        单一明确年份；``time_scope`` 缺失、``years`` 为空/多个或类型
        不合法时返回 None，表示不按年份过滤检索。

    说明
    ----
    多年度（例如“近 N 年”）检索需要按年份分批召回或扩展检索接口，
    当前不做展开，统一回退为不按年份过滤。
    """
    if not isinstance(time_scope, dict):
        return None
    years = time_scope.get("years")
    if not isinstance(years, list) or len(years) != 1:
        return None
    year = years[0]
    if isinstance(year, bool) or not isinstance(year, int):
        return None
    return year


def _build_citations(docs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """从检索片段派生去重后的引用定位列表。

    参数
    ----
    docs:
        ``search_disclosures`` 返回的片段列表，每条包含 doc_id、code、
        company_name、report_year、page、text 等字段。

    返回
    ----
    list[dict[str, Any]]
        按 ``(doc_id, page)`` 去重并保留首次出现顺序的引用列表；每条只
        包含 ``doc_id / code / company_name / report_year / page`` 五个
        引用定位字段，不包含 text、score、section 等片段级内容。

    说明
    ----
    - 引用是“页级”定位信息：同一页的多个 chunk（可能分属不同章节、
      文本和分数各不相同）只保留首次出现的那一条引用；
    - 下游 compose 按本列表顺序生成引用编号（下标 + 1），因此必须保持
      首次出现顺序稳定；编号本身不写入状态。
    """
    seen: set[tuple[Any, Any]] = set()
    citations: list[dict[str, Any]] = []
    for doc in docs:
        key = (doc.get("doc_id"), doc.get("page"))
        if key in seen:
            continue
        seen.add(key)
        citations.append(
            {
                "doc_id": doc.get("doc_id"),
                "code": doc.get("code"),
                "company_name": doc.get("company_name"),
                "report_year": doc.get("report_year"),
                "page": doc.get("page"),
            }
        )
    return citations


def _normalize_state_codes(state: ResearchState) -> list[str]:
    """从状态读取并规范化多公司代码列表。

    参数
    ----
    state:
        LangGraph 共享状态；读取可选字段 ``codes``。

    返回
    ----
    list[str]
        去除首尾空白、去空值、按首次出现去重后的代码列表；字段缺失或
        非列表/元组时返回空列表。
    """
    raw_codes = state.get("codes")
    if not isinstance(raw_codes, (list, tuple)):
        return []

    codes: list[str] = []
    for item in raw_codes:
        if not isinstance(item, str):
            continue
        code = item.strip()
        if code and code not in codes:
            codes.append(code)
    return codes


def _merge_multi_code_results(
    results: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """按片段身份去重合并多公司检索结果，保持原有顺序。

    参数
    ----
    results:
        按公司循环调用检索后顺序拼接得到的片段列表。

    返回
    ----
    list[dict[str, Any]]
        按 ``(code, doc_id, page, chunk_index, text)`` 去重后的片段列表；
        非字典元素被忽略。合并后再交给 ``_build_citations`` 按页去重。

    说明
    ----
    多公司问题中不同公司返回的文档 doc_id 通常不同；按完整身份键去重
    只移除重复片段，不会把同页不同 chunk 的片段误合并。
    """
    merged: list[dict[str, Any]] = []
    seen: set[tuple[Any, Any, Any, Any, Any]] = set()
    for doc in results:
        if not isinstance(doc, dict):
            continue
        key = (
            doc.get("code"),
            doc.get("doc_id"),
            doc.get("page"),
            doc.get("chunk_index"),
            doc.get("text"),
        )
        if key in seen:
            continue
        seen.add(key)
        merged.append(doc)
    return merged


def _filter_relevant_results(
    results: list[dict[str, Any]],
    min_score: float = MIN_RERANK_SCORE,
) -> list[dict[str, Any]]:
    """过滤 Rerank 分数低于阈值的片段。

    参数
    ----
    results:
        ``search_disclosures`` 返回的片段列表。
    min_score:
        最低 Rerank 分数阈值；缺失或非数值的 score 无法判断相关性时保留
        （兼容旧数据与测试桩）。

    返回
    ----
    list[dict[str, Any]]
        保留分数 >= 阈值的片段，顺序不变。
    """
    filtered: list[dict[str, Any]] = []
    for item in results:
        if not isinstance(item, dict):
            continue
        score = item.get("score")
        if isinstance(score, bool) or not isinstance(score, (int, float)):
            filtered.append(item)
            continue
        if float(score) >= min_score:
            filtered.append(item)
    return filtered


def retrieve(state: ResearchState) -> dict[str, Any]:
    """执行公告/年报混合检索并写入 docs、citations 或提示。

    参数
    ----
    state:
        LangGraph 共享状态。读取 ``question``（必填，非空字符串）、
        ``code``（可选单公司代码）、``codes``（可选多公司代码列表）和
        ``time_scope``（可选时间范围上下文）。

    返回
    ----
    dict[str, Any]
        增量状态字典，可能为以下三种之一：

        - 检索成功：
          ``{"docs": [...], "citations": [...]}``；
        - 问题缺失/非字符串/空白：
          ``{"docs": [], "citations": [], "notices": [MISSING_QUESTION_NOTICE]}``；
        - 检索为空：
          ``{"docs": [], "citations": [], "notices": [EMPTY_RESULTS_NOTICE]}``。

    异常
    ----
    ValueError
        透传自 ``search_disclosures`` 的参数校验失败（如 code 非法）。
    RuntimeError
        透传自 ``search_disclosures`` 的外部检索服务调用失败或配置缺失。

    说明
    ----
    - 不修改传入的 state，只返回需要合并的增量字段；
    - 问题无效时不调用检索工具，直接返回提示；
    - 多公司（``codes`` 去重后长度 > 1）时按公司顺序循环调用
      ``search_disclosures``，每家公司透传相同 query / year / top_k 和各自
      ``code``，再按片段身份去重合并；单公司或无多公司列表时维持原单次
      检索逻辑；
    - 部分公司检索为空不伪造占位文档；全部为空时返回空列表与提示；
    - ``docs`` 保留工具返回片段字段；``citations`` 只保留定位字段，
      按 ``(doc_id, page)`` 去重并保留首次出现顺序；
    - 检索为空时不写入占位文档，避免污染后续引用校验。
    """
    # 1. 校验问题文本：缺失或空白时不触发外部检索，直接写入提示。
    raw_question = state.get("question")
    if not isinstance(raw_question, str) or not raw_question.strip():
        return {
            "docs": [],
            "citations": [],
            "notices": [MISSING_QUESTION_NOTICE],
        }
    query = raw_question.strip()

    # 2. 读取可选的股票代码和单一年份过滤条件。
    codes = _normalize_state_codes(state)
    code = state.get("code")
    year = _resolve_year(state.get("time_scope"))

    # 3. 调用工具层混合检索；参数非法或外部服务失败时异常向上传递。
    if len(codes) > 1:
        combined: list[dict[str, Any]] = []
        for case_code in codes:
            case_results = search_disclosures(
                query=query,
                code=case_code,
                year=year,
                top_k=DEFAULT_TOP_K,
            )
            if isinstance(case_results, (list, tuple)):
                combined.extend(
                    item for item in case_results if isinstance(item, dict)
                )
        results = _merge_multi_code_results(combined)
    else:
        results = search_disclosures(
            query=query,
            code=code,
            year=year,
            top_k=DEFAULT_TOP_K,
        )

    # 4. 过滤低相关片段；检索为空或全部低于阈值：返回空列表和提示，
    #    不写入伪造文档，避免无意义问题生成假参考文献。
    results = _filter_relevant_results(results)
    if not results:
        return {
            "docs": [],
            "citations": [],
            "notices": [EMPTY_RESULTS_NOTICE],
        }

    # 5. 检索成功：docs 保留过滤后的片段，citations 去重后只保留引用定位字段。
    return {
        "docs": results,
        "citations": _build_citations(results),
    }
