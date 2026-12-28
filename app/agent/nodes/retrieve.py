"""Retrieve 节点：调用混合检索获取公告/年报原文证据。

节点负责把用户问题接入工具层的 ``search_disclosures``（内部完成
dense + BM25 召回、RRF 融合与 Rerank 重排），并把结果整理为下游节点
可消费的状态字段：

1. 读取 ``question``、``code`` / ``codes`` 与 ``time_scope``；
2. 启用查询改写时，先调用 ``app.rag.query_transform.rewrite_query`` 把
   口语化、指代、简称与复合问题改写为主查询与可选子查询；清晰问题原样
   检索，不改变原有查询；
3. 仅在 ``time_scope.years`` 为单一明确年份时，将该年份下推为检索过滤条件；
   ``time_scope.years`` 为多个年份时进入最小多年度检索：按年份升序逐年调用
   ``search_disclosures``（每年 ``MULTI_YEAR_TOP_K`` 条），过滤低分片段后
   按年份保序保留至少一条/年，总上限 ``MAX_MULTI_YEAR_DOCS`` 条；
4. 单公司问题先执行主查询，再按顺序执行子查询（子查询失败只记告警并
   降级），多路结果按先出现优先去重并截断；多公司问题（``codes`` 含多个
   代码）仍按公司循环调用检索，但只使用主查询，避免调用数膨胀；多年度
   场景同样只使用主查询，不展开子查询；多公司 × 多年份总调用数硬上限
   ``MAX_MULTI_YEAR_CALLS`` 次，超过时写截断提示；
5. 检索非空时，``docs`` 保留片段（过滤 Rerank 分数低于
   ``MIN_RERANK_SCORE`` 的低相关片段），``citations`` 按 ``(doc_id, page)``
   去重并保留首次出现顺序，只保留引用定位字段；
6. 问题缺失/空白、检索为空或全部片段低于相关性阈值时，不伪造占位文档，
   而是返回空的 ``docs / citations`` 并在 ``notices`` 中写入提示；多年度
   检索中某年无结果时写明年份提示，不得为该年份虚构引用；触发
   改写时同时写入 ``query_rewrite`` 元信息，LLM 改写产生 usage 时附加
   ``usage`` 增量。

本节点只返回增量状态，不修改传入的 state；主查询的工具异常原样向上传递，
由后续重试/降级机制处理。
"""

from __future__ import annotations

import logging
from typing import Any

from app.agent.state import ResearchState, TimeScope
from app.config import settings
from app.rag.query_transform import (
    DEFAULT_MAX_MERGED_DOCS,
    QueryRewrite,
    merge_query_results,
    rewrite_query,
)
from app.tools.disclosures import search_disclosures


logger = logging.getLogger(__name__)

# 单次检索返回的片段数量，与 search_disclosures 的默认值保持一致。
DEFAULT_TOP_K = 5

# 子查询单次返回的片段数量：子查询只用于补充召回，数量少于主查询。
SUB_QUERY_TOP_K = 3

# 主查询与子查询合并后的片段数量上限，避免上下文过长。
MAX_MERGED_DOCS = DEFAULT_MAX_MERGED_DOCS

# 最终 Rerank 分数最低阈值：低于该分数的片段视为低相关并丢弃，避免
# 无意义输入（乱码/寒暄等）也拿到 top-k 片段并生成假参考文献。
# 正常投研问题实测分数在 0.16 以上，乱码类问题低于 0.05。
MIN_RERANK_SCORE = 0.10

# 多年度检索参数：每年召回 Top3（比单年 Top5 窄，但比原来的 Top2 多留
# 一条备选，避免正确页排第 3 时完全进不了候选池），最终最多保留 8 条，
# 多公司 × 多年份总调用次数硬上限 12 次，避免上下文与费用膨胀；
# 每年保底 1 条后的剩余名额按 rerank 分数从高到低全局选择。
MULTI_YEAR_TOP_K = 3
MAX_MULTI_YEAR_DOCS = 8
MAX_MULTI_YEAR_CALLS = 12

# 多年度检索中某些年份为空时的提示模板；{years} 为年份顿号列表。
MULTI_YEAR_EMPTY_NOTICE_TEMPLATE = (
    "未检索到以下年份的公告/年报原文：{years}，请勿为这些年份虚构引用。"
)

# 多公司 × 多年份调用次数达到上限时的提示。
MULTI_YEAR_TRUNCATED_NOTICE = (
    "多公司多年份检索调用次数达到上限，部分公司或年份未完成检索。"
)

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
    "MAX_MERGED_DOCS",
    "MAX_MULTI_YEAR_CALLS",
    "MAX_MULTI_YEAR_DOCS",
    "MIN_RERANK_SCORE",
    "MISSING_QUESTION_NOTICE",
    "MULTI_YEAR_EMPTY_NOTICE_TEMPLATE",
    "MULTI_YEAR_TOP_K",
    "MULTI_YEAR_TRUNCATED_NOTICE",
    "SUB_QUERY_TOP_K",
    "retrieve",
]


def _resolve_year(time_scope: TimeScope | None) -> int | None:
    """从统一时间范围上下文解析单一公告检索年份。

    参数
    ----
    time_scope:
        工作流统一的时间范围上下文；可能缺失或为 None。仅当 ``years``
        是长度为 1 的整数列表时返回该年份。

    返回
    ----
    int | None
        单一明确年份；``time_scope`` 缺失、``years`` 为空/多个或类型
        不合法时返回 None，表示不按单一年份过滤检索。

    说明
    ----
    多个年份由 ``_resolve_years`` 解析并进入多年度检索分支，本函数保持
    原有单年语义以兼容现有调用方。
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


def _resolve_years(time_scope: TimeScope | None) -> list[int]:
    """从统一时间范围上下文解析年份列表。

    参数
    ----
    time_scope:
        工作流统一的时间范围上下文；读取 ``years`` 列表。

    返回
    ----
    list[int]
        去重并升序排列的有效整数年份；``time_scope`` 缺失、``years`` 不是
        列表、为空，或包含非整数/布尔值元素时返回空列表。返回长度为 1
        时按单年逻辑处理，长度 >= 2 时进入多年度检索分支。
    """
    if not isinstance(time_scope, dict):
        return []
    years = time_scope.get("years")
    if not isinstance(years, list) or not years:
        return []
    normalized: set[int] = set()
    for year in years:
        if isinstance(year, bool) or not isinstance(year, int):
            return []
        normalized.add(year)
    return sorted(normalized)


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


def _identity_rewrite(query: str) -> QueryRewrite:
    """构造不改写的恒等改写结果。

    参数
    ----
    query:
        已去除首尾空白的问题文本。

    返回
    ----
    QueryRewrite
        主查询等于原问题、无子查询、无规则命中的恒等结果；用于查询改写
        被关闭时保持旧检索行为。
    """
    return QueryRewrite(original=query, rewritten=query)


def _rewrite_for_state(
    query: str,
    *,
    code: object,
    codes: list[str],
    year: int | None,
) -> QueryRewrite:
    """按当前配置与状态上下文执行查询改写。

    参数
    ----
    query:
        已去除首尾空白的问题文本。
    code:
        状态中的单公司代码；可能缺失、非字符串或带空白。
    codes:
        规范化后的多公司代码列表。
    year:
        从 ``time_scope`` 解析出的单一年份；可能为 None。

    返回
    ----
    QueryRewrite
        - ``settings.query_transform_enabled`` 为 False 时返回恒等结果；
        - 否则调用 ``rewrite_query``，单公司时传入可用代码，多公司时传入
          完整代码列表与年份，是否启用 LLM 取
          ``settings.query_transform_llm_enabled``。
    """
    if not settings.query_transform_enabled:
        return _identity_rewrite(query)

    # 多公司场景以 codes 为唯一上下文来源，避免状态里遗留的单公司 code
    # 把其他公司补进查询；单公司场景优先使用已规范化的 codes[0]。
    if len(codes) > 1:
        transform_code: str | None = None
        transform_codes: tuple[str, ...] = tuple(codes)
    elif len(codes) == 1:
        transform_code = codes[0]
        transform_codes = (codes[0],)
    else:
        transform_code = (
            code.strip()
            if isinstance(code, str) and code.strip()
            else None
        )
        transform_codes = ()
    return rewrite_query(
        query,
        code=transform_code,
        codes=transform_codes,
        year=year,
        use_llm=bool(settings.query_transform_llm_enabled),
    )


def _is_noop_rewrite(rewrite: QueryRewrite) -> bool:
    """判断改写结果是否等同于未改写。

    参数
    ----
    rewrite:
        查询改写结果。

    返回
    ----
    bool
        没有命中规则、没有子查询、未使用 LLM 且主查询与原文一致时返回
        True；此时不写入 ``query_rewrite`` 元信息，保持旧状态结构不变。
    """
    return (
        not rewrite.applied_rules
        and not rewrite.sub_queries
        and not rewrite.used_llm
        and rewrite.rewritten == rewrite.original
    )


def _attach_rewrite_metadata(
    payload: dict[str, Any],
    rewrite: QueryRewrite,
) -> dict[str, Any]:
    """在增量状态中附加查询改写元信息与 LLM 用量。

    参数
    ----
    payload:
        已有增量字段字典（docs / citations / notices）。
    rewrite:
        查询改写结果。

    返回
    ----
    dict[str, Any]
        原字典附加 ``query_rewrite``（非 no-op 时）与 ``usage``（LLM 产生
        用量时）后的结果；no-op 时原样返回，不改变旧契约。
    """
    if _is_noop_rewrite(rewrite):
        return payload
    payload["query_rewrite"] = {
        "original": rewrite.original,
        "rewritten": rewrite.rewritten,
        "sub_queries": list(rewrite.sub_queries),
        "applied_rules": list(rewrite.applied_rules),
        "used_llm": rewrite.used_llm,
        "cache_hit": rewrite.cache_hit,
    }
    if rewrite.usage:
        payload["usage"] = dict(rewrite.usage)
    return payload


def _doc_rerank_score(doc: dict[str, Any]) -> float:
    """读取检索片段的 rerank 分数，用于多年度剩余名额排序。

    参数
    ----
    doc:
        ``search_disclosures`` 返回的单条片段字典。

    返回
    ----
    float
        ``score`` 字段为数值时返回浮点值；缺失、布尔值或非数值时返回
        0.0，保证排序过程不会因脏数据抛异常。
    """
    if not isinstance(doc, dict):
        return 0.0
    score = doc.get("score")
    if isinstance(score, bool) or not isinstance(score, (int, float)):
        return 0.0
    return float(score)


def _select_multi_year_docs(
    year_buckets: dict[int, list[dict[str, Any]]],
    years: list[int],
    max_docs: int = MAX_MULTI_YEAR_DOCS,
) -> list[dict[str, Any]]:
    """从按年份分组的候选中选择最终多年度文档。

    参数
    ----
    year_buckets:
        年份到该年候选列表的映射；每年内部已按 rerank 顺序排列并完成
        去重、低分过滤。
    years:
        按升序排列的年份列表；输出与保底选择都按该顺序处理。
    max_docs:
        最终最多保留的文档数，默认 ``MAX_MULTI_YEAR_DOCS``。

    返回
    ----
    list[dict[str, Any]]
        按年份升序、同一年内按原始候选顺序排列的选中文档列表；总数不超过
        ``max_docs``，每个有候选的年份至少保留 1 条（候选年份数不超过
        ``max_docs`` 时）。

    说明
    ----
    - 第一轮先为每个非空年份保留第 1 条，保证年份覆盖；
    - 第二轮收集所有年份第 2 条及之后的候选，按 rerank 分数降序选择，
      同分时按年份升序、原顺序升序稳定排序，填满剩余名额；
    - 不再按年份顺序优先把剩余名额分给最早年份，避免较晚年份的正确
      备选页被固定挤掉；
    - 不修改传入的 ``year_buckets`` 与各候选列表。
    """
    selected_by_year: dict[int, list[tuple[int, dict[str, Any]]]] = {
        year: [] for year in years
    }
    selected_count = 0

    # 第一轮：每个非空年份先保底 1 条，保证趋势覆盖每个年份。
    for year in years:
        docs = year_buckets.get(year) or []
        if docs and selected_count < max_docs:
            selected_by_year[year].append((0, docs[0]))
            selected_count += 1

    # 第二轮：把各年份多出来的候选汇总后按 rerank 分数全局排序。
    extras: list[tuple[float, int, int, dict[str, Any]]] = []
    for year in years:
        docs = year_buckets.get(year) or []
        for index, doc in enumerate(docs[1:], start=1):
            extras.append((_doc_rerank_score(doc), year, index, doc))
    extras.sort(key=lambda item: (-item[0], item[1], item[2]))

    remaining = max_docs - selected_count
    for _, year, index, doc in extras:
        if remaining <= 0:
            break
        selected_by_year[year].append((index, doc))
        remaining -= 1

    # 输出按年份升序，每年内部按原始候选顺序排列，保持结果稳定可复现。
    selected: list[dict[str, Any]] = []
    for year in years:
        for _, doc in sorted(selected_by_year[year], key=lambda pair: pair[0]):
            selected.append(doc)
    return selected


def _retrieve_multi_year(
    *,
    query: str,
    codes: list[str],
    code: object,
    years: list[int],
) -> tuple[list[dict[str, Any]], list[str]]:
    """按年份升序执行最小多年度检索并返回裁剪后的文档与提示。

    参数
    ----
    query:
        已改写的主查询文本。
    codes:
        规范化后的多公司代码列表。
    code:
        状态中的单公司代码，可能缺失或非字符串。
    years:
        升序且去重后的年份列表，长度 >= 2。

    返回
    ----
    tuple[list[dict[str, Any]], list[str]]
        ``(docs, notices)``：
        - docs 按年份升序排列，保留至少一条/非空年份，总数不超过
          ``MAX_MULTI_YEAR_DOCS``，已按片段身份全局去重；
        - notices 包含空年份提示、调用上限截断提示；全部为空时在首位
          附加 ``EMPTY_RESULTS_NOTICE``。

    说明
    ----
    - 多公司时年份在外层、公司在里层，保证结果尽量按年份升序；
    - 每年每个公司调用一次 ``search_disclosures``，``top_k`` 为
      ``MULTI_YEAR_TOP_K``；调用前先过滤低分片段，再截断到每年
      ``MULTI_YEAR_TOP_K`` 条；
    - 每年先保底保留第 1 条，剩余名额从各年份第 2 条及之后的候选中按
      rerank 分数从高到低全局选择；
    - 多公司 × 多年份总调用数最多 ``MAX_MULTI_YEAR_CALLS`` 次，超过后
      停止调用并写截断提示；
    - 不执行查询改写子查询，避免调用数膨胀；主查询异常向上传递；
    - 空年份只写提示不伪造文档。
    """
    # 1. 确定本次检索的公司代码：多公司保持原顺序，单公司沿用 state.code。
    if len(codes) > 1:
        target_codes: list[str | None] = list(codes)
    else:
        if len(codes) == 1:
            single_code: str | None = codes[0]
        elif isinstance(code, str) and code.strip():
            single_code = code.strip()
        else:
            single_code = None
        target_codes = [single_code]

    # 2. 年份升序 × 公司顺序循环调用，最多 MAX_MULTI_YEAR_CALLS 次。
    year_buckets: dict[int, list[dict[str, Any]]] = {
        year: [] for year in years
    }
    attempted_years: set[int] = set()
    call_count = 0
    truncated = False

    for year in years:
        if call_count >= MAX_MULTI_YEAR_CALLS:
            truncated = True
            break
        attempted_years.add(year)
        for case_code in target_codes:
            if call_count >= MAX_MULTI_YEAR_CALLS:
                truncated = True
                break
            call_count += 1
            case_results = search_disclosures(
                query=query,
                code=case_code,
                year=year,
                top_k=MULTI_YEAR_TOP_K,
            )
            if not isinstance(case_results, (list, tuple)):
                continue
            filtered = _filter_relevant_results(
                [item for item in case_results if isinstance(item, dict)]
            )
            if len(filtered) > MULTI_YEAR_TOP_K:
                filtered = filtered[:MULTI_YEAR_TOP_K]
            year_buckets[year].extend(filtered)
        if truncated:
            break

    # 3. 每年内部按片段身份去重，记录真正尝试过但为空的年份。
    deduped_by_year: dict[int, list[dict[str, Any]]] = {
        year: _merge_multi_code_results(year_buckets[year])
        for year in years
    }
    missing_years = [
        year
        for year in years
        if year in attempted_years and not deduped_by_year[year]
    ]

    # 4. 每年先保底 1 条，剩余名额按 rerank 分数从高到低全局选择；
    #    最后按年份升序展开并做全局去重。
    selected = _merge_multi_code_results(
        _select_multi_year_docs(deduped_by_year, years)
    )

    # 5. 提示：空年份提示；调用次数被截断时追加截断提示；全部为空时
    #    首条使用统一的 EMPTY_RESULTS_NOTICE。
    notices: list[str] = []
    if missing_years:
        notices.append(
            MULTI_YEAR_EMPTY_NOTICE_TEMPLATE.format(
                years="、".join(str(year) for year in missing_years)
            )
        )
    if truncated:
        notices.append(MULTI_YEAR_TRUNCATED_NOTICE)
    if not selected:
        notices = [EMPTY_RESULTS_NOTICE, *notices]
    return selected, notices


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
        增量状态字典，可能包含以下字段：

        - 检索成功：``docs`` 与 ``citations``；
        - 问题缺失/非字符串/空白：空 ``docs / citations`` 与
          ``notices=[MISSING_QUESTION_NOTICE]``；
        - 检索为空：空 ``docs / citations`` 与
          ``notices=[EMPTY_RESULTS_NOTICE]``；
        - 触发查询改写时附加 ``query_rewrite`` 元信息；LLM 改写产生
          usage 时附加 ``usage`` 增量供 ``merge_usage`` 累加。

    异常
    ----
    ValueError
        透传自 ``search_disclosures`` 的参数校验失败（如 code 非法）。
    RuntimeError
        透传自主查询 ``search_disclosures`` 的外部检索服务调用失败或
        配置缺失；子查询异常只记 warning 并降级，不向上抛出。

    说明
    ----
    - 不修改传入的 state，只返回需要合并的增量字段；
    - 问题无效时不调用检索工具，直接返回提示；
    - 清晰问题改写结果为 no-op，查询文本、调用次数与返回结构与改造前
      一致；
    - ``time_scope.years`` 含多个有效整数年份时进入多年度检索：按年升序
      调用，每年 ``MULTI_YEAR_TOP_K`` 条，过滤后保证每个非空年份至少
      保留 1 条，剩余名额按 rerank 分数全局选择，总数最多
      ``MAX_MULTI_YEAR_DOCS`` 条；只使用主查询，
      不展开子查询；多公司 × 多年份最多 ``MAX_MULTI_YEAR_CALLS`` 次；
    - 多公司单年（``codes`` 去重后长度 > 1）时按公司顺序循环调用
      ``search_disclosures``，每家公司透传相同主查询 / year / top_k 和
      各自 ``code``，再按片段身份去重合并；多公司场景不展开子查询；
    - 单公司且存在子查询时，按顺序执行子查询并合并去重，主查询结果在前，
      子查询补充在后，合并结果最多保留 ``MAX_MERGED_DOCS`` 条；
    - 部分公司/年份检索为空不伪造占位文档；全部为空时返回空列表与提示；
    - ``docs`` 保留过滤后的片段字段；``citations`` 只保留定位字段，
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

    # 2. 读取可选的股票代码与时间范围；多年份与单年份分别解析。
    codes = _normalize_state_codes(state)
    code = state.get("code")
    time_scope = state.get("time_scope")
    years = _resolve_years(time_scope)
    is_multi_year = len(years) >= 2
    year = _resolve_year(time_scope)

    # 3. 检索前查询改写：清晰问题返回恒等结果，模糊/复合问题返回主查询
    #    与可选子查询；改写失败时由 query_transform 内部回退规则，不抛异常。
    rewrite = _rewrite_for_state(
        query,
        code=code,
        codes=codes,
        year=year,
    )
    primary_query = rewrite.rewritten

    # 4a. 多年度检索：按年份循环并裁剪；不执行查询改写子查询。
    if is_multi_year:
        multi_results, multi_notices = _retrieve_multi_year(
            query=primary_query,
            codes=codes,
            code=code,
            years=years,
        )
        if not multi_results:
            return _attach_rewrite_metadata(
                {
                    "docs": [],
                    "citations": [],
                    "notices": multi_notices,
                },
                rewrite,
            )
        payload: dict[str, Any] = {
            "docs": multi_results,
            "citations": _build_citations(multi_results),
        }
        if multi_notices:
            payload["notices"] = multi_notices
        return _attach_rewrite_metadata(payload, rewrite)

    # 4b. 单年/未指定年份检索；主查询异常向上传递，由后续重试/降级机制处理。
    if len(codes) > 1:
        combined: list[dict[str, Any]] = []
        for case_code in codes:
            case_results = search_disclosures(
                query=primary_query,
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
        primary_results = search_disclosures(
            query=primary_query,
            code=code,
            year=year,
            top_k=DEFAULT_TOP_K,
        )
        if rewrite.sub_queries:
            # 子查询只用于补充召回：单个子查询失败不影响主查询结果，
            # 记录告警后继续尝试其余子查询。
            result_lists: list[Any] = [primary_results]
            for sub_query in rewrite.sub_queries:
                try:
                    sub_results = search_disclosures(
                        query=sub_query,
                        code=code,
                        year=year,
                        top_k=SUB_QUERY_TOP_K,
                    )
                except Exception as exc:  # noqa: BLE001 - 子查询降级不影响主查询
                    logger.warning(
                        "子查询检索失败，已跳过（query=%s）：%s",
                        sub_query,
                        exc,
                    )
                    continue
                if isinstance(sub_results, (list, tuple)):
                    result_lists.append(sub_results)
            results = merge_query_results(
                result_lists,
                max_docs=MAX_MERGED_DOCS,
            )
        else:
            results = primary_results

    # 5. 过滤低相关片段；检索为空或全部低于阈值：返回空列表和提示，
    #    不写入伪造文档，避免无意义问题生成假参考文献。
    results = _filter_relevant_results(results)
    if not results:
        return _attach_rewrite_metadata(
            {
                "docs": [],
                "citations": [],
                "notices": [EMPTY_RESULTS_NOTICE],
            },
            rewrite,
        )

    # 6. 检索成功：docs 保留过滤后的片段，citations 去重后只保留引用定位字段。
    return _attach_rewrite_metadata(
        {
            "docs": results,
            "citations": _build_citations(results),
        },
        rewrite,
    )
