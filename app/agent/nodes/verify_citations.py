"""引用校验：检查答案引用编号与检索引用/文档的对应关系。

校验规则：

- 提取 ``[1]``、``[1][2]``、``[1,2]``、``[1，2]`` 等引用编号（不支持区间写法）；
- 编号必须在本次 ``citations`` 范围内；
- citation 记录必须包含有效的 ``doc_id`` 与 ``page``；
- ``(doc_id, page)`` 必须出现在本次检索的 ``docs`` 中；
- 只校验答案中出现的引用，不强制答案必须带引用。

本模块只做纯文本与纯数据处理，不访问数据库、检索服务或网络。
"""

from __future__ import annotations

import re

from app.agent.state import ResearchState


# 引用编号超出 citations 范围的错误文案模板。
CITATION_OUT_OF_RANGE_TEMPLATE = (
    "答案中的引用编号「[{index}]」超出本次检索引用范围（共 {total} 条）"
)

# 引用编号对应的 (doc_id, page) 不在本次检索 docs 中的错误文案模板。
CITATION_NOT_IN_DOCS_TEMPLATE = (
    "答案中的引用「[{index}]」对应的文档/页码"
    "（doc_id={doc_id}, page={page}）不在本次检索结果中"
)

# 引用记录缺少有效 doc_id 或 page 时的错误文案模板。
CITATION_INVALID_METADATA_TEMPLATE = (
    "答案中的引用「[{index}]」缺少有效的 doc_id 或 page"
)

# 引用编号正则：支持 [1]、[12]、[1][2]、[1,2]、[1，2] 等独立/逗号分隔写法。
# 第一版不支持区间写法（如 [1-3]），这类标记不会被解析为引用编号。
_CITATION_MARKER_RE = re.compile(r"\[(\d+(?:\s*[,，]\s*\d+)*)\]")


# ---------------------------------------------------------------------------
# 引用校验
# ---------------------------------------------------------------------------

def _extract_citation_indices(answer: str) -> list[int]:
    """从答案文本中提取引用编号。

    参数
    ----
    answer:
        答案文本；非字符串或空字符串时返回空列表。

    返回
    ----
    list[int]
        按首次出现顺序排列、去重后的引用编号列表。支持 ``[1]``、
        ``[12]``、``[1][2]``、``[1,2]``、``[1，2]`` 等写法；不含数字
        内容的方括号和区间写法（如 ``[1-3]``）不会被解析。

    说明
    ----
    - 连续出现相同编号（如 ``[1][1]``）只保留一个；
    - 解析结果可能包含越界编号（如 0 或大于 citations 长度的数），
      由 ``_check_citations`` 负责校验并生成错误文案。
    """
    if not isinstance(answer, str) or not answer:
        return []

    indices: list[int] = []
    seen: set[int] = set()
    for match in _CITATION_MARKER_RE.finditer(answer):
        for part in re.split(r"[,，]", match.group(1)):
            text = part.strip()
            if not text.isdigit():
                continue
            index = int(text)
            if index in seen:
                continue
            seen.add(index)
            indices.append(index)
    return indices


def _check_citations(state: ResearchState) -> list[str]:
    """校验答案中的引用是否来自本次检索结果。

    参数
    ----
    state:
        LangGraph 共享状态；读取 ``answer``、``citations`` 和 ``docs``。

    返回
    ----
    list[str]
        按答案中引用编号首次出现顺序排列的错误文案列表；答案缺失、
        为空、没有引用标记或全部引用有效时返回空列表。

    说明
    ----
    校验规则：

    1. 引用编号 ``[n]`` 必须满足 ``1 <= n <= len(citations)``，否则
       记为越界错误；
    2. ``citations[n - 1]`` 必须是字典且包含非空的 ``doc_id`` 与
       ``page``，否则记为引用元数据错误；
    3. 该引用的 ``(doc_id, page)`` 必须出现在本次 ``docs`` 的定位集合
       中，否则记为“不在本次检索结果中”错误；
    4. 只校验答案中实际出现的引用；不强制要求答案必须带引用；同一
       编号重复出现只报一次。
    """
    answer = state.get("answer")
    if not isinstance(answer, str) or not answer.strip():
        return []

    indices = _extract_citation_indices(answer)
    if not indices:
        return []

    raw_citations = state.get("citations")
    citations = (
        raw_citations
        if isinstance(raw_citations, (list, tuple))
        else []
    )
    raw_docs = state.get("docs")
    docs = raw_docs if isinstance(raw_docs, (list, tuple)) else []

    # 本次检索结果中真实存在的 (doc_id, page) 定位集合。
    doc_locations: set[tuple[Any, Any]] = set()
    for doc in docs:
        if not isinstance(doc, dict):
            continue
        doc_id = doc.get("doc_id")
        page = doc.get("page")
        if doc_id is None or doc_id == "" or page is None or page == "":
            continue
        doc_locations.add((doc_id, page))

    errors: list[str] = []
    total = len(citations)
    for index in indices:
        # 1. 引用编号必须在 citations 下标范围内。
        if index < 1 or index > total:
            errors.append(
                CITATION_OUT_OF_RANGE_TEMPLATE.format(
                    index=index,
                    total=total,
                )
            )
            continue

        # 2. 引用记录必须能提供有效的 doc_id 和 page。
        citation = citations[index - 1]
        if not isinstance(citation, dict):
            errors.append(
                CITATION_INVALID_METADATA_TEMPLATE.format(index=index)
            )
            continue
        doc_id = citation.get("doc_id")
        page = citation.get("page")
        if doc_id is None or doc_id == "" or page is None or page == "":
            errors.append(
                CITATION_INVALID_METADATA_TEMPLATE.format(index=index)
            )
            continue

        # 3. 引用定位必须真实出现在本次检索 docs 中。
        if (doc_id, page) not in doc_locations:
            errors.append(
                CITATION_NOT_IN_DOCS_TEMPLATE.format(
                    index=index,
                    doc_id=doc_id,
                    page=page,
                )
            )

    return errors
