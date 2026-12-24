"""数字依据收集与容差匹配：判断答案数字是否有本轮证据支撑。

允许来源为本轮成功工具结果的 ``result`` 递归数值、本次检索 ``docs[*].text``
中提取的数字以及用户问题中的数字；答案数字与任一来源数字在相对误差
1% 或绝对误差 1e-4 内即视为有依据，拒绝 NaN/Inf。

本模块复用 ``verify_numbers`` 的数字提取与单位归一逻辑，只做纯数据处理，
不访问数据库、检索服务或网络。
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from typing import Any

from app.agent.nodes.verify_numbers import _extract_raw_claims
from app.agent.state import ResearchState


# ---------------------------------------------------------------------------
# 数字回查容差与错误文案
# ---------------------------------------------------------------------------

# 相对误差容差：允许答案对工具数值做合理四舍五入/有效数字简化（1% 以内）。
REL_TOL = 0.01

# 绝对误差容差：来源值接近 0 时相对误差分母过小，用固定绝对误差兜底。
ABS_TOL = 1e-4

# 答案数字在全部允许来源中都找不到匹配值时的错误文案模板。
NUMBER_ERROR_TEMPLATE = (
    "答案中的数字「{raw}」未在工具结果或检索证据中找到依据"
)


# ---------------------------------------------------------------------------
# 依据数字收集
# ---------------------------------------------------------------------------

def _collect_numbers_from_value(value: Any) -> set[float]:
    """递归收集任意 JSON 结构中的数值。

    参数
    ----
    value:
        工具返回值或嵌套容器，可能包含 dict / list / tuple / set 以及
        数字、字符串、布尔值等。

    返回
    ----
    set[float]
        所有有限数值（int/float）组成的集合。布尔值（bool 是 int 子类）、
        NaN/Infinity、字符串、None 和其他类型都不收集。

    说明
    ----
    - 对 dict 只递归其 values，字段名不是事实数值；
    - 字符串里的内容不解析：日期（如 ``"2025-12-31"``）和公式
      （如 ``"gross_profit / revenue"``）不属于可直接比较的事实数值；
    - 不修改传入对象。
    """
    numbers: set[float] = set()

    # 1. 布尔值必须先于 int 判断：Python 中 True == 1、False == 0，
    #    不能把标记字段误收集成数字。
    if isinstance(value, bool):
        return numbers

    # 2. 数值类型：只保留可转换为有限浮点数的值，跳过 NaN/Infinity 及
    #    无法转换的超大整数。
    if isinstance(value, (int, float)):
        try:
            numeric = float(value)
        except (OverflowError, ValueError):
            return numbers
        if math.isfinite(numeric):
            numbers.add(numeric)
        return numbers

    # 3. 容器类型：dict 只递归 values，序列/集合逐项递归。
    if isinstance(value, dict):
        for item in value.values():
            numbers |= _collect_numbers_from_value(item)
        return numbers

    if isinstance(value, (list, tuple, set)):
        for item in value:
            numbers |= _collect_numbers_from_value(item)

    return numbers


def _collect_tool_numbers(tool_results: Any) -> set[float]:
    """收集所有成功工具调用返回值里的数值。

    参数
    ----
    tool_results:
        ``ResearchState.tool_results`` 列表；元素应为 ToolResult 字典，
        包含 ``status`` 和 ``result`` 字段。

    返回
    ----
    set[float]
        所有 ``status == "ok"`` 的工具 ``result`` 中递归收集到的数值
        并集；非列表、空列表或全部失败时返回空集合。

    说明
    ----
    只把 ``result`` 当作事实依据来源，不遍历外层的 ``args``、
    ``duration_ms``、``code``、``period``、``error`` 等包装/元数据字段，
    避免把调用参数或耗时误当答案数字的依据。
    """
    if not isinstance(tool_results, (list, tuple)) or not tool_results:
        return set()

    numbers: set[float] = set()
    for item in tool_results:
        if not isinstance(item, dict):
            continue
        if item.get("status") != "ok":
            continue
        result = item.get("result")
        if result is None:
            continue
        numbers |= _collect_numbers_from_value(result)
    return numbers


def _collect_text_numbers(text: Any) -> set[float]:
    """从一段文本中收集归一化后的候选数字集合。

    参数
    ----
    text:
        用户问题或公告/年报原文文本；非字符串或为空时返回空集合。

    返回
    ----
    set[float]
        文本中所有候选数字的 ``normalized`` 值集合；年份、日期、股票
        代码、引用编号等非财务数字不会进入集合。

    说明
    ----
    内部复用 ``_extract_raw_claims``，与答案数字的提取、单位换算和
    方向词符号规则完全一致，保证两边口径可比。
    """
    return {
        claim["normalized"]
        for claim in _extract_raw_claims(text)
        if claim.get("normalized") is not None
    }


def _collect_docs_numbers(docs: Any) -> set[float]:
    """收集检索到的公告/年报原文片段中的数字集合。

    参数
    ----
    docs:
        ``ResearchState.docs`` 列表；每个元素为包含 ``text`` 字段的
        片段字典。

    返回
    ----
    set[float]
        所有片段 ``text`` 中归一化数字的并集；非列表、空列表或没有
        有效文本时返回空集合。

    说明
    ----
    只读取 ``text`` 原文，不读取 ``doc_id``、``page``、``report_year``
    等元数据字段中的数字。
    """
    if not isinstance(docs, (list, tuple)) or not docs:
        return set()

    numbers: set[float] = set()
    for item in docs:
        if not isinstance(item, dict):
            continue
        text = item.get("text")
        if not isinstance(text, str) or not text:
            continue
        numbers |= _collect_text_numbers(text)
    return numbers


def _collect_allowed_numbers(state: ResearchState) -> set[float]:
    """汇总数字回查允许使用的全部依据数字。

    参数
    ----
    state:
        LangGraph 共享状态；读取 ``tool_results``、``docs`` 和
        ``question``。

    返回
    ----
    set[float]
        三类来源数字的并集：

        - 成功工具调用 ``result`` 中的结构化数值；
        - 检索原文 ``docs[*].text`` 中的归一化数字；
        - 用户问题中回显的数字（例如筛选阈值）。

    说明
    ----
    答案里的数字只要能在该集合中按容差找到匹配值，就视为有依据；
    元数据字段、失败工具结果和字符串日期不参与收集。
    """
    return (
        _collect_tool_numbers(state.get("tool_results"))
        | _collect_docs_numbers(state.get("docs"))
        | _collect_text_numbers(state.get("question"))
    )


# ---------------------------------------------------------------------------
# 容差匹配与错误生成
# ---------------------------------------------------------------------------

def _values_match(answer_value: float, source_value: float) -> bool:
    """判断答案数值与某个来源数值在容差内是否匹配。

    参数
    ----
    answer_value:
        答案数字归一化后的数值。
    source_value:
        工具结果、检索原文或问题中的来源数值（已归一化）。

    返回
    ----
    bool
        两个数值均为有限数且满足下式时返回 True，否则返回 False::

            abs(answer_value - source_value)
                <= max(ABS_TOL, REL_TOL * abs(source_value))

    说明
    ----
    - 相对容差使用来源值的绝对值，兼容负数来源；
    - 符号不同的数值自然不匹配，不会被容差绕过；
    - 差值恰好等于容差的边界算匹配（使用 ``<=``）。
    """
    if not math.isfinite(answer_value) or not math.isfinite(source_value):
        return False
    tolerance = max(ABS_TOL, REL_TOL * abs(source_value))
    return abs(answer_value - source_value) <= tolerance


def _matches_allowed(
    answer_value: float,
    allowed_numbers: Iterable[float],
) -> bool:
    """判断答案数值是否命中允许数字集合中的任意一个值。

    参数
    ----
    answer_value:
        答案数字归一化后的数值。
    allowed_numbers:
        全部可信来源归一化数字组成的可迭代对象。

    返回
    ----
    bool
        任意一个来源值通过 ``_values_match`` 时返回 True；集合为空或
        全部不匹配时返回 False。
    """
    if not allowed_numbers:
        return False
    return any(
        _values_match(answer_value, source_value)
        for source_value in allowed_numbers
    )


def _check_numbers(state: ResearchState) -> list[str]:
    """对答案中的财务数字做回查并返回未通过的错误说明列表。

    参数
    ----
    state:
        LangGraph 共享状态；读取 ``answer``，并通过
        ``_collect_allowed_numbers`` 读取工具结果、检索原文和用户问题
        中的允许数字。

    返回
    ----
    list[str]
        按答案中首次出现顺序排列的错误文案列表；每条文案包含答案里的
        原始数字写法。答案缺失、为空、没有候选财务数字或全部数字都
        找到依据时返回空列表。

    说明
    ----
    - 同一个归一化数值在答案中重复出现时只报一次，文案使用第一次出现
      的 ``raw``；
    - 非财务数字（年份、日期、股票代码、引用编号等）已被屏蔽，不会
      进入比对；
    - 本函数只做检查和生成错误文案，不修改 state，也不决定重试目标。
    """
    answer = state.get("answer")
    if not isinstance(answer, str) or not answer.strip():
        return []

    claims = _extract_raw_claims(answer)
    if not claims:
        return []

    allowed_numbers = _collect_allowed_numbers(state)
    errors: list[str] = []
    reported_values: set[float] = set()

    for claim in claims:
        normalized = claim.get("normalized")
        if isinstance(normalized, bool) or not isinstance(
            normalized, (int, float)
        ):
            continue
        value = float(normalized)

        # 同一归一化数值只检查/报告一次，避免答案重复提到同一数字时
        # 产生多条重复错误。
        if value in reported_values:
            continue

        if _matches_allowed(value, allowed_numbers):
            continue

        reported_values.add(value)
        raw = claim.get("raw", "")
        errors.append(NUMBER_ERROR_TEMPLATE.format(raw=raw))

    return errors
