"""数字依据收集与容差匹配：判断答案数字是否有本轮证据支撑。

允许来源为本轮成功工具结果的 ``result`` 递归数值、本次检索 ``docs[*].text``
中提取的数字以及用户问题中的数字；答案数字与任一来源数字在相对误差
1% 或绝对误差 1e-4 内即视为有依据，拒绝 NaN/Inf。

针对年报表格语境的窄范围补偿：
    1. 来源原文表头的单位（如 ``(%)``、``百万吨``、``单位：千元``）与数值分离时，
       来源侧只能提取到无单位裸数字；答案带单位时允许用未换算的带符号数值与
       来源无单位数字匹配；
    2. 同一答案中两个已核实百分数（单位 ``%``）的差值，可用于支撑单位为
       ``个百分点`` 的派生数字；两个已核实同单位金额数字的差值，可用于支撑
       同单位的金额派生数字（如亏损额减少约 21.73 亿元）；
    3. 答案按较少小数位合理四舍五入时，允许按“答案最后一位精度的一半”
       （如 ``0.18`` 的半步为 ``0.005``）匹配来源值，避免误伤正常展示精度。

本模块复用 ``verify_numbers`` 的数字提取与单位归一逻辑，只做纯数据处理，
不访问数据库、检索服务或网络。
"""

from __future__ import annotations

import math
import re
from collections.abc import Iterable
from typing import Any

from app.agent.nodes.verify_numbers import (
    _extract_raw_claims,
    _repair_split_percentage_points,
    _unit_scale,
)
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

# 可作为派生百分点差值操作数的百分数单位（_normalize_unit 已统一全角为 %）。
_PERCENT_UNITS = frozenset({"%"})


# 允许接受派生百分点差值校验的单位集合；只有差值表达才支持。
_PERCENTAGE_POINT_UNITS = frozenset({"个百分点", "百分点"})

# 允许参与“同单位两数做差”的金额类单位；数量、比率、倍数不进入该规则，
# 避免把任意两个同单位的吨/股/百分比数字都视为可派生。
_AMOUNT_DERIVED_UNITS = frozenset(
    {
        "元",
        "十元",
        "百元",
        "千元",
        "万元",
        "十万元",
        "百万元",
        "千万元",
        "亿元",
        "十亿元",
        "百亿元",
        "千亿元",
        "万亿元",
    }
)

# 年报表格上方的金额单位声明，例如“单位：千元 币种：人民币”。
# 匹配到声明后，给之后、下一处声明之前的无单位裸数字补充按该单位换算后的
# 归一化候选（如千元表的 4,124,287 同时进入 4,124,287,000 元口径）。
_TABLE_UNIT_DECLARATION_RE = re.compile(
    r"单位\s*[:：]\s*(?:人民币)?\s*"
    r"(?P<unit>万亿元|千万元|百万元|十万元|亿元|万元|千元|百元|十元|元)"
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


_FORMULA_CONSTANT_RE = re.compile(r"(?<![\d.])\d+(?:\.\d+)?")


def _collect_formula_constants(value: Any) -> set[float]:
    """收集工具结果 ``formula`` 字段字符串中的公式常量数值。

    因子结果会返回 ``latest_close / base_close - 1``、
    ``(ttm_net_profit / market_cap + equity / market_cap) / 2`` 这类公式
    文本；模型回答时可能在解释公式时引用其中的常量数字，这里只把
    ``formula`` 字段里的数字加入允许来源，避免被数字回查误判为编造。

    参数
    ----
    value:
        工具结果或嵌套容器。

    返回
    ----
    set[float]
        所有 ``formula`` 字符串中提取出的有限数值。
    """
    numbers: set[float] = set()
    if isinstance(value, dict):
        for key, item in value.items():
            if key == "formula" and isinstance(item, str):
                for match in _FORMULA_CONSTANT_RE.finditer(item):
                    try:
                        numbers.add(float(match.group(0)))
                    except ValueError:
                        continue
            else:
                numbers |= _collect_formula_constants(item)
    elif isinstance(value, (list, tuple)):
        for item in value:
            numbers |= _collect_formula_constants(item)
    return numbers


_DERIVED_COUNT_FIELDS = ("rebalances", "warnings")


def _collect_derived_counts(result: Any) -> set[float]:
    """收集工具结果中可作为事实引用的列表派生计数。

    回测结果里调仓次数与告警次数分别由 ``rebalances``、``warnings``
    列表长度表示；compose 摘要向模型提供了 ``rebalance_count`` 等计数，
    模型在回答中引用“共调仓 48 次”时，应把列表长度也视为工具结果
    支撑的事实数字，而不是要求结果里存在同名字段。

    参数
    ----
    result:
        工具返回结果；仅当顶层是字典且对应字段是列表/元组时收集。

    返回
    ----
    set[float]
        列表长度组成的数值集合。
    """
    if not isinstance(result, dict):
        return set()
    numbers: set[float] = set()
    for field in _DERIVED_COUNT_FIELDS:
        value = result.get(field)
        if isinstance(value, (list, tuple)):
            numbers.add(float(len(value)))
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
        并集、``formula`` 字段中的公式常量数值以及 ``rebalances`` /
        ``warnings`` 列表长度派生计数；非列表、空列表或全部失败时返回
        空集合。

    说明
    ----
    只把 ``result`` 当作事实依据来源，不遍历外层的 ``args``、
    ``duration_ms``、``code``、``period``、``error`` 等包装/元数据字段，
    避免把调用参数或耗时误当答案数字的依据；普通字符串中的日期、
    公式仍不解析，只有结构化 ``formula`` 字段的常量作为公式说明放行。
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
        numbers |= _collect_formula_constants(result)
        numbers |= _collect_derived_counts(result)
    return numbers


def _collect_text_numbers(
    text: Any,
    *,
    interpret_parentheses_negative: bool = False,
) -> set[float]:
    """从一段文本中收集归一化后的候选数字集合。

    参数
    ----
    text:
        用户问题或公告/年报原文文本；非字符串或为空时返回空集合。
    interpret_parentheses_negative:
        是否把表格括号小数/千分位数字识别为负数，默认 False；检索原文
        收集时传 True，问题与答案文本保持 False。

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
        for claim in _extract_raw_claims(
            text,
            interpret_parentheses_negative=interpret_parentheses_negative,
        )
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
    - 只读取 ``text`` 原文，不读取 ``doc_id``、``page``、``report_year``
      等元数据字段中的数字；
    - 真实 PDF 表格可能把“个百分点”拆到其他列/行（如
      ``下降0.79个 14.52 14.88\\n(%) 百分点``），提取前先用
      ``_repair_split_percentage_points`` 修复文档原文中的拆行片段，
      避免数字被量词规则误屏蔽或单位丢失；
    - 原文收集启用表格括号负数解析，并识别 ``单位：千元`` 等表头单位声明，
      为后续裸数字补充按该单位换算的归一化候选（见
      ``_collect_docs_text_numbers``）。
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
        numbers |= _collect_docs_text_numbers(text)
    return numbers


def _is_finite_number(value: object) -> bool:
    """判断值是否为可参与数值比较的有限数字。

    参数
    ----
    value:
        待判断对象，可能来自 claim 字典或状态字段。

    返回
    ----
    bool
        非 bool 的 int / float，且可转为有限浮点数时返回 True；
        None、字符串、bool、NaN、Infinity 等返回 False。
    """
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    return math.isfinite(float(value))


def _collect_docs_text_numbers(text: str) -> set[float]:
    """收集单段检索原文的数字，并补充表头单位声明换算后的候选值。

    参数
    ----
    text:
        单条公告/年报 chunk 文本；空字符串返回空集合。

    返回
    ----
    set[float]
        原文所有数字的归一化值，外加满足以下条件数字按表头单位换算后的
        归一化值：

        - 文本中出现 ``单位：千元`` / ``单位：百万元`` 等金额单位声明
          （``_TABLE_UNIT_DECLARATION_RE``）；
        - 数字本身没有显式单位（如表格中的 ``4,124,287``）；
        - 数字位于该声明之后、下一处声明之前。

    说明
    ----
    年报表格常把 ``单位：千元`` 写在表头，表格内数值本身不带单位；
    答案若把 ``4,124,287 千元`` 换算成 ``41.24 亿元`` 展示，归一化值
    为 ``4.124e9``，需要来源侧同时提供 ``4,124,287 * 1000 = 4.124287e9``
    的候选才能匹配。只对金额类单位声明生效，不影响百分比、数量等数字。
    """
    repaired_text = _repair_split_percentage_points(text)
    claims = _extract_raw_claims(
        repaired_text,
        interpret_parentheses_negative=True,
    )

    numbers: set[float] = set()
    for claim in claims:
        normalized = claim.get("normalized")
        if _is_finite_number(normalized):
            numbers.add(float(normalized))

    declarations = [
        (match.start(), _unit_scale(match.group("unit")))
        for match in _TABLE_UNIT_DECLARATION_RE.finditer(repaired_text)
    ]
    if not declarations:
        return numbers

    for claim in claims:
        if claim.get("unit") is not None:
            continue
        start = claim.get("start")
        signed_value = claim.get("signed_value")
        if not isinstance(start, int) or isinstance(start, bool):
            continue
        if not _is_finite_number(signed_value):
            continue

        # 找到该数字之前最近的一条单位声明；声明按出现顺序排列。
        scale: float | None = None
        for declaration_start, declaration_scale in declarations:
            if declaration_start > start:
                break
            scale = declaration_scale
        if scale is not None:
            numbers.add(float(signed_value) * scale)

    return numbers


def _collect_text_unitless_signed_values(
    text: object,
    *,
    interpret_parentheses_negative: bool = False,
) -> set[float]:
    """从一段文本中收集没有显式单位的数字未换算带符号值。

    参数
    ----
    text:
        用户问题或公告/年报原文文本；非字符串或为空时返回空集合。
    interpret_parentheses_negative:
        是否把表格括号小数/千分位数字识别为负数，默认 False；检索原文
        收集时传 True。

    返回
    ----
    set[float]
        文本中 ``unit is None`` 的 claim 的 ``signed_value`` 集合，
        用于表头单位缺失时与答案带单位数字做未换算回退匹配。

    说明
    ----
    - 只收集没有显式单位的数字，带 ``%``、``千元``、``百万吨`` 等单位的
      来源数字仍通过归一化集合比较，避免跨单位误匹配；
    - 复用 ``_extract_raw_claims``，方向词、括号负数产生的符号与答案侧
      口径完全一致。
    """
    if not isinstance(text, str) or not text:
        return set()

    values: set[float] = set()
    for claim in _extract_raw_claims(
        text,
        interpret_parentheses_negative=interpret_parentheses_negative,
    ):
        if claim.get("unit") is not None:
            continue
        signed_value = claim.get("signed_value")
        if _is_finite_number(signed_value):
            values.add(float(signed_value))
    return values


def _collect_docs_unitless_signed_values(docs: Any) -> set[float]:
    """收集检索原文中没有显式单位的数字未换算带符号值。

    参数
    ----
    docs:
        ``ResearchState.docs`` 列表；每个元素为包含 ``text`` 字段的
        片段字典。

    返回
    ----
    set[float]
        所有片段 ``text`` 中无单位数字的未换算带符号值并集；非列表、
        空列表或没有有效文本时返回空集合。

    说明
    ----
    与 ``_collect_docs_numbers`` 一样，提取前先修复 PDF 表格拆开的
    “个百分点”片段，并启用表格括号负数解析，保证来源数字口径一致。
    """
    if not isinstance(docs, (list, tuple)) or not docs:
        return set()

    values: set[float] = set()
    for item in docs:
        if not isinstance(item, dict):
            continue
        text = item.get("text")
        if not isinstance(text, str) or not text:
            continue
        repaired_text = _repair_split_percentage_points(text)
        values |= _collect_text_unitless_signed_values(
            repaired_text,
            interpret_parentheses_negative=True,
        )
    return values


def _collect_allowed_unitless_signed_values(state: ResearchState) -> set[float]:
    """汇总允许参与未换算回退匹配的来源无单位数字。

    参数
    ----
    state:
        LangGraph 共享状态；读取 ``docs`` 与 ``question``。

    返回
    ----
    set[float]
        检索原文与用户问题中没有显式单位的数字未换算带符号值并集。

    说明
    ----
    只包含原文/问题来源，不包含工具结果；工具结果数值已有明确的结构化
    口径，继续走 ``_collect_allowed_numbers`` 的归一化匹配。
    """
    return (
        _collect_docs_unitless_signed_values(state.get("docs"))
        | _collect_text_unitless_signed_values(state.get("question"))
    )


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


def _matches_allowed_with_precision(
    answer_value: float,
    allowed_numbers: Iterable[float],
    precision_tolerance: float,
) -> bool:
    """判断答案数值是否命中来源数字，含答案展示精度的舍入容差。

    参数
    ----
    answer_value:
        答案数字归一化后的数值或未换算带符号值。
    allowed_numbers:
        全部可信来源数字组成的可迭代对象。
    precision_tolerance:
        答案书写精度半步换算到当前比较口径后的容差，例如答案 ``0.18``
        的半步为 ``0.005``；为 0 或非法时不启用舍入容差。

    返回
    ----
    bool
        原有严格容差 ``_values_match`` 命中，或与任一来源值之差的绝对值
        不超过 ``precision_tolerance`` 时返回 True；来源集合为空返回 False。

    说明
    ----
    只对答案本身写出的最后一位精度负责：四舍五入误差不会超过最后一位
    的一半（如 ``0.18`` 对应区间 ``[0.175, 0.185)``）。不修改全局
    ``_values_match`` 的相对/绝对容差，也不放宽超过半步范围。
    """
    if _matches_allowed(answer_value, allowed_numbers):
        return True

    if not _is_finite_number(precision_tolerance) or precision_tolerance <= 0:
        return False
    if not allowed_numbers:
        return False

    tolerance = float(precision_tolerance)
    return any(
        _is_finite_number(source_value)
        and abs(answer_value - float(source_value)) <= tolerance
        for source_value in allowed_numbers
    )


def _claim_matches_allowed(
    claim: dict[str, Any],
    allowed_numbers: Iterable[float],
    unitless_signed_values: Iterable[float],
) -> bool:
    """判断单个答案候选数字是否直接命中本轮证据。

    参数
    ----
    claim:
        ``_extract_raw_claims`` 返回的单个候选数字字典，使用
        ``normalized``、``unit``、``signed_value`` 与 ``precision_step``。
    allowed_numbers:
        工具结果、检索原文、用户问题中归一化后的允许数字集合。
    unitless_signed_values:
        检索原文与用户问题中没有显式单位的数字未换算带符号值集合。

    返回
    ----
    bool
        命中任意一条规则时返回 True：

        - 归一化数值 ``normalized`` 与 ``allowed_numbers`` 在严格容差或
          答案展示精度半步内匹配；
        - 答案数字带显式单位，且未换算带符号值 ``signed_value`` 与
          ``unitless_signed_values`` 在严格容差或答案展示精度半步内匹配
          （表头单位缺失回退）。

    说明
    ----
    回退匹配只在答案带单位且来源为无单位裸数字时启用，来源带显式单位
    时仍只按归一化数值比较，避免跨单位误匹配；严格容差沿用
    ``_values_match``，展示精度半步来自 claim 的 ``precision_step``。
    """
    precision_step_value = claim.get("precision_step")
    precision_step = (
        float(precision_step_value)
        if _is_finite_number(precision_step_value)
        and float(precision_step_value) >= 0
        else 0.0
    )

    normalized = claim.get("normalized")
    if _is_finite_number(normalized):
        normalized_precision = precision_step * _unit_scale(claim.get("unit"))
        if _matches_allowed_with_precision(
            float(normalized),
            allowed_numbers,
            normalized_precision,
        ):
            return True

    if claim.get("unit") is not None:
        signed_value = claim.get("signed_value")
        if _is_finite_number(signed_value) and _matches_allowed_with_precision(
            float(signed_value),
            unitless_signed_values,
            precision_step,
        ):
            return True
    return False


def _build_difference_candidates(values: Iterable[float]) -> set[float]:
    """由同一答案中已核实的数值两两做差，生成派生差值候选。

    参数
    ----
    values:
        同一答案中已直接通过校验的一组数值（按单位分组，使用未换算带符号值）。
        调用方只应传入已核实数字，不使用未核实或派生数字。

    返回
    ----
    set[float]
        所有两两差值 ``abs(a - b)`` 的集合；少于两个操作数时返回空集合。

    说明
    ----
    用于窄范围的派生差值校验：
    - 百分数（``%``）做差得到百分点候选（如 ``42.28% - 17.04% = 25.24``）；
    - 同单位金额数字做差得到同单位金额候选（如亏损额 ``85.92 - 64.20 =
      21.72`` 亿元）。
    只在同一答案已核实的少量数字间做差，不扫描全部证据数字组合，避免校验
    过度放松。
    """
    candidates_values = list(values)
    if len(candidates_values) < 2:
        return set()

    candidates: set[float] = set()
    for index, first in enumerate(candidates_values):
        for second in candidates_values[index + 1:]:
            candidates.add(abs(first - second))
    return candidates


def _is_derived_claim(
    claim: dict[str, Any],
    percent_point_candidates: Iterable[float],
    amount_candidates: dict[str, set[float]],
) -> bool:
    """判断未直接命中的数字能否由已核实数字的差值支撑。

    参数
    ----
    claim:
        ``_extract_raw_claims`` 返回的单个候选数字字典。
    percent_point_candidates:
        ``_build_difference_candidates`` 基于已核实 ``%`` 数字生成的百分点
        差值候选集合。
    amount_candidates:
        按金额单位分组的同单位差值候选字典，例如 ``{"亿元": {21.72, ...}}``。

    返回
    ----
    bool
        满足以下任一窄范围规则，且未换算带符号数值的绝对值与候选在容差内
        匹配时返回 True：

        - claim 单位为 ``个百分点`` / ``百分点``，匹配百分数差值候选；
        - claim 单位为允许的金额类单位，匹配该单位下的同单位金额差值候选。

        其他单位（如 ``%``、数量、倍数）或数值无效时返回 False。

    说明
    ----
    只接受窄范围派生：两个已核实百分数做差得到百分点，或两个已核实同单位
    金额数字做差得到同单位金额差。不使用派生数字继续派生，也不支持求和、
    乘积、比例等其他运算。
    """
    unit = claim.get("unit")
    if unit in _PERCENTAGE_POINT_UNITS:
        candidates = percent_point_candidates
    elif unit in _AMOUNT_DERIVED_UNITS:
        candidates = amount_candidates.get(unit) or set()
    else:
        return False

    signed_value = claim.get("signed_value")
    if not _is_finite_number(signed_value):
        return False

    magnitude = abs(float(signed_value))
    if not candidates:
        return False
    return any(
        _values_match(magnitude, candidate)
        for candidate in candidates
    )


def _check_numbers(state: ResearchState) -> list[str]:
    """对答案中的财务数字做回查并返回未通过的错误说明列表。

    参数
    ----
    state:
        LangGraph 共享状态；读取 ``answer``，并通过
        ``_collect_allowed_numbers`` 读取工具结果、检索原文和用户问题
        中的归一化允许数字，通过 ``_collect_allowed_unitless_signed_values``
        读取原文/问题中无单位数字的未换算带符号值。

    返回
    ----
    list[str]
        按答案中首次出现顺序排列的错误文案列表；每条文案包含答案里的
        原始数字写法。答案缺失、为空、没有候选财务数字或全部数字都
        找到依据时返回空列表。

    说明
    ----
    - 校验分为两阶段：先判断每个数字是否直接命中归一化依据或表头单位
      缺失回退；再用同一答案中已核实数字两两做差支撑窄范围派生值：
      ``%`` 数字差值支撑 ``个百分点``，同单位金额数字差值支撑同单位金额
      派生值；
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

    numeric_claims: list[tuple[dict[str, Any], float]] = []
    for claim in claims:
        normalized = claim.get("normalized")
        if not _is_finite_number(normalized):
            continue
        numeric_claims.append((claim, float(normalized)))
    if not numeric_claims:
        return []

    allowed_numbers = _collect_allowed_numbers(state)
    unitless_signed_values = _collect_allowed_unitless_signed_values(state)

    # 第一阶段：逐个判断是否直接命中；同时按单位收集已核实数字作为派生操作数。
    directly_grounded: list[bool] = []
    grounded_percent_values: list[float] = []
    grounded_amount_values: dict[str, list[float]] = {}
    for claim, _ in numeric_claims:
        matched = _claim_matches_allowed(
            claim,
            allowed_numbers,
            unitless_signed_values,
        )
        directly_grounded.append(matched)
        if not matched:
            continue

        unit = claim.get("unit")
        signed_value = claim.get("signed_value")
        if not _is_finite_number(signed_value):
            continue
        if unit in _PERCENT_UNITS:
            grounded_percent_values.append(float(signed_value))
        elif unit in _AMOUNT_DERIVED_UNITS:
            grounded_amount_values.setdefault(unit, []).append(
                float(signed_value)
            )

    percent_point_candidates = _build_difference_candidates(
        grounded_percent_values
    )
    amount_candidates = {
        unit: _build_difference_candidates(values)
        for unit, values in grounded_amount_values.items()
    }

    # 第二阶段：按答案中的出现顺序报告仍未被直接依据或派生差值支撑的数字；
    # 同一归一化数值只报告一次，保持原有错误顺序与去重行为。
    errors: list[str] = []
    reported_values: set[float] = set()
    for (claim, value), matched in zip(numeric_claims, directly_grounded):
        if value in reported_values:
            continue
        if matched:
            continue
        if _is_derived_claim(
            claim,
            percent_point_candidates,
            amount_candidates,
        ):
            continue

        reported_values.add(value)
        raw = claim.get("raw", "")
        errors.append(NUMBER_ERROR_TEMPLATE.format(raw=raw))

    return errors
