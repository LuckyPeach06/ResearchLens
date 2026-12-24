"""Verify 节点：数字回查与引用校验工具。

本模块用于答案事实校验：在答案返回给用户前，检查答案中的财务数字是否有
工具结果/检索证据/用户问题依据，并检查答案中的引用编号及其对应的
``doc_id/page`` 是否来自本次检索结果，拦截编造数字与无效引用。

当前模块包含的能力：

1. **屏蔽非财务数字**：在提取前把引用编号、日期、年份、页码、股票代码、
   行首列表序号和量词计数等不参与数字核对的片段替换为等长空格，既避免
   误提取，也保证字符位置与原文一一对应；
2. **提取候选数字**：用正则提取带可选正负号、千分位、小数以及中文单位的
   数字，形成统一的 claim 结构；
3. **归一化**：根据单位把金额换算到“元”、数量换算到各基础单位、百分数/
   百分点换算为小数；数字前没有显式符号时，结合“下降/增长”等方向词推断
   正负号，得到可直接比较的 ``normalized`` 值；
4. **收集依据数字**：从工具返回值递归收集数值，并复用提取与归一化规则
   从检索原文和用户问题中收集数字，形成数字回查的允许集合；
5. **容差匹配与错误生成**：按相对误差 1% 与绝对误差兜底判断答案数字
   是否在允许集合中找到依据，未匹配的数字生成去重后的错误说明；
6. **引用校验**：提取答案中的引用编号，检查编号是否在本次 ``citations``
   范围内，并核对引用对应的 ``(doc_id, page)`` 是否真实存在于本次
   ``docs`` 检索结果中；
7. **校验节点入口**：``verify(state)`` 汇总数字回查与引用校验结果，
   写入 ``verify_passed / verify_errors / retry_target``，供条件路由判断
   是否需要重试。

设计约定
--------
- 提取阶段不修改原文语义，``raw`` 字段始终能从原文按 ``start`` 还原；
- 单位按长度降序匹配，避免“亿元”被拆成“元”、“亿吨”被拆成“吨”；
- 工具结果只认 ``result`` 字段中的数值，不把 ``args``、耗时、日期字符串
  或公式文本当作事实依据；
- 本模块只做纯文本与纯数据处理，不访问数据库、检索服务或网络。
"""

from __future__ import annotations

import math
import re
from collections.abc import Iterable
from typing import Any

from app.agent.state import ResearchState


__all__ = ["verify"]


# ---------------------------------------------------------------------------
# 非财务数字屏蔽规则
# ---------------------------------------------------------------------------

# 需要从答案文本中屏蔽掉的非财务数字模式。按顺序逐条替换为等长空格：
# 1. 引用编号：[1]、[1][2]、[1,2] 这类由数字、逗号、连字符组成的方括号标记；
# 2. 日期：2025-12-31、2025/12/31、2025年12月31日；
# 3. 年份：2025年、2025 年、2025年度 中的四位年份数字（仅屏蔽数字部分）；
# 4. 页码：第 42 页；
# 5. 股票代码：独立的 6 位数字（前后不能再是数字）；
# 6. 行首列表序号：1. 、2、 、3)，点号后不能紧跟数字以避免误伤小数 3.5；
# 7. 量词计数：5 只、3 家、2 条、5 项、2 位、3 个、1 步（不含“倍”）；
#    数字前不能紧跟数字或小数点，避免把“2.5 个百分点”错误切出“5 个”；
#    “个”不匹配“个百分点”的前缀，避免把比率单位误当量词计数；
# 8. 引用元数据中的 doc_id（如“doc_id: 1225064293”），是文档标识而非
#    财务数字，需要连同标签一起屏蔽。
_MASK_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\[[\d,\-\s]+\]"),
    re.compile(
        r"(?<!\d)"
        r"(?:19|20)\d{2}"
        r"(?:[-/](?:0?[1-9]|1[0-2])[-/](?:0?[1-9]|[12]\d|3[01])"
        r"|年\s*(?:0?[1-9]|1[0-2])\s*月\s*(?:0?[1-9]|[12]\d|3[01])\s*日)"
        r"(?!\d)"
    ),
    re.compile(r"(?<!\d)(?:19|20)\d{2}(?=\s*(?:年|年度))"),
    re.compile(r"第\s*\d+\s*页"),
    re.compile(r"(?<!\d)\d{6}(?!\d)"),
    re.compile(r"(?m)^\s*\d+(?:\.(?!\d)|[、)])\s*"),
    re.compile(
        r"(?<![\d.,])\d[\d,]*(?:\.\d+)?\s*(?:只|家|条|项|位|个(?!百分点)|步)"
    ),
    re.compile(r"(?i)doc_id\s*[:：]\s*\d+"),
)


# ---------------------------------------------------------------------------
# 单位词表与换算倍率
# ---------------------------------------------------------------------------

# 金额单位 → 换算到“元”的倍率。
_AMOUNT_UNIT_SCALE: dict[str, float] = {
    "元": 1.0,
    "十元": 1e1,
    "百元": 1e2,
    "千元": 1e3,
    "万元": 1e4,
    "十万元": 1e5,
    "百万元": 1e6,
    "千万元": 1e7,
    "亿元": 1e8,
    "十亿元": 1e9,
    "百亿元": 1e10,
    "千亿元": 1e11,
    "万亿元": 1e12,
}

# 数量单位（吨类 / 股类 / 手类）→ 各自基础单位的倍率。
# 注意：手和股之间不做换算，各自按中文前缀缩放。
_VOLUME_UNIT_SCALE: dict[str, float] = {
    # 吨类
    "吨": 1.0,
    "十吨": 1e1,
    "百吨": 1e2,
    "千吨": 1e3,
    "万吨": 1e4,
    "十万吨": 1e5,
    "百万吨": 1e6,
    "千万吨": 1e7,
    "亿吨": 1e8,
    # 股类
    "股": 1.0,
    "十股": 1e1,
    "百股": 1e2,
    "千股": 1e3,
    "万股": 1e4,
    "十万股": 1e5,
    "百万股": 1e6,
    "千万股": 1e7,
    "亿股": 1e8,
    # 手类
    "手": 1.0,
    "十手": 1e1,
    "百手": 1e2,
    "千手": 1e3,
    "万手": 1e4,
    "十万手": 1e5,
    "百万手": 1e6,
    "千万手": 1e7,
    "亿手": 1e8,
}

# 比率类单位 → 换算倍率：百分数/百分点除以 100 转为小数，倍数不换算。
_RATIO_UNIT_SCALE: dict[str, float] = {
    "%": 0.01,
    "％": 0.01,
    "个百分点": 0.01,
    "百分点": 0.01,
    "倍": 1.0,
}

# 统一换算表：单位 → 倍率；合并金额、数量与比率三类单位。
_UNIT_SCALE: dict[str, float] = {
    **_AMOUNT_UNIT_SCALE,
    **_VOLUME_UNIT_SCALE,
    **_RATIO_UNIT_SCALE,
}

# 全部支持的单位；按长度降序排列，保证正则 alternation 优先匹配最长单位，
# 避免“亿元”被拆成“元”、“亿吨”被拆成“吨”。
_ALL_UNITS = sorted(_UNIT_SCALE, key=len, reverse=True)

# 单位正则片段：由全部合法单位按长度降序用 | 连接。
_UNIT_PATTERN = "|".join(re.escape(unit) for unit in _ALL_UNITS)

# 候选“数字 + 可选单位”正则。各部分含义：
#   (?<![\d.,])    前面不能是数字、点或逗号，避免从 1,234 中间切出 234；
#   (?P<sign>[+-])? 可选正负号，后面记入 value；
#   \d[\d,]*       整数部分，允许千分位逗号；
#   (?:\.\d+)?     可选小数部分；
#   \s*            数字与单位之间允许空白，如“2,949.16 亿元”；
#   (?P<unit>...)  可选单位，按长度降序优先匹配最长单位。
_CLAIM_RE = re.compile(
    rf"(?<![\d.,])"
    rf"(?P<sign>[+-])?"
    rf"(?P<number>\d[\d,]*(?:\.\d+)?)"
    rf"\s*"
    rf"(?P<unit>{_UNIT_PATTERN})?"
)

# 方向词：用于在数字没有显式正负号时推断涨跌方向。
# “负增长”包含“增长”，匹配时按“结束位置更靠近数字、同位置优先更长词”
# 的规则选择最近的方向词，避免简单按负向优先或正向优先造成误判。
_NEGATIVE_DIRECTION_WORDS = ("下降", "减少", "下滑", "降低", "亏损", "负增长")
_POSITIVE_DIRECTION_WORDS = ("增长", "增加", "上升", "提高")

# 方向词向前回溯的字符数：只检查数字前的一小段上下文，避免整句中的其他
# 方向词干扰当前数字的符号判断。
_DIRECTION_CONTEXT_LENGTH = 8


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
# 基础转换与提取函数
# ---------------------------------------------------------------------------

def _normalize_unit(unit: str | None) -> str | None:
    """规范化匹配到的单位文本。

    参数
    ----
    unit:
        正则匹配到的单位字符串；可能为 None（数字后没有单位）。

    返回
    ----
    str | None
        规范化后的单位：全角 ``％`` 统一为半角 ``%``；其他合法单位原样
        返回；无单位时返回 None。
    """
    if not unit:
        return None
    normalized = unit.strip()
    if normalized in ("％", "%"):
        return "%"
    return normalized


def _to_float(number_text: str, sign: str | None) -> float | None:
    """把带千分位的数字文本转换为浮点数并应用显式正负号。

    参数
    ----
    number_text:
        正则匹配到的数字部分，可能包含千分位逗号与小数部分。
    sign:
        匹配到的显式正负号（``"-"`` / ``"+"`` / None）。

    返回
    ----
    float | None
        转换成功时返回带符号的浮点数；数字文本为空或无法转换时返回 None。

    说明
    ----
    ``sign`` 为 ``"-"`` 时对数值取负；``"+"`` 与无符号都保持正值。
    """
    cleaned = number_text.replace(",", "").strip()
    if not cleaned:
        return None
    try:
        value = float(cleaned)
    except (TypeError, ValueError):
        return None
    if sign == "-":
        value = -value
    return value


def _unit_scale(unit: str | None) -> float:
    """根据单位返回换算倍率。

    参数
    ----
    unit:
        已规范化或原始的单位字符串；可能为 None。

    返回
    ----
    float
        换算倍率。无单位或不在换算表中的单位返回 1.0，表示不换算。
    """
    normalized = _normalize_unit(unit)
    if normalized is None:
        return 1.0
    return _UNIT_SCALE.get(normalized, 1.0)


def _detect_direction_sign(prefix: str) -> int | None:
    """根据数字前的上下文判断涨跌方向对应的符号。

    参数
    ----
    prefix:
        数字起始位置之前的一小段原文文本（不含数字本身）。

    返回
    ----
    int | None
        ``-1``：最近的方向词是下降/亏损类；``1``：最近的方向词是增长/
        上升类；``None``：没有方向词，保持原符号。

    说明
    ----
    - 只考虑方向词的结束位置离数字最近的一次出现，避免“成本下降但营收
      增长 2%”被前面的“下降”干扰；
    - 两次出现结束位置相同时优先更长的词，因此“负增长”会判定为负向，
      而不会被内部的“增长”误判为正向。
    """
    best: tuple[int, int, int] | None = None  # (结束位置, 是否负向, 词长)
    for is_negative, words in (
        (1, _NEGATIVE_DIRECTION_WORDS),
        (0, _POSITIVE_DIRECTION_WORDS),
    ):
        for word in words:
            index = prefix.rfind(word)
            if index == -1:
                continue
            candidate = (index + len(word), is_negative, len(word))
            if best is None:
                best = candidate
            elif candidate[0] > best[0]:
                best = candidate
            elif candidate[0] == best[0] and candidate[2] > best[2]:
                best = candidate
    if best is None:
        return None
    return -1 if best[1] == 1 else 1

def _mask_non_financial_text(text: str) -> str:
    """把文本中的非财务数字片段替换为等长空格。

    参数
    ----
    text:
        答案或证据文本；传入 None 或空字符串时返回空字符串。

    返回
    ----
    str
        长度与输入相同、所有非财务数字片段被空格替换后的文本。
        保持长度不变是为了让 ``start`` 位置可以直接对齐回原文。

    说明
    ----
    按 ``_MASK_PATTERNS`` 的顺序依次替换：引用编号 → 日期 → 年份 →
    页码 → 股票代码 → 行首列表序号 → 量词计数。
    """
    if not isinstance(text, str) or not text:
        return text or ""

    masked = text
    for pattern in _MASK_PATTERNS:
        masked = pattern.sub(
            lambda match: " " * (match.end() - match.start()),
            masked,
        )
    return masked


def _extract_raw_claims(text: str) -> list[dict[str, Any]]:
    """从文本中提取候选财务数字并归一化为可比较的数值。

    参数
    ----
    text:
        答案或证据文本；传入 None 或空字符串时返回空列表。

    返回
    ----
    list[dict[str, Any]]
        按出现顺序排列的候选数字列表，每条包含：

        - ``raw``：匹配到的原文片段（去除首尾空白）；
        - ``value``：去掉千分位后的浮点数值，保留显式正负号；
        - ``unit``：规范化后的单位（全角 ``％`` 已转为 ``%``）；无单位为 None；
        - ``start``：在原文中的起始字符下标；
        - ``normalized``：归一化后的可比数值。金额换算到元、数量换算到
          各基础单位、百分数/百分点换算为小数；没有显式正负号时结合
          数字前的方向词决定正负号，有显式符号时以显式符号为准。

    说明
    ----
    - 提取前先调用 ``_mask_non_financial_text`` 屏蔽非财务数字；
    - 原始片段 ``raw`` 从原文按相同下标切片得到，因为屏蔽替换保持了
      文本长度不变；
    - 方向词只影响归一化值的正负号，``value`` 始终保留数字本身的符号。
    """
    if not isinstance(text, str) or not text:
        return []

    masked = _mask_non_financial_text(text)
    if not masked:
        return []

    claims: list[dict[str, Any]] = []
    for match in _CLAIM_RE.finditer(masked):
        start = match.start()
        end = match.end()
        # 屏蔽只把字符替换为空格、不改变长度，因此可以直接按相同下标
        # 从原文切出 raw，保证展示和错误提示里保留原始写法。
        raw = text[start:end].strip()
        if not raw:
            continue

        number_text = match.group("number")
        sign = match.group("sign")
        value = _to_float(number_text, sign)
        if value is None:
            continue
        unit = _normalize_unit(match.group("unit"))

        # 1. 决定带符号的数值：显式正负号优先，没有显式符号时用数字前
        #    一小段上下文中的方向词推断涨跌方向。
        if sign in ("+", "-"):
            signed_value = value
        else:
            prefix = text[
                max(0, start - _DIRECTION_CONTEXT_LENGTH):start
            ]
            direction = _detect_direction_sign(prefix)
            if direction == -1:
                signed_value = -abs(value)
            elif direction == 1:
                signed_value = abs(value)
            else:
                signed_value = value

        # 2. 按单位倍率归一化：金额到元、数量到基础单位、百分数到小数。
        normalized = signed_value * _unit_scale(unit)

        claims.append(
            {
                "raw": raw,
                "value": value,
                "unit": unit,
                "start": start,
                "normalized": normalized,
            }
        )

    return claims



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


def verify(state: ResearchState) -> dict[str, Any]:
    """校验节点入口：执行数字回查与引用校验并写入校验结果。

    参数
    ----
    state:
        LangGraph 共享状态；读取 ``answer``、``tool_results``、``docs``、
        ``citations`` 和 ``question`` 进行数字回查与引用校验。

    返回
    ----
    dict[str, Any]
        增量状态字典，固定包含三个字段：

        - ``verify_passed``：数字回查与引用校验均无错误时为 True；
        - ``verify_errors``：本次校验发现的问题列表，通过时为空列表；
        - ``retry_target``：失败后的重试目标。数字错误需要回到
          ``"act"`` 重新取数；引用错误需要回到 ``"retrieve"`` 重新检索，
          两者同时存在时优先回 ``"retrieve"``（该路径后续也会经过 act）；
          通过时为空字符串。

    说明
    ----
    - 不修改传入的 state，不调用工具或检索服务；
    - ``answer`` 缺失或没有财务数字时数字回查通过；
    - 校验错误会传给路由函数 ``route_after_verify`` 决定重试或终止。
    """
    number_errors = _check_numbers(state)
    citation_errors = _check_citations(state)
    errors = [*number_errors, *citation_errors]

    if errors:
        # 引用问题需要重新检索，且 retrieve 之后仍会经过 act；数字问题
        # 只需回到 act 重新取数。两类错误并存时优先走 retrieve。
        retry_target = "retrieve" if citation_errors else "act"
        return {
            "verify_passed": False,
            "verify_errors": errors,
            "retry_target": retry_target,
        }

    return {
        "verify_passed": True,
        "verify_errors": [],
        "retry_target": "",
    }
