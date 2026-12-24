"""数字提取与单位归一：屏蔽非财务数字并提取候选财务数字。

本模块是 verify 数字回查的文本解析层，只做纯文本与纯数据处理：

1. 命中前把引用编号、日期、年份、页码、股票代码、行首序号、量词计数和
   doc_id 元数据替换为等长空格，避免误提取；
2. 用正则提取带可选正负号、千分位、小数、中文单位的候选数字；
3. 根据单位把金额换算到元、数量换算到基础单位、百分数/百分点换算为小数；
4. 数字没有显式符号时，结合前文最近的方向词推断正负号。

依据来源收集、容差匹配与校验入口分别在 ``verify_grounding``、``verify_citations``
和 ``verify`` 模块中实现。
"""

from __future__ import annotations

import math
import re
from typing import Any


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
