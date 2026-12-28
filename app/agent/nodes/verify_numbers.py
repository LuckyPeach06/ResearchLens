"""数字提取与单位归一：屏蔽非财务数字并提取候选财务数字。

本模块是 verify 数字回查的文本解析层，只做纯文本与纯数据处理：

1. 命中前把引用编号、日期、年份、页码、股票代码、行首序号、量词计数和
   doc_id 元数据替换为等长空格，避免误提取；
2. 用正则提取带可选正负号、千分位、小数、中文单位的候选数字；表格中
   用括号表示的负数（如 ``(1.7)``）会被识别为负值；
3. 根据单位把金额换算到元、数量换算到基础单位、百分数/百分点换算为小数；
   同时保留未换算的带符号数值 ``signed_value``，供无单位表格数字回退匹配；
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
#    Markdown 表格中的年份单元格（如“| 2020 |”）以及年份后跟冒号的写法
#    同样属于时间表述，一并屏蔽；
#    年份区间：2023—2025 年、2023-2025 年、2023至2025年等区间首尾年份
#    都属于时间表述，必须整体屏蔽，避免只屏蔽末尾年份导致起始年份被误判
#    为财务数字；
#    月份：单独的“1 月”“12 月”以及“2023 年 1 月至 4 月”中的月份数字属于
#    时间表述，不是财务数字，一并屏蔽；
# 4. 页码：第 42 页；
# 5. 股票代码：独立的 6 位数字（前后不能再是数字）；
#    常见指数名称中的数字（如“沪深300”“中证A500”“上证50”）也属于
#    名称标识而非财务数字，一并屏蔽；
# 6. 行首列表序号：1. 、2、 、3)，点号后不能紧跟数字以避免误伤小数 3.5；
# 7. 量词计数：5 只、3 家、2 条、5 项、2 位、3 个、1 步（不含“倍”）；
#    数字前不能紧跟数字或小数点，避免把“2.5 个百分点”错误切出“5 个”；
#    “个”后面若（允许换行/空白）紧跟“个百分点”，则不按量词屏蔽，避免
#    PDF 表格把“个百分点”拆到下一行时整段吞掉数字；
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
    re.compile(
        r"(?<!\d)(?:19|20)\d{2}\s*年?\s*"
        r"[-–—~～至到]\s*"
        r"(?:19|20)\d{2}\s*年?"
    ),
    re.compile(
        r"(?<!\d)(?:19|20)\d{2}(?=\s*(?:年|年度|\||｜|[:：]))"
    ),
    re.compile(r"(?<!\d)(?:0?[1-9]|1[0-2])\s*月(?:份)?"),
    re.compile(r"第\s*\d+\s*页"),
    re.compile(r"(?<!\d)\d{6}(?!\d)"),
    re.compile(
        r"(?:沪深|中证|上证|深证|创业板|科创)\s*A?\s*\d{2,4}(?![\d.])"
    ),
    re.compile(r"(?m)^\s*\d+(?:\.(?!\d)|[、)])\s*"),
    re.compile(
        r"(?<![\d.,])\d[\d,]*(?:\.\d+)?\s*(?:只|家|条|项|位|个(?!\s*百分点)|步)"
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

# PDF 表格/换行可能把“个百分点”拆成“个\n百分点”或“个 百分点”，
# 作为“个百分点”的别名放进单位正则；归一化时统一映射回“个百分点”。
_SPLIT_PERCENTAGE_POINT_PATTERN = r"个\s*百分点"

# 单位正则片段：拆开的“个百分点”别名 + 全部合法单位（按长度降序）用 | 连接。
_UNIT_PATTERN = "|".join(
    [
        _SPLIT_PERCENTAGE_POINT_PATTERN,
        *(re.escape(unit) for unit in _ALL_UNITS),
    ]
)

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

# 表格括号负数：半角/全角括号包裹数字，允许括号内带单位（如 ``(1.7%)``）。
# 仅当数字包含小数点或千分位逗号时才按负数处理，避免把“（1）”这类
# 章节/列表序号误判为 -1。
_PARENTHESIZED_NUMBER_RE = re.compile(
    rf"[（(]\s*"
    rf"(?P<number>\d[\d,]*(?:\.\d+)?)"
    rf"\s*(?:{_UNIT_PATTERN})?"
    rf"\s*[）)]"
)

# 方向词：用于在数字没有显式正负号时推断涨跌方向。
# “负增长”包含“增长”，匹配时按“结束位置更靠近数字、同位置优先更长词”
# 的规则选择最近的方向词，避免简单按负向优先或正向优先造成误判。
_NEGATIVE_DIRECTION_WORDS = ("下降", "减少", "下滑", "降低", "亏损", "负增长")
_POSITIVE_DIRECTION_WORDS = ("增长", "增加", "上升", "提高")

# 方向词向前回溯的字符数：只检查数字前的一小段上下文，避免整句中的其他
# 方向词干扰当前数字的符号判断。
_DIRECTION_CONTEXT_LENGTH = 8

# 亏损语境回溯上限与子句分隔符：当数字前短窗口内没有方向词时，若同一子句
# （没有被句号/逗号等分隔）且最多 40 个字符内出现“亏损”，说明正数幅度表示
# 亏损额，例如“净亏损额由 2024 年的 85.92 亿元收窄至 2025 年的 64.20 亿元”。
_LOSS_CONTEXT_LOOKBACK = 40
_CLAUSE_DELIMITERS = "。；;，,\n"

# 表格拆行修复窗口：方向词 + 数字 + “个” 之后该字符数内出现“百分点”时，
# 认为是 PDF 表格抽列把“个百分点”拆到别的列/行，需要把单位补回数字后面。
_SPLIT_UNIT_LOOKAHEAD_WINDOW = 120

# 匹配被 PDF 表格拆开的“方向词 + 数字 + 个 ... 百分点”片段；
# 仅匹配“数字 + 个”本体，后面通过前瞻确认窗口内存在“百分点”。
_SPLIT_PERCENTAGE_POINT_REPAIR_RE = re.compile(
    rf"(?P<direction>增加|减少|下降|上升|提高|降低|增长|下滑)"
    rf"\s*"
    rf"(?P<number>\d[\d,]*(?:\.\d+)?)"
    rf"\s*个(?!\s*百分点)"
    rf"(?=[\s\S]{{0,{_SPLIT_UNIT_LOOKAHEAD_WINDOW}}}?百分点)"
)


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
        规范化后的单位：全角 ``％`` 统一为半角 ``%``；被换行/空白拆开的
        ``个\\s*百分点`` 统一为 ``个百分点``；其他合法单位原样返回；
        无单位时返回 None。
    """
    if not unit:
        return None
    normalized = unit.strip()
    if normalized in ("％", "%"):
        return "%"
    if re.fullmatch(r"个\s*百分点", normalized):
        return "个百分点"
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


def _has_loss_context(prefix: str) -> bool:
    """判断数字前的前缀在同一子句内是否出现“亏损”语境。

    参数
    ----
    prefix:
        数字起始位置之前的一段原文文本（通常已按回溯上限截断）。

    返回
    ----
    bool
        最后一个句号/分号/逗号/换行之后的子句（最多回溯 40 个字符）中出现
        “亏损”时返回 True；否则返回 False。

    说明
    ----
    中文财务表述常用“净亏损额 64.20 亿元”“亏损额由 85.92 亿元收窄至
    64.20 亿元”把亏损金额写成正数幅度，而工具结果中的净利润/亏损为负值。
    这里只作为方向词缺失时的补充判断：若短窗口已有方向词，仍以方向词为准；
    若同一子句没有“亏损”，不会把普通正数翻成负数，避免跨越逗号影响其他数字。
    """
    if not isinstance(prefix, str) or not prefix:
        return False

    clause = prefix
    for delimiter in _CLAUSE_DELIMITERS:
        index = clause.rfind(delimiter)
        if index != -1:
            clause = clause[index + 1:]
    clause = clause[-_LOSS_CONTEXT_LOOKBACK:]
    return "亏损" in clause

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
    按 ``_MASK_PATTERNS`` 的顺序依次替换：引用编号 → 日期 → 年份 → 月份 →
    页码 → 股票代码 → 指数名称 → 行首列表序号 → 量词计数；量词规则
    不会屏蔽后面紧跟（允许换行/空白）“个百分点”的“个”片段。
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


def _repair_split_percentage_points(text: str) -> str:
    """修复 PDF 表格把“个百分点”拆到其他列/行时的文档原文片段。

    参数
    ----
    text:
        年报原文 chunk 文本；非字符串或为空时原样返回空字符串。

    返回
    ----
    str
        将“方向词 + 数字 + 个”且后续窗口内存在“百分点”的片段，替换为
        连续的“方向词 + 数字 + 个百分点”后的文本。

    说明
    ----
    - 真实年报表格抽取结果可能类似 ``下降0.79个 14.52 14.88\\n(%) 百分点``，
      “个”与“百分点”之间隔着其他列的数字；仅靠正则允许空白无法相邻匹配；
    - 本函数只用于文档原文的数字收集（``_collect_docs_numbers``），
      不用于答案文本，因此不保证 ``start`` 位置对齐；
    - 替换只改写“方向词 + 数字 + 个”这一小段，保留其余原文与其他数字，
      避免丢失表格中的其他数值。
    """
    if not isinstance(text, str) or not text:
        return text or ""
    return _SPLIT_PERCENTAGE_POINT_REPAIR_RE.sub(
        lambda match: (
            f"{match.group('direction')}{match.group('number')}个百分点"
        ),
        text,
    )


def _find_parenthesized_negative_starts(masked_text: str) -> set[int]:
    """找出表格中带括号负数的数字起始下标。

    参数
    ----
    masked_text:
        已经过 ``_mask_non_financial_text`` 处理的文本；长度与原文一致，
        下标仍可对齐原文。

    返回
    ----
    set[int]
        被半角/全角括号包裹、且数字包含小数点或千分位逗号的候选数字
        起始下标集合；``（1）`` 这类无小数整数序号不进入集合。

    说明
    ----
    年报表格常用 ``(1.7)`` / ``（1.7）`` 表示 -1.7；括号内允许带可选单位
    （如 ``(1.7%)``）。这里只记录下标，具体符号在提取时按是否包含显式
    正负号、括号负号和方向词统一决定。
    """
    starts: set[int] = set()
    for match in _PARENTHESIZED_NUMBER_RE.finditer(masked_text):
        number_text = match.group("number")
        # 仅对带小数或千分位逗号的数字按负数处理，避免把章节序号“（1）”
        # 或普通括号说明误判成负一。
        if "." not in number_text and "," not in number_text:
            continue
        starts.add(match.start("number"))
    return starts


def _extract_raw_claims(
    text: str,
    *,
    interpret_parentheses_negative: bool = False,
) -> list[dict[str, Any]]:
    """从文本中提取候选财务数字并归一化为可比较的数值。

    参数
    ----
    text:
        答案或证据文本；传入 None 或空字符串时返回空列表。
    interpret_parentheses_negative:
        是否把表格括号包裹的小数/千分位数字识别为负数，默认 False。
        只在提取年报等检索原文时置为 True；答案正文中的 ``（294,916百万元）``
        这类解释性括号不应被当成负数，因此默认不启用。

    返回
    ----
    list[dict[str, Any]]
        按出现顺序排列的候选数字列表，每条包含：

        - ``raw``：匹配到的原文片段（去除首尾空白）；
        - ``value``：去掉千分位后的浮点数值，保留显式正负号；启用
          ``interpret_parentheses_negative`` 时表格括号数字会转为负值；
        - ``unit``：规范化后的单位（全角 ``％`` 已转为 ``%``，
          ``个\\s*百分点`` 已转为 ``个百分点``）；无单位为 None；
        - ``start``：在原文中的起始字符下标；
        - ``signed_value``：结合显式符号、括号负号或方向词后的**未换算**
          带符号数值；
        - ``precision_step``：答案书写精度最后一位的一半（展示单位，正数），
          例如 ``0.18`` → ``0.005``、``0.1849`` → ``0.00005``；用于 verify
          判断合理四舍五入；
        - ``normalized``：归一化后的可比数值。金额换算到元、数量换算到
          各基础单位、百分数/百分点换算为小数；没有显式正负号时结合
          数字前的方向词决定正负号，有显式符号或括号负号时以它们为准。

    说明
    ----
    - 提取前先调用 ``_mask_non_financial_text`` 屏蔽非财务数字；
    - 原始片段 ``raw`` 从原文按相同下标切片得到，因为屏蔽替换保持了
      文本长度不变；
    - 方向词只影响 ``signed_value`` / ``normalized``，``value`` 保留数字
      本身的符号（显式符号与表格括号负号除外）；短窗口没有方向词时，若同一
      子句内出现“亏损”语境，正数幅度按亏损额转为负值。
    """
    if not isinstance(text, str) or not text:
        return []

    masked = _mask_non_financial_text(text)
    if not masked:
        return []

    negative_parenthesized_starts = (
        _find_parenthesized_negative_starts(masked)
        if interpret_parentheses_negative
        else set()
    )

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

        # 表格括号负数：值与显式负号一样直接带负号，且优先于方向词。
        is_parenthesized_negative = start in negative_parenthesized_starts
        if is_parenthesized_negative:
            value = -abs(value)

        unit = _normalize_unit(match.group("unit"))

        # 1. 决定带符号的未换算数值：
        #    显式正负号 > 表格括号负号 > 数字前一小段上下文中的方向词 >
        #    同子句“亏损”语境（无方向词时才生效）。
        if sign in ("+", "-"):
            signed_value = value
        elif is_parenthesized_negative:
            signed_value = -abs(value)
        else:
            prefix = text[
                max(0, start - _DIRECTION_CONTEXT_LENGTH):start
            ]
            direction = _detect_direction_sign(prefix)
            if direction == -1:
                signed_value = -abs(value)
            elif direction == 1:
                signed_value = abs(value)
            elif _has_loss_context(
                text[max(0, start - _LOSS_CONTEXT_LOOKBACK):start]
            ):
                # 亏损额/净亏损语境下，正数幅度对应负向净利润。
                signed_value = -abs(value)
            else:
                signed_value = value

        # 2. 按单位倍率归一化：金额到元、数量到基础单位、百分数到小数。
        normalized = signed_value * _unit_scale(unit)

        # 3. 计算答案书写精度最后一位的一半（展示单位），用于 verify 对
        #    合理四舍五入的容差判断：0.18 → 0.005，0.1849 → 0.00005。
        cleaned_number = number_text.replace(",", "")
        decimal_places = (
            len(cleaned_number.split(".", 1)[1])
            if "." in cleaned_number
            else 0
        )
        precision_step = 0.5 * (10 ** -decimal_places)

        claims.append(
            {
                "raw": raw,
                "value": value,
                "unit": unit,
                "start": start,
                "signed_value": signed_value,
                "precision_step": precision_step,
                "normalized": normalized,
            }
        )

    return claims
