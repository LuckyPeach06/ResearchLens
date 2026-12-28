"""参数解析节点：把自然语言问题解析为结构化工具参数。

节点位于 planner 之后、retrieve/act 之前，负责把用户问题里的公司、年份/
报告期、指标和筛选条件抽取为结构化字段，并写入共享状态：

1. ``code / codes``：从问题中识别股票代码或股票池公司名称；
2. ``time_scope``：解析显式年份/报告期，未指定时间时按投研默认口径取
   最新年报期，并在 ``assumption`` 中记录口径说明；趋势问题支持显式区间、
   近 N 年、上市以来/历年等开放年份与默认最近 3 个年报期；筛选、回测执行
   与因子查询不套用趋势/默认年报期；
3. ``plan``：给 planner 生成的 ``act`` 步骤补齐 ``args``（``get_financials``、
   ``calc_metrics``、``calc_metrics_series``、``screen_stocks``、``calc_factors``、
   ``calc_factor_panel``、``run_factor_backtest``），供 act 节点直接调用工具；
   因子别名、``前N只`` 持仓数量与回测日期范围会被解析为对应参数；多公司
   问题会把 ``get_financials`` / ``calc_metrics`` / ``calc_metrics_series``
   按公司展开为多个 act 步骤，每个步骤带各自的公司 ``code``。

当前实现采用确定性规则解析，不调用 LLM；无法识别的字段保持缺失，
由后续工具参数校验失败后在 act 节点记录并降级。
"""

from __future__ import annotations

import logging
import re
from copy import deepcopy
from datetime import date, timedelta
from typing import Any

import duckdb

from app.agent.state import PlanStep, ResearchState, TimeScope
from app.data.db import open_existing_db
from app.data.pool import STOCK_ALIASES, STOCK_POOL
from app.tools.metrics import SUPPORTED_METRICS


logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# 常量与匹配规则
# ---------------------------------------------------------------------------

# 指标中文/英文别名到工具层标准指标名的映射。
_METRIC_ALIAS_MAP: dict[str, str] = {
    "roe": "roe",
    "净资产收益率": "roe",
    "gross_margin": "gross_margin",
    "毛利率": "gross_margin",
    "revenue_yoy": "revenue_yoy",
    "营收同比": "revenue_yoy",
    "营业收入同比": "revenue_yoy",
    "收入同比": "revenue_yoy",
    "profit_yoy": "profit_yoy",
    "净利润同比": "profit_yoy",
    "利润同比": "profit_yoy",
    "pe": "pe",
    "市盈率": "pe",
    "pb": "pb",
    "市净率": "pb",
}

# 以小数口径存储的比率类指标；用户写百分数时需要除以 100。
_RATIO_METRICS = frozenset(
    {
        "roe",
        "gross_margin",
        "revenue_yoy",
        "profit_yoy",
    }
)

# 因子中文/英文别名到工具层标准因子名的映射。
_FACTOR_ALIAS_MAP: dict[str, str] = {
    "动量因子": "momentum",
    "动量": "momentum",
    "momentum": "momentum",
    "价值因子": "value",
    "价值": "value",
    "value": "value",
    "质量因子": "quality",
    "质量": "quality",
    "quality": "quality",
    "净资产收益率": "quality",
    "roe": "quality",
}

# 支持的因子工具列表：用于判断 backtest 意图下的计划是否走回测或因子查询。
_FACTOR_TOOLS = frozenset({"calc_factors", "calc_factor_panel"})

# 回测日期范围相关正则：显式日期区间、年份区间、近/过去 N 年、单一年份。
_DATE_RANGE_RE = re.compile(
    r"(?P<start>\d{4}-\d{2}-\d{2})\s*(?:到|至|~|～|—|–)\s*"
    r"(?P<end>\d{4}-\d{2}-\d{2})"
)
_BACKTEST_YEAR_RANGE_RE = re.compile(
    r"(?<!\d)(?P<start>(?:19|20)\d{2})\s*年?\s*"
    r"(?:到|至|-|—|–|~|～)\s*"
    r"(?P<end>(?:19|20)\d{2})\s*年?"
)
_BACKTEST_RECENT_YEARS_RE = re.compile(
    r"(?:近|过去)\s*(?P<years>\d+)\s*年"
)
_BACKTEST_SINGLE_YEAR_RE = re.compile(
    r"(?<!\d)(?P<year>(?:19|20)\d{2})\s*年"
)

# 支持按公司展开为多个 act 步骤的工具：它们都以单公司 code 为必需参数。
# 多公司问题会为每家公司复制一份步骤，各自填入对应 code，由 act 顺序执行。
_MULTI_COMPANY_TOOLS = frozenset(
    {"get_financials", "calc_metrics", "calc_metrics_series"}
)

# 筛选比较词到工具层比较符的映射。
_OPERATOR_MAP: dict[str, str] = {
    "大于等于": ">=",
    "不小于": ">=",
    "不低于": ">=",
    "不少于": ">=",
    "大于": ">",
    "高于": ">",
    "超过": ">",
    "多于": ">",
    "小于等于": "<=",
    "不大于": "<=",
    "不超过": "<=",
    "不高于": "<=",
    "小于": "<",
    "低于": "<",
    "不足": "<",
    "少于": "<",
    "不等于": "!=",
    "等于": "==",
    ">=": ">=",
    "<=": "<=",
    "==": "==",
    "!=": "!=",
    "≥": ">=",
    "≤": "<=",
    ">": ">",
    "<": "<",
}

# 后缀比较词到工具层比较符的映射，如“10% 以上”“20 以下”。
_SUFFIX_OPERATOR_MAP: dict[str, str] = {
    "以上": ">=",
    "以下": "<=",
    "以内": "<=",
}

def _build_company_mentions() -> list[tuple[str, str]]:
    """构造公司名称/简称到股票代码的匹配列表。

    返回
    ----
    list[tuple[str, str]]
        ``(匹配词, 股票代码)`` 列表，包含股票池公司全称与受控简称，并按
        匹配词长度降序排列。

    说明
    ----
    - 长名称优先匹配，避免“贵州茅台”被“茅台”等短简称提前切分；
    - 简称来自 ``STOCK_ALIASES``，只做精确子串匹配，不做拼音或模糊匹配；
    - 解析时配合已占用字符区间判断，短简称不会与完整名称或股票代码重复命中。
    """
    mentions: list[tuple[str, str]] = [
        (item["name"], item["code"]) for item in STOCK_POOL
    ]
    mentions.extend(
        (alias, code) for alias, code in STOCK_ALIASES.items()
    )
    mentions.sort(key=lambda pair: len(pair[0]), reverse=True)
    return mentions


# 股票池公司名称与常用简称，按匹配词长度降序匹配，避免短名称抢占长名称。
_COMPANY_MENTIONS_BY_LENGTH = _build_company_mentions()

# 6 位股票代码。
_STOCK_CODE_RE = re.compile(r"(?<!\d)(\d{6})(?!\d)")

# 显式年份（四位数字）与年份后允许出现的年份/报告类型关键词。
_YEAR_RE = re.compile(r"(?<!\d)((?:19|20)\d{2})(?!\d)")
_YEAR_CONTEXT_RE = re.compile(r"\s*(?:年度|年|一季报|第一季度|半年报|中报|三季报|第三季度|季报|年报)")

# 区间、近 N 年、开放年份范围的写法：
# - 2020-2025 / 2020 年至 2025 年；
# - 近 5 年 / 最近5年 / 过去三年（支持中文数字）；
# - 上市以来 / 历年 / 所有年份 / 全部年度 / 每年等。
_YEAR_RANGE_RE = re.compile(
    r"(?<!\d)(?P<start>(?:19|20)\d{2})\s*年?\s*"
    r"(?:到|至|-|—|–|~|～)\s*"
    r"(?P<end>(?:19|20)\d{2})\s*年?"
)
_RECENT_YEARS_RE = re.compile(
    r"(?:近|最近|过去)\s*(?P<years>\d+|[一二两三四五六七八九十]+)\s*年"
)
_TREND_OPEN_RE = re.compile(r"上市以来|所有年份|全部年度|所有年度|历年|各年度?|每年")

# 单次趋势查询最多展示的年报期数，与 calc_metrics_series 的上限保持一致。
MAX_TREND_PERIODS = 12

# 趋势题型关键词：出现在问题中时，即使没有显式年份，也默认按最近 3 个
# 年报期做趋势分析；避免使用过宽的“变化”一词，以防把单期同比问题误判
# 成多年趋势。
TREND_QUERY_KEYWORDS: tuple[str, ...] = (
    "趋势",
    "走势",
    "历年",
    "逐年",
    "各年",
    "每年",
    "多年",
    "年度变化",
    "变化趋势",
    "变化情况",
    "年度对比",
    "演变",
    "发展轨迹",
    "近几年",
    "近年来",
    "过去几年",
    "多年来",
    "这些年的",
)

# 最近 N 期/季度的财务数据查询数量。
_PERIODS_COUNT_RE = re.compile(r"(?:最近|近)\s*(\d+)\s*(?:期|个季度)")

# 筛选返回数量：前 N 只 / top N / limit=N。
_LIMIT_RE = re.compile(
    r"(?:前\s*(\d+)\s*(?:只|名|家|个)|top\s*(\d+)|limit\s*[=:]\s*(\d+))",
    re.IGNORECASE,
)


def _build_alias_pattern(alias_map: dict[str, str]) -> str:
    """根据别名映射构造按长度降序排列的非捕获分组正则。

    英文别名增加字母边界，避免在其它英文单词内部误匹配；中文别名
    直接转义。按别名长度降序排列，保证“价值因子”优先于“价值”匹配。
    """
    parts: list[str] = []
    for alias in sorted(alias_map, key=len, reverse=True):
        escaped = re.escape(alias)
        if alias.isascii():
            parts.append(rf"(?<![A-Za-z]){escaped}(?![A-Za-z])")
        else:
            parts.append(escaped)
    return "(?:" + "|".join(parts) + ")"


def _build_metric_pattern() -> str:
    """构造指标别名正则表达式片段。

    返回
    ----
    str
        由全部指标别名组成的非捕获分组正则；按别名长度降序排列，
        保证“营业收入同比”优先于“收入同比”匹配。英文别名增加字母
        边界，避免在其它英文单词内部误匹配。
    """
    return _build_alias_pattern(_METRIC_ALIAS_MAP)


_METRIC_PATTERN = _build_metric_pattern()
_METRIC_RE = re.compile(_METRIC_PATTERN, re.IGNORECASE)
_FACTOR_PATTERN = _build_alias_pattern(_FACTOR_ALIAS_MAP)
_FACTOR_RE = re.compile(_FACTOR_PATTERN, re.IGNORECASE)

_OPERATOR_ALTERNATION = "|".join(
    re.escape(operator)
    for operator in sorted(_OPERATOR_MAP, key=len, reverse=True)
)

# 中缀筛选条件：ROE 大于 10%、PE 小于 20。
_INFIX_FILTER_RE = re.compile(
    rf"(?P<metric>{_METRIC_PATTERN})"
    rf"\s*(?P<op>{_OPERATOR_ALTERNATION})"
    rf"\s*(?P<value>\d+(?:\.\d+)?)"
    rf"\s*(?P<unit>[%％])?",
    re.IGNORECASE,
)

# 后缀筛选条件：ROE 10% 以上、PE 20 以下。
_SUFFIX_FILTER_RE = re.compile(
    rf"(?P<metric>{_METRIC_PATTERN})"
    rf"\s*(?P<value>\d+(?:\.\d+)?)"
    rf"\s*(?P<unit>[%％])?"
    rf"\s*(?P<suffix>以上|以下|以内)",
    re.IGNORECASE,
)

# 最新年报期的查询 SQL：取财务表中月份为 12 且日期为 31 的最大报告期。
_LATEST_ANNUAL_PERIOD_SQL = """
SELECT MAX(period)
FROM financial_report
WHERE EXTRACT(MONTH FROM period) = 12
  AND EXTRACT(DAY FROM period) = 31
"""

__all__ = [
    "parse_params",
]


# ---------------------------------------------------------------------------
# 公司代码解析
# ---------------------------------------------------------------------------

def _find_company_codes(question: str) -> list[str]:
    """从问题文本中提取股票代码列表。

    参数
    ----
    question:
        用户问题文本（已去除首尾空白）。

    返回
    ----
    list[str]
        按在问题中首次出现位置排序、去重后的股票代码列表。支持直接出现
        的 6 位数字代码、股票池公司全称以及受控常用简称。

    说明
    ----
    - 匹配优先级为：6 位股票代码 > 公司全称 > 常用简称；
    - 公司全称与简称按匹配词长度降序匹配，避免短名称抢占长名称的位置；
    - 已经匹配为代码或更长名称/简称的字符区间不会被更短的简称重复匹配；
    - 简称仅来自股票池维护的受控别名表，不做拼音、错别字或模糊匹配。
    """
    hits: list[tuple[int, str]] = []
    occupied: list[tuple[int, int]] = []

    # 1. 先提取问题中直接出现的 6 位股票代码。
    for match in _STOCK_CODE_RE.finditer(question):
        hits.append((match.start(), match.group(1)))
        occupied.append((match.start(), match.end()))

    # 2. 再匹配股票池公司全称与常用简称；按匹配词长度降序，跳过已占用区间。
    for mention, code in _COMPANY_MENTIONS_BY_LENGTH:
        for match in re.finditer(re.escape(mention), question):
            span = (match.start(), match.end())
            if any(span[0] < end and start < span[1] for start, end in occupied):
                continue
            hits.append((span[0], code))
            occupied.append(span)

    # 3. 按首次出现位置排序并按代码去重。
    hits.sort(key=lambda pair: pair[0])
    codes: list[str] = []
    for _, code in hits:
        if code not in codes:
            codes.append(code)
    return codes


# ---------------------------------------------------------------------------
# 时间范围解析
# ---------------------------------------------------------------------------

def _load_latest_annual_period() -> str | None:
    """从 DuckDB 查询财务表中最新年报报告期。

    返回
    ----
    str | None
        最新年报报告期（YYYY-MM-DD）；数据库不存在、缺表或没有年报数据
        时返回 None。

    说明
    ----
    该查询只读、不修改数据库；任何数据库异常都在此转换为 None 并记录
    告警，避免参数解析失败中断整个工作流，后续工具会因缺少报告期而
    记录错误并降级。
    """
    try:
        with open_existing_db() as conn:
            row = conn.execute(_LATEST_ANNUAL_PERIOD_SQL).fetchone()
    except (RuntimeError, duckdb.Error, OSError) as exc:
        logger.warning("查询最新年报期失败，将不使用默认报告期：%s", exc)
        return None
    if not row or row[0] is None:
        return None
    period = row[0]
    return period.isoformat() if hasattr(period, "isoformat") else str(period)


def _report_period_suffix(tail_text: str) -> str:
    """根据年份后的文本判断报告期月日后缀。

    参数
    ----
    tail_text:
        年份出现位置之后的短窗口文本，例如“年三季报”“年 ROE 是多少”。

    返回
    ----
    str
        报告期月日后缀：03-31（一季报）、06-30（半年报/中报）、
        09-30（三季报）、12-31（年报或未明确报告类型）。
    """
    if any(keyword in tail_text for keyword in ("一季报", "第一季度")):
        return "03-31"
    if any(keyword in tail_text for keyword in ("半年报", "中报", "第二季度")):
        return "06-30"
    if any(keyword in tail_text for keyword in ("三季报", "第三季度")):
        return "09-30"
    return "12-31"


def _load_available_annual_years(
    codes: list[str] | None = None,
) -> list[int]:
    """查询本地财务表中可用的年报年份。

    参数
    ----
    codes:
        可选股票代码列表。为空（None 或空列表）时返回全表出现过的年报年份；
        传入一家公司时返回该公司的年报年份；传入多家公司时返回各公司
        年报年份的交集，保证多公司趋势对比时每家公司都有对应年份。

    返回
    ----
    list[int]
        去重并升序排列的年度列表；数据库不存在、缺表、无数据或查询异常时
        返回空列表，并由调用方决定是否退回默认口径。
    """
    normalized_codes = [
        item.strip()
        for item in (codes or [])
        if isinstance(item, str) and item.strip()
    ]
    try:
        with open_existing_db() as conn:
            if not normalized_codes:
                rows = conn.execute(
                    """
                    SELECT DISTINCT EXTRACT(YEAR FROM period)::INTEGER AS year
                    FROM financial_report
                    WHERE EXTRACT(MONTH FROM period) = 12
                      AND EXTRACT(DAY FROM period) = 31
                    ORDER BY year
                    """
                ).fetchall()
                return [int(row[0]) for row in rows if row and row[0] is not None]

            placeholders = ",".join("?" for _ in normalized_codes)
            rows = conn.execute(
                f"""
                SELECT code, EXTRACT(YEAR FROM period)::INTEGER AS year
                FROM financial_report
                WHERE EXTRACT(MONTH FROM period) = 12
                  AND EXTRACT(DAY FROM period) = 31
                  AND code IN ({placeholders})
                """,
                list(normalized_codes),
            ).fetchall()
    except (RuntimeError, duckdb.Error, OSError) as exc:
        logger.warning("查询可用年报年份失败，将不使用开放年份范围：%s", exc)
        return []

    years_by_code: dict[str, set[int]] = {
        code: set() for code in normalized_codes
    }
    for row in rows:
        if not row or row[0] is None or row[1] is None:
            continue
        years_by_code.setdefault(str(row[0]), set()).add(int(row[1]))
    if not years_by_code:
        return []
    common_years = set.intersection(*years_by_code.values())
    return sorted(common_years)


def _parse_year_count(text: str) -> int | None:
    """把“5”“三”“十二”等年数写法转换为正整数。

    参数
    ----
    text:
        正则捕获到的年数字符串，可能是阿拉伯数字或 1~99 的中文数字。

    返回
    ----
    int | None
        转换后的年数；无法识别或小于等于 0 时返回 None。
    """
    if not isinstance(text, str) or not text.strip():
        return None
    normalized = text.strip()
    if normalized.isdigit():
        value = int(normalized)
        return value if value > 0 else None

    digits = {
        "零": 0,
        "一": 1,
        "二": 2,
        "两": 2,
        "三": 3,
        "四": 4,
        "五": 5,
        "六": 6,
        "七": 7,
        "八": 8,
        "九": 9,
    }
    if "十" in normalized:
        left, right = normalized.split("十", 1)
        if len(left) > 1 or len(right) > 1:
            return None
        tens = digits.get(left, 1) if left else 1
        units = digits.get(right, 0) if right else 0
        value = tens * 10 + units
        return value if value > 0 else None
    if len(normalized) == 1 and normalized in digits:
        value = digits[normalized]
        return value if value > 0 else None
    return None


def _extract_explicit_years(question: str) -> list[tuple[int, str]]:
    """提取带有年份/报告期上下文的显式年份及后缀文本。

    参数
    ----
    question:
        用户问题文本。

    返回
    ----
    list[tuple[int, str]]
        按出现顺序排列的 ``(year, tail_text)`` 列表；tail_text 用于判断
        一季度/半年报/三季报等报告期后缀。只有年份后紧跟“年/年度/季报”
        等上下文的数字才会被识别，避免把股票代码或金额中的四位数字
        当成年份。
    """
    explicit_years: list[tuple[int, str]] = []
    for match in _YEAR_RE.finditer(question):
        tail = question[match.end():match.end() + 12]
        if not _YEAR_CONTEXT_RE.match(tail):
            continue
        explicit_years.append((int(match.group(1)), tail))
    return explicit_years


def _make_annual_scope(
    years: list[int],
    mode: str,
    *,
    assumption: str = "",
) -> TimeScope:
    """根据年份列表构造年报口径的 TimeScope。

    参数
    ----
    years:
        请求的年度列表；会去重、升序排列，并在超过 ``MAX_TREND_PERIODS``
        时保留最近 12 年。
    mode:
        TimeScope 模式，取值 range / recent / open / trend_default。
    assumption:
        口径说明文案；发生年份截断时会在末尾追加说明。

    返回
    ----
    TimeScope
        years 与 periods 一一对应，period 统一为 ``YYYY-12-31``。
    """
    normalized_years = sorted({int(year) for year in years})
    note = ""
    if len(normalized_years) > MAX_TREND_PERIODS:
        note = (
            f"时间跨度共 {len(normalized_years)} 年，超过 {MAX_TREND_PERIODS} 期上限，"
            f"仅保留最近 {MAX_TREND_PERIODS} 个年报期"
        )
        normalized_years = normalized_years[-MAX_TREND_PERIODS:]
    if note:
        assumption = f"{assumption}；{note}" if assumption else note
    return {
        "mode": mode,
        "years": normalized_years,
        "periods": [f"{year}-12-31" for year in normalized_years],
        "assumption": assumption,
    }


def is_trend_question(
    question: str,
    intent: str | None = None,
) -> bool:
    """判断问题是否属于多年度趋势/系列查询。

    参数
    ----
    question:
        用户问题文本。
    intent:
        可选意图标签；screen（选股）和 backtest（回测/因子）不使用
        趋势系列工具，传入时直接返回 False。

    返回
    ----
    bool
        命中以下任一条件时为 True：
        - 含“趋势/走势/历年/逐年/各年度/演变”等趋势关键词；
        - 含年份区间（如 2020-2025）；
        - 含“近 N 年/最近 N 年/过去 N 年”；
        - 含“上市以来/所有年份/历年/每年”等开放年份描述；
        - 出现两个及以上带年份上下文的显式年份（如“2023 年和 2024 年”）。
    """
    if not isinstance(question, str) or not question.strip():
        return False
    normalized_intent = intent.strip().lower() if isinstance(intent, str) else None
    if normalized_intent in {"screen", "backtest"}:
        return False

    text = question.strip()
    if (
        _YEAR_RANGE_RE.search(text)
        or _RECENT_YEARS_RE.search(text)
        or _TREND_OPEN_RE.search(text)
    ):
        return True
    if any(keyword in text for keyword in TREND_QUERY_KEYWORDS):
        return True
    distinct_years = {year for year, _ in _extract_explicit_years(text)}
    return len(distinct_years) >= 2


def resolve_trend_time_scope(
    question: str,
    *,
    codes: list[str] | None = None,
) -> TimeScope | None:
    """解析多年度趋势问题的时间范围。

    参数
    ----
    question:
        用户问题文本。
    codes:
        已识别的公司代码列表，用于“上市以来/所有年份/历年”等开放年份
        查询；多家公司取交集。

    返回
    ----
    TimeScope | None
        - 显式年份区间 ``2020-2025``：``mode="range"``；
        - ``近/最近/过去 N 年``：``mode="recent"``，以本地最新年报期为
          锚点倒推 N 年；
        - ``上市以来/所有年份/历年/全部年度``：``mode="open"``，年份来自
          本地财务表已有年报期（多公司取交集）；
        - 多个显式年份（如“2023 年和 2024 年”）：``mode="range"``；
        - 趋势问题但未指定时间：``mode="trend_default"``，默认最近 3 个
          年报期，并在 assumption 中说明；
        - 非趋势问题、只有单个显式年份（留给单期解析）、区间非法或无法
          取得最新年报期时返回 None。

    说明
    ----
    区间和近 N 年最多保留最近 12 个年报期，与 calc_metrics_series 的
    期数上限一致；多个显式年份若带“三季报/半年报”等后缀，按各年对应
    的报告期后缀生成 periods。
    """
    if not isinstance(question, str) or not question.strip():
        return None
    text = question.strip()

    # 1. 显式年份区间优先于其他规则。
    range_match = _YEAR_RANGE_RE.search(text)
    if range_match is not None:
        start_year = int(range_match.group("start"))
        end_year = int(range_match.group("end"))
        if start_year > end_year:
            return None
        return _make_annual_scope(
            list(range(start_year, end_year + 1)),
            "range",
        )

    # 2. 近/最近/过去 N 年：以最新年报期为锚点倒推。
    recent_match = _RECENT_YEARS_RE.search(text)
    if recent_match is not None:
        years_count = _parse_year_count(recent_match.group("years"))
        if years_count is None:
            return None
        latest_period = _load_latest_annual_period()
        if not latest_period or not latest_period[:4].isdigit():
            return None
        anchor_year = int(latest_period[:4])
        years = list(range(anchor_year - years_count + 1, anchor_year + 1))
        return _make_annual_scope(years, "recent")

    # 3. 开放年份范围：从本地财务表取可用年报年份；多公司取交集。
    if _TREND_OPEN_RE.search(text):
        available_years = _load_available_annual_years(codes)
        if not available_years:
            return None
        return _make_annual_scope(available_years, "open")

    # 4. 多个显式年份：按年份升序展开，报告期后缀使用首次出现的语境。
    explicit_years = _extract_explicit_years(text)
    distinct_years: dict[int, str] = {}
    for year, tail in explicit_years:
        distinct_years.setdefault(year, tail)
    if len(distinct_years) >= 2:
        ordered_years = sorted(distinct_years)
        periods = [
            f"{year}-{_report_period_suffix(distinct_years[year])}"
            for year in ordered_years
        ]
        result: TimeScope = {
            "mode": "range",
            "years": ordered_years,
            "periods": periods,
            "assumption": "",
        }
        return result

    # 只有一个显式年份时留给 _parse_time_scope 的单期解析逻辑，
    # 避免“2025 年 ROE 趋势”被默认三年覆盖。
    if explicit_years:
        return None

    # 5. 趋势问题未指定时间：默认最近 3 个年报期。
    if not is_trend_question(text):
        return None
    latest_period = _load_latest_annual_period()
    if not latest_period or not latest_period[:4].isdigit():
        return None
    anchor_year = int(latest_period[:4])
    years = list(range(anchor_year - 2, anchor_year + 1))
    assumption = (
        f"未指定时间范围，趋势分析默认使用最近 3 个年报期 "
        f"{years[0]}-{years[-1]} 年（基于最新年报期 {latest_period}）"
    )
    return _make_annual_scope(years, "trend_default", assumption=assumption)


def _parse_time_scope(
    question: str,
    intent: str | None,
    *,
    default_latest_annual: bool = True,
    codes: list[str] | None = None,
) -> TimeScope | None:
    """解析问题的时间范围并生成统一的 TimeScope。

    参数
    ----
    question:
        用户问题文本（已去除首尾空白）。
    intent:
        router 输出的意图标签；用于判断未指定时间时是否套用默认年报期。
    default_latest_annual:
        未指定时间时是否默认使用最新年报期；回测、筛选与因子查询等
        场景传 False，避免把“最新年报期”当成回测/因子日期。
    codes:
        已识别股票代码列表，用于开放年份范围（上市以来/历年/所有年份）
        查询；多公司取年报年份交集。

    返回
    ----
    TimeScope | None
        - 显式单一明确年份：
          ``{"mode": "explicit", "years": [year], "periods": [period], "assumption": ""}``；
        - 多年度趋势/区间/近 N 年/开放年份：由
          ``resolve_trend_time_scope`` 返回 range / recent / open /
          trend_default 口径；趋势问题未指定时间时默认最近 3 个年报期；
        - 非 screen 意图且允许默认口径时未指定时间：
          ``{"mode": "latest_annual", ...}``，取最新年报期并写入口径说明；
        - screen 意图、default_latest_annual=False、区间非法或无法确定
          最新年报期时返回 None，不设置默认时间范围。

    说明
    ----
    - 选股、回测与因子查询不启用多年度趋势展开，保持原有单期/默认行为；
    - 区间、近 N 年、开放年份等跨年份描述若无法解析出有效范围，返回
      None，而不是回退为“最新年报期”，避免把多年度问题静默缩成单年。
    """
    allow_trend = intent != "screen" and default_latest_annual
    has_cross_year_marker = bool(
        _YEAR_RANGE_RE.search(question)
        or _RECENT_YEARS_RE.search(question)
        or _TREND_OPEN_RE.search(question)
    )

    # 1. 多年度趋势/区间/近 N 年/开放年份：仅对非选股、非回测/因子场景启用。
    if allow_trend:
        trend_scope = resolve_trend_time_scope(question, codes=codes)
        if trend_scope is not None:
            return trend_scope
        if has_cross_year_marker:
            return None
    elif has_cross_year_marker:
        return None

    # 2. 提取带有年份/报告期上下文的显式年份，例如“2025 年”“2025 年三季报”。
    explicit_years = _extract_explicit_years(question)

    if explicit_years:
        distinct_years = {year for year, _ in explicit_years}
        if len(distinct_years) != 1:
            return None
        year, tail = explicit_years[0]
        period = f"{year}-{_report_period_suffix(tail)}"
        return {
            "mode": "explicit",
            "years": [year],
            "periods": [period],
            "assumption": "",
        }

    # 3. 未指定时间：筛选类或显式关闭默认口径时由工具自行取默认日期。
    if intent == "screen" or not default_latest_annual:
        return None

    # 4. 其他意图默认使用最新年报期，并记录口径说明。
    latest_period = _load_latest_annual_period()
    if not latest_period:
        return None
    year_text = latest_period[:4]
    if not year_text.isdigit():
        return None
    return {
        "mode": "latest_annual",
        "years": [int(year_text)],
        "periods": [latest_period],
        "assumption": f"未指定时间范围，默认使用最新年报期 {latest_period}",
    }


# ---------------------------------------------------------------------------
# 指标、筛选条件与其他参数解析
# ---------------------------------------------------------------------------

def _canonical_metric(alias: str) -> str | None:
    """把匹配到的指标别名转换为工具层标准指标名。"""
    if alias in _METRIC_ALIAS_MAP:
        return _METRIC_ALIAS_MAP[alias]
    return _METRIC_ALIAS_MAP.get(alias.lower())


def _find_metrics(question: str) -> list[str]:
    """按首次出现顺序提取问题中提到的标准指标名并去重。

    参数
    ----
    question:
        用户问题文本。

    返回
    ----
    list[str]
        标准指标名列表，如 ``["roe", "gross_margin"]``；问题未提到任何
        指标时返回空列表。
    """
    metrics: list[str] = []
    seen: set[str] = set()
    for match in _METRIC_RE.finditer(question):
        metric = _canonical_metric(match.group(0))
        if metric is None or metric in seen:
            continue
        seen.add(metric)
        metrics.append(metric)
    return metrics


def _canonical_factor(alias: str) -> str | None:
    """把匹配到的因子别名转换为工具层标准因子名。"""
    if alias in _FACTOR_ALIAS_MAP:
        return _FACTOR_ALIAS_MAP[alias]
    return _FACTOR_ALIAS_MAP.get(alias.lower())


def _find_factors(question: str) -> list[str]:
    """按首次出现顺序提取问题中提到的标准因子名并去重。

    参数
    ----
    question:
        用户问题文本。

    返回
    ----
    list[str]
        标准因子名列表，元素取值 ``momentum / value / quality``；
        未提到任何因子时返回空列表。
    """
    factors: list[str] = []
    for match in _FACTOR_RE.finditer(question):
        factor = _canonical_factor(match.group(0))
        if factor is None or factor in factors:
            continue
        factors.append(factor)
    return factors


def _today() -> date:
    """返回当前日期；独立封装便于测试通过 monkeypatch 固定时间。"""
    return date.today()


def _subtract_years(value: date, years: int) -> date:
    """返回 value 往前推 years 年的日期，2 月 29 日回退到 2 月 28 日。"""
    try:
        return value.replace(year=value.year - years)
    except ValueError:
        return date(value.year - years, 2, 28)


def _parse_backtest_dates(question: str) -> dict[str, str]:
    """从问题中解析回测日期范围参数。

    支持写法
    --------
    1. 显式日期区间：``2024-01-01 到 2025-12-31``（分隔符支持 到/至/~/～/—/–）；
    2. 年份区间：``2023年到2025年``、``2023-2025年``；
    3. 近 N 年 / 过去 N 年：``近3年`` → ``start_date = 今天往前推 3 年``，
       ``end_date`` 留空由回测工具取最新交易日；
    4. 单一年份：``2025年`` → ``2025-01-01`` 至 ``2025-12-31``。

    参数
    ----
    question:
        用户问题文本（已去除首尾空白）。

    返回
    ----
    dict[str, str]
        包含 ``start_date`` / ``end_date`` 的字典；未匹配到日期范围时
        返回空字典，由回测工具使用默认全量区间。
    """
    date_match = _DATE_RANGE_RE.search(question)
    if date_match is not None:
        try:
            start = date.fromisoformat(date_match.group("start"))
            end = date.fromisoformat(date_match.group("end"))
        except ValueError:
            start = end = None
        if start is not None and end is not None and start <= end:
            return {
                "start_date": start.isoformat(),
                "end_date": end.isoformat(),
            }

    year_range = _BACKTEST_YEAR_RANGE_RE.search(question)
    if year_range is not None:
        start_year = int(year_range.group("start"))
        end_year = int(year_range.group("end"))
        if start_year <= end_year:
            return {
                "start_date": f"{start_year}-01-01",
                "end_date": f"{end_year}-12-31",
            }

    recent = _BACKTEST_RECENT_YEARS_RE.search(question)
    if recent is not None:
        years = int(recent.group("years"))
        if years > 0:
            return {
                "start_date": _subtract_years(_today(), years).isoformat()
            }

    single_year = _BACKTEST_SINGLE_YEAR_RE.search(question)
    if single_year is not None:
        year = single_year.group("year")
        return {
            "start_date": f"{year}-01-01",
            "end_date": f"{year}-12-31",
        }

    return {}


def _normalize_filter_value(
    metric: str,
    value_text: str,
    unit: str | None,
) -> float:
    """把筛选条件里的数值文本转换为工具层使用的数值。

    参数
    ----
    metric:
        标准指标名。
    value_text:
        匹配到的数字文本，例如 ``"10"``、``"0.1"``。
    unit:
        数字后面的百分号（``"%"`` / ``"％"``）或 None。

    返回
    ----
    float
        数值。比率类指标带百分号时除以 100（10% -> 0.1）；PE、PB
        倍数指标不换算。
    """
    value = float(value_text)
    if unit and metric in _RATIO_METRICS:
        value = value / 100.0
    return value


def _parse_filters(question: str) -> list[dict[str, Any]]:
    """解析问题中的筛选条件列表。

    参数
    ----
    question:
        用户问题文本。

    返回
    ----
    list[dict[str, Any]]
        按出现顺序排列的筛选条件，每项为
        ``{"metric": 指标名, "op": 比较符, "value": 数值}``；
        未识别到条件时返回空列表。

    说明
    ----
    同时支持中缀写法（“ROE 大于 10%”“PE 小于 20”）与后缀写法
    （“ROE 10% 以上”“PE 20 以下”）。多个条件之间的关系由
    screen_stocks 按 AND 处理。
    """
    found: list[tuple[int, dict[str, Any]]] = []

    for match in _INFIX_FILTER_RE.finditer(question):
        metric = _canonical_metric(match.group("metric"))
        operator = _OPERATOR_MAP.get(match.group("op"))
        if metric is None or operator is None:
            continue
        found.append(
            (
                match.start(),
                {
                    "metric": metric,
                    "op": operator,
                    "value": _normalize_filter_value(
                        metric,
                        match.group("value"),
                        match.group("unit"),
                    ),
                },
            )
        )

    for match in _SUFFIX_FILTER_RE.finditer(question):
        metric = _canonical_metric(match.group("metric"))
        operator = _SUFFIX_OPERATOR_MAP.get(match.group("suffix"))
        if metric is None or operator is None:
            continue
        found.append(
            (
                match.start(),
                {
                    "metric": metric,
                    "op": operator,
                    "value": _normalize_filter_value(
                        metric,
                        match.group("value"),
                        match.group("unit"),
                    ),
                },
            )
        )

    found.sort(key=lambda pair: pair[0])
    return [item for _, item in found]


def _find_periods_count(question: str) -> int | None:
    """解析“最近 N 期/最近 N 个季度”的查询期数。

    参数
    ----
    question:
        用户问题文本。

    返回
    ----
    int | None
        匹配到的期数；未提到时返回 None，由 get_financials 使用默认值。
    """
    match = _PERIODS_COUNT_RE.search(question)
    if match is None:
        return None
    return int(match.group(1))


def _find_limit(question: str) -> int | None:
    """解析“前 N 只 / top N / limit=N”形式的返回数量限制。

    参数
    ----
    question:
        用户问题文本。

    返回
    ----
    int | None
        匹配到的数量；未提到时返回 None。数值范围合法性由
        screen_stocks 工具统一校验。
    """
    match = _LIMIT_RE.search(question)
    if match is None:
        return None
    for group in match.groups():
        if group is not None:
            return int(group)
    return None


# ---------------------------------------------------------------------------
# 计划参数填充与节点入口
# ---------------------------------------------------------------------------

def _build_tool_args(
    tool: str,
    *,
    code: str | None,
    metrics: list[str],
    period: str | None,
    filters: list[dict[str, Any]],
    limit: int | None,
    periods: int | None,
    factor_names: list[str] | None = None,
    backtest_args: dict[str, Any] | None = None,
    series_periods: list[str] | None = None,
) -> dict[str, Any]:
    """按工具类型构造一个 act 步骤的调用参数。

    参数
    ----
    tool:
        计划步骤中的工具名（get_financials / calc_metrics /
        calc_metrics_series / screen_stocks / calc_factors /
        calc_factor_panel / run_factor_backtest）。
    code:
        解析出的单一公司代码；未解析到或存在多家公司时为 None。
    metrics:
        标准指标名列表（calc_metrics / calc_metrics_series 使用，缺省时
        使用全部支持指标）。
    period:
        单一报告期或因子基准日期（YYYY-MM-DD）；未解析到时为 None。
    filters:
        筛选条件列表（screen_stocks 使用）。
    limit:
        筛选返回数量或回测持仓数量限制。
    periods:
        财务查询期数（get_financials 使用）。
    factor_names:
        解析出的标准因子名列表；因子工具未提到因子时不传，使用默认值。
    backtest_args:
        回测日期范围参数字典（start_date / end_date）。
    series_periods:
        趋势工具的报告期列表（YYYY-MM-DD，按升序），来自 TimeScope.periods。

    返回
    ----
    dict[str, Any]
        传给该工具的关键字参数字典；未识别到的可选参数不放入字典，
        让工具使用默认值或因缺参报错并降级。
    """
    if tool == "get_financials":
        args: dict[str, Any] = {}
        if code:
            args["code"] = code
        if periods is not None:
            args["periods"] = periods
        return args

    if tool == "calc_metrics":
        args = {}
        if code:
            args["code"] = code
        args["metrics"] = list(metrics)
        if period:
            args["period"] = period
        return args

    if tool == "calc_metrics_series":
        args = {}
        if code:
            args["code"] = code
        args["metrics"] = list(metrics)
        if series_periods:
            args["periods"] = list(series_periods)
        elif period:
            args["periods"] = [period]
        return args

    if tool == "screen_stocks":
        args = {}
        if filters:
            args["filters"] = deepcopy(filters)
        if limit is not None:
            args["limit"] = limit
        if period:
            args["period"] = period
        return args

    if tool == "calc_factors":
        args = {}
        if code:
            args["code"] = code
        if factor_names:
            args["factors"] = list(factor_names)
        if period:
            args["as_of"] = period
        return args

    if tool == "calc_factor_panel":
        args = {}
        if factor_names:
            args["factors"] = list(factor_names)
        if period:
            args["as_of"] = period
        return args

    if tool == "run_factor_backtest":
        args = {}
        if factor_names:
            args["factor"] = factor_names[0]
        if limit is not None:
            args["top_n"] = limit
        if backtest_args:
            for field in ("start_date", "end_date"):
                value = backtest_args.get(field)
                if value:
                    args[field] = value
        return args

    return {}


def _fill_plan_args(
    plan: list[PlanStep] | None,
    *,
    codes: list[str],
    metrics: list[str],
    period: str | None,
    filters: list[dict[str, Any]],
    limit: int | None,
    periods: int | None,
    factor_names: list[str] | None = None,
    backtest_args: dict[str, Any] | None = None,
    series_periods: list[str] | None = None,
) -> list[PlanStep]:
    """为计划中的 act 步骤补齐工具调用参数，并在多公司时按公司展开步骤。

    参数
    ----
    plan:
        planner 生成的计划步骤列表；可能为空或 None。
    codes:
        解析出的公司代码列表：仅 1 个时按单公司填充；多个时对
        ``_MULTI_COMPANY_TOOLS`` 中的工具按公司逐个展开 act 步骤。
    metrics:
        标准指标名列表。
    period:
        单一报告期。
    filters:
        筛选条件列表。
    limit:
        筛选数量限制。
    periods:
        财务查询期数。
    factor_names:
        解析出的标准因子名列表。
    backtest_args:
        回测日期范围参数字典。
    series_periods:
        多年度趋势工具的报告期列表（来自 TimeScope.periods）。

    返回
    ----
    list[PlanStep]
        深拷贝后的新计划列表。仅对 ``step == "act"`` 且工具名可识别的
        步骤补充/合并 ``args``；已有 ``args`` 中的非 ``code`` 字段优先于
        解析结果。

    说明
    ----
    - 单公司（或未识别公司）时保持原有行为：只填单个 ``code``（未识别时
      不填 ``code``），不改变计划步骤数量；
    - 多公司时，对 ``get_financials`` / ``calc_metrics`` /
      ``calc_metrics_series`` 每个原步骤按 ``codes`` 顺序展开为多个步骤，
      每个步骤独立填入当前公司 ``code``，其余参数（指标、报告期、已有
      args）一致；``code`` 字段始终以当前展开公司为准，避免原步骤中的
      旧 code 覆盖；
    - 非 act 步骤、未知工具、``screen_stocks`` 等不展开；
    - 不修改传入的计划和步骤字典。
    """
    normalized_codes: list[str] = []
    for item in codes:
        if not isinstance(item, str):
            continue
        stripped = item.strip()
        if stripped and stripped not in normalized_codes:
            normalized_codes.append(stripped)

    single_code = (
        normalized_codes[0] if len(normalized_codes) == 1 else None
    )
    updated_plan: list[PlanStep] = []

    for step in plan or []:
        new_step = deepcopy(step)
        tool = new_step.get("tool")
        if new_step.get("step") != "act" or not isinstance(tool, str):
            updated_plan.append(new_step)
            continue

        existing_args = new_step.get("args")
        if not isinstance(existing_args, dict):
            existing_args = {}

        # 多公司问题：按公司顺序把支持的 act 工具展开为独立步骤，
        # 每个步骤使用各自的 code，由 act 顺序执行并独立记录结果。
        if len(normalized_codes) > 1 and tool in _MULTI_COMPANY_TOOLS:
            for case_code in normalized_codes:
                parsed_args = _build_tool_args(
                    tool,
                    code=case_code,
                    metrics=metrics,
                    period=period,
                    filters=filters,
                    limit=limit,
                    periods=periods,
                    factor_names=factor_names,
                    backtest_args=backtest_args,
                    series_periods=series_periods,
                )
                merged_args = {
                    **parsed_args,
                    **existing_args,
                    "code": case_code,
                }
                expanded_step = deepcopy(new_step)
                expanded_step["args"] = merged_args
                updated_plan.append(expanded_step)
            continue

        parsed_args = _build_tool_args(
            tool,
            code=single_code,
            metrics=metrics,
            period=period,
            filters=filters,
            limit=limit,
            periods=periods,
            factor_names=factor_names,
            backtest_args=backtest_args,
            series_periods=series_periods,
        )
        if tool == "calc_factor_panel" and len(normalized_codes) > 1:
            parsed_args["codes"] = list(normalized_codes)
        merged_args = {**parsed_args, **existing_args}
        if merged_args:
            new_step["args"] = merged_args
        updated_plan.append(new_step)

    return updated_plan


def parse_params(state: ResearchState) -> dict[str, Any]:
    """解析问题中的公司、时间范围与工具参数并写入增量状态。

    参数
    ----
    state:
        LangGraph 共享状态。读取 ``question``（必填）、``intent``、
        ``plan`` 和已有的 ``code``。

    返回
    ----
    dict[str, Any]
        增量状态字典：

        - ``plan``：为 act 步骤补齐 ``args`` 后的新计划列表；
        - ``codes`` / ``code``：解析出的公司代码；仅有 1 家时同时写
          ``code``，多家公司时只写 ``codes``；
        - ``time_scope``：解析出的时间范围（显式年份或默认最新年报期）；
        - 问题缺失/空白时返回空字典。

    说明
    ----
    - 不调用 LLM、不调用工具，也不修改传入的 state；
    - 问题未提到任何指标时，calc_metrics 参数使用全部支持指标；
    - 问题存在多家公司时仍不写单一 ``code``，而是把 ``get_financials`` /
      ``calc_metrics`` 的 act 步骤按公司展开，每个步骤的 ``args.code``
      指向对应公司，由 act 顺序执行；
    - backtest 意图执行回测计划时不设默认最新年报期，日期范围从问题中
      解析并填入 ``run_factor_backtest`` 的 ``start_date`` / ``end_date``；
      因子查询计划只在问题显式提到年份/报告期时才填 ``as_of``。
    """
    raw_question = state.get("question")
    if not isinstance(raw_question, str) or not raw_question.strip():
        return {}
    question = raw_question.strip()

    raw_intent = state.get("intent")
    intent = raw_intent.strip().lower() if isinstance(raw_intent, str) else None
    plan = state.get("plan")
    plan_steps = plan if isinstance(plan, list) else []
    plan_tools = {
        step.get("tool")
        for step in plan_steps
        if isinstance(step, dict) and isinstance(step.get("tool"), str)
    }

    # 1. 公司代码：优先使用问题中出现的名称/代码；追问等省略公司名的问题
    #    沿用上一轮保留在 state.codes / state.code 中的上下文实体。
    codes = _find_company_codes(question)
    if not codes:
        raw_existing_codes = state.get("codes")
        if isinstance(raw_existing_codes, (list, tuple)):
            for item in raw_existing_codes:
                if not isinstance(item, str):
                    continue
                normalized = item.strip()
                if normalized and normalized not in codes:
                    codes.append(normalized)
    if not codes:
        existing_code = state.get("code")
        if isinstance(existing_code, str) and existing_code.strip():
            codes = [existing_code.strip()]
    single_code = codes[0] if len(codes) == 1 else None

    # 2. 时间范围：显式年份或默认最新年报期；筛选类未指定时间时不设默认。
    #    backtest 执行回测计划时不套用默认年报期；因子查询只在显式年份
    #    或报告期时使用 period 作为 as_of。
    if intent == "backtest":
        if "run_factor_backtest" in plan_tools:
            time_scope = None
        else:
            time_scope = _parse_time_scope(
                question,
                intent,
                default_latest_annual=False,
                codes=codes,
            )
    else:
        time_scope = _parse_time_scope(question, intent, codes=codes)
    period: str | None = None
    series_periods: list[str] = []
    if time_scope:
        periods = time_scope.get("periods") or []
        series_periods = [
            item
            for item in periods
            if isinstance(item, str) and item.strip()
        ]
        if len(periods) == 1:
            period = periods[0]

    # 3. 指标、因子与筛选条件。
    metrics = _find_metrics(question) or list(SUPPORTED_METRICS)
    factor_names = _find_factors(question)
    filters = _parse_filters(question)
    periods_count = _find_periods_count(question)
    limit = _find_limit(question)
    backtest_args = (
        _parse_backtest_dates(question)
        if "run_factor_backtest" in plan_tools
        else {}
    )

    # 4. 为 act 步骤填充参数；非 act 步骤与未知工具保持原样。
    updated_plan = _fill_plan_args(
        plan_steps,
        codes=codes,
        metrics=metrics,
        period=period,
        filters=filters,
        limit=limit,
        periods=periods_count,
        factor_names=factor_names,
        backtest_args=backtest_args,
        series_periods=series_periods,
    )

    update: dict[str, Any] = {"plan": updated_plan}
    if codes:
        update["codes"] = codes
        if single_code is not None:
            update["code"] = single_code
    if time_scope is not None:
        update["time_scope"] = time_scope
    return update
