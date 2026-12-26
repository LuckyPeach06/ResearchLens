"""参数解析节点：把自然语言问题解析为结构化工具参数。

节点位于 planner 之后、retrieve/act 之前，负责把用户问题里的公司、年份/
报告期、指标和筛选条件抽取为结构化字段，并写入共享状态：

1. ``code / codes``：从问题中识别股票代码或股票池公司名称；
2. ``time_scope``：解析显式年份/报告期，未指定时间时按投研默认口径取
   最新年报期，并在 ``assumption`` 中记录口径说明；筛选、回测执行与因子
   查询不套用默认年报期；
3. ``plan``：给 planner 生成的 ``act`` 步骤补齐 ``args``（``get_financials``、
   ``calc_metrics``、``screen_stocks``、``calc_factors``、``calc_factor_panel``、
   ``run_factor_backtest``），供 act 节点直接调用工具；因子别名、
   ``前N只`` 持仓数量与回测日期范围会被解析为对应参数；多公司对比问题会把
   ``get_financials`` / ``calc_metrics`` 按公司展开为多个 act 步骤，每个步骤
   带各自的公司 ``code``。

当前阶段采用确定性规则解析，不调用 LLM；无法识别的字段保持缺失，
由后续工具参数校验失败后在 act 节点记录并降级。多年度趋势展开不在本节点
处理，留给后续多年度扩展。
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
from app.data.pool import STOCK_POOL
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
_MULTI_COMPANY_TOOLS = frozenset({"get_financials", "calc_metrics"})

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

# 股票池公司名称，按名称长度降序匹配，避免短名称抢占长名称。
_STOCK_POOL_BY_NAME_LENGTH = sorted(
    STOCK_POOL,
    key=lambda item: len(item["name"]),
    reverse=True,
)

# 6 位股票代码。
_STOCK_CODE_RE = re.compile(r"(?<!\d)(\d{6})(?!\d)")

# 显式年份（四位数字）与年份后允许出现的年份/报告类型关键词。
_YEAR_RE = re.compile(r"(?<!\d)((?:19|20)\d{2})(?!\d)")
_YEAR_CONTEXT_RE = re.compile(r"\s*(?:年度|年|一季报|第一季度|半年报|中报|三季报|第三季度|季报|年报)")

# 区间/近 N 年：当前不展开多年度，交由后续多年度扩展处理。
_YEAR_RANGE_RE = re.compile(
    r"(?:19|20)\d{2}\s*(?:年)?\s*[-–—~～至到]\s*(?:19|20)\d{2}"
)
_RECENT_YEARS_RE = re.compile(r"近\s*\d+\s*年")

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
        的 6 位数字代码，以及股票池公司全称。

    说明
    ----
    - 公司名称按长度降序匹配，避免短名称抢占长名称的位置；
    - 已经匹配为代码或更长公司名称的字符区间不会被短名称重复匹配；
    - 不在股票池中的公司简称当前不做别名扩展。
    """
    hits: list[tuple[int, str]] = []
    occupied: list[tuple[int, int]] = []

    # 1. 先提取问题中直接出现的 6 位股票代码。
    for match in _STOCK_CODE_RE.finditer(question):
        hits.append((match.start(), match.group(1)))
        occupied.append((match.start(), match.end()))

    # 2. 再匹配股票池公司全称；按名称长度降序，跳过已占用区间。
    for item in _STOCK_POOL_BY_NAME_LENGTH:
        name = item["name"]
        for match in re.finditer(re.escape(name), question):
            span = (match.start(), match.end())
            if any(span[0] < end and start < span[1] for start, end in occupied):
                continue
            hits.append((span[0], item["code"]))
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


def _parse_time_scope(
    question: str,
    intent: str | None,
    *,
    default_latest_annual: bool = True,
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

    返回
    ----
    TimeScope | None
        - 显式单一明确年份：
          ``{"mode": "explicit", "years": [year], "periods": [period], "assumption": ""}``；
        - 非 screen 意图且允许默认口径时未指定时间：
          ``{"mode": "latest_annual", ...}``，取最新年报期并写入口径说明；
        - screen 意图、default_latest_annual=False、多年份/区间/“近 N 年”
          或无法确定最新年报期时返回 None，不设置默认时间范围。

    说明
    ----
    多年度区间和“近 N 年”当前不展开，由后续多年度扩展统一处理；
    这里返回 None 让 retrieve 不按年份过滤、相关多期工具自然降级。
    """
    # 1. 区间、“近 N 年”等跨年份描述当前不展开。
    if _YEAR_RANGE_RE.search(question) or _RECENT_YEARS_RE.search(question):
        return None

    # 2. 提取带有年份/报告期上下文的显式年份，例如“2025 年”“2025 年三季报”。
    explicit_years: list[tuple[int, str]] = []
    for match in _YEAR_RE.finditer(question):
        tail = question[match.end():match.end() + 12]
        if not _YEAR_CONTEXT_RE.match(tail):
            continue
        year = int(match.group(1))
        explicit_years.append((year, tail))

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
) -> dict[str, Any]:
    """按工具类型构造一个 act 步骤的调用参数。

    参数
    ----
    tool:
        计划步骤中的工具名（get_financials / calc_metrics / screen_stocks /
        calc_factors / calc_factor_panel / run_factor_backtest）。
    code:
        解析出的单一公司代码；未解析到或存在多家公司时为 None。
    metrics:
        标准指标名列表（calc_metrics 使用，缺省时使用全部支持指标）。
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
    - 多公司时，对 ``get_financials`` / ``calc_metrics`` 每个原步骤按
      ``codes`` 顺序展开为多个步骤，每个步骤独立填入当前公司 ``code``，
      其余参数（指标、报告期、已有 args）一致；``code`` 字段始终以当前
      展开公司为准，避免原步骤中的旧 code 覆盖；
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

    # 1. 公司代码：优先使用问题中出现的名称/代码，其次沿用调用方传入的 code。
    codes = _find_company_codes(question)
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
            )
    else:
        time_scope = _parse_time_scope(question, intent)
    period: str | None = None
    if time_scope:
        periods = time_scope.get("periods") or []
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
    )

    update: dict[str, Any] = {"plan": updated_plan}
    if codes:
        update["codes"] = codes
        if single_code is not None:
            update["code"] = single_code
    if time_scope is not None:
        update["time_scope"] = time_scope
    return update
