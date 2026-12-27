"""财务指标计算工具。

本模块是 Agent 工具层的指标计算入口：给定股票代码、报告期和指标列表，
从 DuckDB 的 ``financial_report``、``price_daily``、``stock`` 读取原始数据，
按统一口径计算 ROE、毛利率、同比、PE、PB，并返回可追溯的
``value + formula + inputs + reason`` 结构。

设计约束
--------
1. 只读本地 DuckDB，不发起网络请求，也不写数据库；
2. 所有比率返回小数（例如 0.350781 表示 35.0781%），不返回百分数；
3. ``financial_report`` 的利润表科目是年初至今（YTD）累计口径，
   本模块不还原单季，按同报告期累计值计算；
4. 任一必要输入缺失或口径不满足时，指标 ``value`` 返回 ``None``，
   同时通过 ``reason`` 说明原因，不把缺失值当 0；
5. 每个指标都返回 ``formula`` 和 ``inputs``，输入项标注来源表、字段和
   报告期/交易日，便于复核、评测和回答引用；
6. 查询参数全部使用参数化 SQL，不把用户输入拼入 SQL 字符串。
"""

from __future__ import annotations

import math
from datetime import date
from pathlib import Path

import duckdb

from app.common import errors
from app.common.validation import parse_date, validate_stock_code
from app.common.values import to_bool_or_false, to_float_or_none, to_int_or_none
from app.data.db import open_existing_db
from app.tools.guard import tool_guard


# 支持的指标名称。指标由工具层按需实时计算，不在数据库维护物理指标表；
# 顺序用于错误提示和文档展示，实际返回顺序按调用方传入顺序。
SUPPORTED_METRICS = (
    "roe",
    "gross_margin",
    "revenue_yoy",
    "profit_yoy",
    "pe",
    "pb",
)

# 单次趋势查询允许的最大报告期数，避免多年度请求把结果和 Prompt 撑得过大。
MAX_SERIES_PERIODS = 12

# 适合计算复合年均增长率（CAGR）的水平类指标。revenue_yoy / profit_yoy
# 本身已经是增长率，再对增长率算 CAGR 没有清晰业务含义，因此不计算。
SERIES_CAGR_METRICS = frozenset({"roe", "gross_margin", "pe", "pb"})

# 指标单位说明：比率类指标以小数返回（0.35 表示 35%），估值类为倍数。
METRIC_UNITS: dict[str, str] = {
    "roe": "ratio",
    "gross_margin": "ratio",
    "revenue_yoy": "ratio",
    "profit_yoy": "ratio",
    "pe": "multiple",
    "pb": "multiple",
}

_STOCK_NAME_SQL = """
SELECT name
FROM stock
WHERE code = ?
"""

# 单期财务数据查询。只取指标计算需要的字段，列顺序与
# _load_financial_row() 中的下标严格对应。
_FINANCIAL_ROW_SQL = """
SELECT
    revenue,
    net_profit,
    equity,
    gross_profit,
    total_shares,
    income_missing,
    balance_missing
FROM financial_report
WHERE code = ?
  AND period = ?
"""

# 报告期末或之前最近一个交易日的收盘价。
# 项目行情为不复权价格，这里直接使用 close，不做复权处理。
_LATEST_PRICE_SQL = """
SELECT trade_date, close
FROM price_daily
WHERE code = ?
  AND trade_date <= ?
  AND close IS NOT NULL
ORDER BY trade_date DESC
LIMIT 1
"""

# 默认趋势查询（periods=None）使用的年报期列表：只取每年 12 月 31 日，
# 按报告期升序返回，调用方再截取最近 MAX_SERIES_PERIODS 期。
_ANNUAL_PERIODS_SQL = """
SELECT DISTINCT period
FROM financial_report
WHERE code = ?
  AND EXTRACT(MONTH FROM period) = 12
  AND EXTRACT(DAY FROM period) = 31
ORDER BY period ASC
"""

__all__ = [
    "MAX_SERIES_PERIODS",
    "SUPPORTED_METRICS",
    "calc_metrics",
    "calc_metrics_series",
]


# ---------------------------------------------------------------------------
# 业务参数校验与通用转换
# ---------------------------------------------------------------------------

def _validate_metrics(metrics: list[str]) -> list[str]:
    """校验指标列表并按首次出现顺序去重。

    参数
    ----
    metrics:
        调用方请求的指标名称列表或元组。

    返回
    ----
    list[str]
        校验通过、去重后的指标名称列表，保持首次出现的顺序。

    异常
    ----
    ValueError
        当 metrics 不是非空 list/tuple、包含非字符串元素，或包含未知指标时抛出。
    """
    if not isinstance(metrics, (list, tuple)) or not metrics:
        raise ValueError("metrics 必须是非空列表，例如 ['roe', 'pe']")

    ordered: list[str] = []
    seen: set[str] = set()
    for item in metrics:
        if not isinstance(item, str):
            raise ValueError(f"metrics 中的指标名必须是字符串，实际为：{item!r}")
        if item not in SUPPORTED_METRICS:
            supported = "、".join(SUPPORTED_METRICS)
            raise ValueError(f"不支持的指标：{item!r}，可选值：{supported}")
        if item not in seen:
            seen.add(item)
            ordered.append(item)
    return ordered


def _prior_year_date(period_date: date) -> date:
    """计算上年同期日期。

    报告期通常是 03-31、06-30、09-30、12-31，直接年份减一即可。
    若遇到 2 月 29 日，平年没有对应日期，按 2 月 28 日处理。
    """
    try:
        return period_date.replace(year=period_date.year - 1)
    except ValueError:
        return date(period_date.year - 1, 2, 28)


def _is_annual_period(period_date: date) -> bool:
    """判断报告期是否为年报期间（12 月 31 日）。"""
    return period_date.month == 12 and period_date.day == 31


def _missing_period_reason(code: str, period_text: str) -> str:
    """构造“财务表无该报告期数据”的统一原因说明。"""
    return f"financial_report 中不存在 {code} 在 {period_text} 的报告期数据"


# ---------------------------------------------------------------------------
# 数据库读取
# ---------------------------------------------------------------------------

def _load_company_name(conn: duckdb.DuckDBPyConnection, code: str) -> str | None:
    """查询公司名称；stock 表无记录时返回 None。

    使用 fetchall() 完整消费 DuckDB 结果集，避免后续查询出现
    ResourceInUseException。
    """
    rows = conn.execute(_STOCK_NAME_SQL, [code]).fetchall()
    return rows[0][0] if rows else None


def _load_financial_row(
    conn: duckdb.DuckDBPyConnection,
    code: str,
    period_date: date,
) -> dict | None:
    """读取指定股票、指定报告期的一行财务数据。

    参数
    ----
    conn:
        DuckDB 连接。
    code:
        规范化后的 6 位股票代码。
    period_date:
        报告期日期。

    返回
    ----
    dict | None
        包含 revenue、net_profit、equity、gross_profit、total_shares、
        income_missing、balance_missing 的字典；该报告期不存在时返回 None。
    """
    rows = conn.execute(
        _FINANCIAL_ROW_SQL,
        [code, period_date],
    ).fetchall()
    if not rows:
        return None

    row = rows[0]
    return {
        "revenue": to_float_or_none(row[0]),
        "net_profit": to_float_or_none(row[1]),
        "equity": to_float_or_none(row[2]),
        "gross_profit": to_float_or_none(row[3]),
        "total_shares": to_int_or_none(row[4]),
        "income_missing": to_bool_or_false(row[5]),
        "balance_missing": to_bool_or_false(row[6]),
    }


def _load_latest_price(
    conn: duckdb.DuckDBPyConnection,
    code: str,
    period_date: date,
) -> tuple[date, float] | None:
    """读取报告期末或之前最近一个交易日的收盘价。

    返回
    ----
    tuple[date, float] | None
        ``(trade_date, close)``；没有可用行情时返回 None。
    """
    rows = conn.execute(
        _LATEST_PRICE_SQL,
        [code, period_date],
    ).fetchall()
    if not rows:
        return None

    trade_date, close = rows[0]
    return trade_date, float(close)


# ---------------------------------------------------------------------------
# 指标结果构造辅助
# ---------------------------------------------------------------------------

def _metric_result(
    value: float | None,
    formula: str,
    inputs: dict,
    reason: str | None = None,
) -> dict:
    """构造单个指标的统一返回结构。

    参数
    ----
    value:
        指标计算结果；无法计算时为 None。
    formula:
        指标公式的字符串表达。
    inputs:
        输入字段明细，每项包含 value、source、period/trade_date 等信息。
    reason:
        value 为 None 时的原因；计算成功时为 None。

    返回
    ----
    dict
        含 value、formula、inputs、reason 四个键的指标结果。
    """
    return {
        "value": value,
        "formula": formula,
        "inputs": inputs,
        "reason": reason,
    }


def _input_value(
    value,
    source: str,
    period_text: str | None = None,
) -> dict:
    """构造一个输入字段明细。

    参数
    ----
    value:
        字段原始值，可以为 None。
    source:
        来源标识，例如 ``financial_report.revenue``。
    period_text:
        数据所属报告期；价格等用交易日表示时传 None，再单独补充字段。

    返回
    ----
    dict
        至少包含 value 和 source，存在报告期时包含 period。
    """
    item = {
        "value": value,
        "source": source,
    }
    if period_text is not None:
        item["period"] = period_text
    return item


def _field_input(row: dict | None, field: str, period_text: str) -> dict:
    """从财务行字典取字段并包装成输入明细。

    row 为 None 表示该报告期整行缺失，此时 value 也返回 None，
    但仍保留来源和报告期，方便调用方看出缺的是哪一期。
    """
    value = row[field] if row is not None else None
    if field == "total_shares" and value is not None:
        value = int(value)
    elif value is not None and field not in {"income_missing", "balance_missing"}:
        value = float(value)
    return _input_value(value, f"financial_report.{field}", period_text)


def _price_input(price_row: tuple[date, float] | None) -> dict:
    """把行情查询结果包装成价格输入明细。

    返回结构使用 trade_date 而不是 period，因为实际取到的可能是
    报告期末之前的最近交易日，而不是报告期末当天。
    """
    if price_row is None:
        return {
            "value": None,
            "source": "price_daily.close",
            "trade_date": None,
        }

    trade_date, close = price_row
    trade_date_text = (
        trade_date.isoformat() if hasattr(trade_date, "isoformat") else str(trade_date)
    )
    return {
        "value": float(close),
        "source": "price_daily.close",
        "trade_date": trade_date_text,
    }


# ---------------------------------------------------------------------------
# 各指标计算
# ---------------------------------------------------------------------------

def _compute_gross_margin(
    current_row: dict | None,
    code: str,
    period_text: str,
) -> dict:
    """计算毛利率：gross_profit / revenue。

    口径与边界：
    - 使用同报告期利润表累计口径的 gross_profit 和 revenue；
    - income_missing=True 表示当期利润表缺失，毛利率不可用；
    - revenue 或 gross_profit 为 NULL，或 revenue 为 0 时返回 NULL。
    """
    formula = "gross_profit / revenue"
    inputs = {
        "gross_profit": _field_input(current_row, "gross_profit", period_text),
        "revenue": _field_input(current_row, "revenue", period_text),
    }

    if current_row is None:
        return _metric_result(
            None,
            formula,
            inputs,
            _missing_period_reason(code, period_text),
        )

    revenue = current_row["revenue"]
    gross_profit = current_row["gross_profit"]
    issues: list[str] = []

    if current_row["income_missing"]:
        issues.append("当期利润表缺失（income_missing=True），毛利率不可用")
    if revenue is None:
        issues.append("revenue 缺失")
    elif revenue == 0:
        issues.append("revenue 为 0，无法计算毛利率")
    if gross_profit is None:
        issues.append("gross_profit 缺失")

    if issues:
        return _metric_result(None, formula, inputs, "；".join(issues))

    return _metric_result(gross_profit / revenue, formula, inputs)


def _compute_roe(
    current_row: dict | None,
    code: str,
    period_text: str,
) -> dict:
    """计算 ROE：net_profit / equity。

    口径与边界：
    - 使用同报告期归母净利润与期末归母权益，不做年化、不做期初期末平均；
    - balance_missing=True 表示当期资产负债表缺失，ROE 不可用；
    - net_profit 或 equity 为 NULL，或 equity <= 0 时返回 NULL。
    """
    formula = "net_profit / equity"
    inputs = {
        "net_profit": _field_input(current_row, "net_profit", period_text),
        "equity": _field_input(current_row, "equity", period_text),
    }

    if current_row is None:
        return _metric_result(
            None,
            formula,
            inputs,
            _missing_period_reason(code, period_text),
        )

    net_profit = current_row["net_profit"]
    equity = current_row["equity"]
    issues: list[str] = []

    if current_row["balance_missing"]:
        issues.append("当期资产负债表缺失（balance_missing=True），ROE 不可用")
    if net_profit is None:
        issues.append("net_profit 缺失")
    if equity is None:
        issues.append("equity 缺失")
    elif equity <= 0:
        issues.append("equity <= 0，ROE 不可用")

    if issues:
        return _metric_result(None, formula, inputs, "；".join(issues))

    return _metric_result(net_profit / equity, formula, inputs)


def _compute_revenue_yoy(
    current_row: dict | None,
    prior_row: dict | None,
    code: str,
    period_text: str,
    prior_period_text: str,
) -> dict:
    """计算营业收入同比增速。

    公式：
        (revenue_current - revenue_prior) / revenue_prior

    边界：
    - 优先使用累计口径的 revenue，不还原单季；
    - 本期或上年同期 revenue 缺失、上年同期为 0 时返回 NULL；
    - 上年同期是日历上的同一天（年份减一），不是上一季度。
    """
    formula = "(revenue_current - revenue_prior) / revenue_prior"
    inputs = {
        "revenue_current": _field_input(current_row, "revenue", period_text),
        "revenue_prior": _field_input(prior_row, "revenue", prior_period_text),
    }

    if current_row is None:
        return _metric_result(
            None,
            formula,
            inputs,
            _missing_period_reason(code, period_text),
        )

    revenue_current = current_row["revenue"]
    revenue_prior = prior_row["revenue"] if prior_row is not None else None
    issues: list[str] = []

    if revenue_current is None:
        issues.append("revenue_current 缺失")
    if prior_row is None:
        issues.append(f"上年同期（{prior_period_text}）财务数据缺失")
    elif revenue_prior is None:
        issues.append(f"上年同期（{prior_period_text}）revenue_prior 缺失")
    elif revenue_prior == 0:
        issues.append("revenue_prior 为 0，无法计算同比")

    if issues:
        return _metric_result(None, formula, inputs, "；".join(issues))

    return _metric_result(
        (revenue_current - revenue_prior) / revenue_prior,
        formula,
        inputs,
    )


def _compute_profit_yoy(
    current_row: dict | None,
    prior_row: dict | None,
    code: str,
    period_text: str,
    prior_period_text: str,
) -> dict:
    """计算归母净利润同比增速。

    公式：
        (net_profit_current - net_profit_prior) / net_profit_prior

    边界：
    - 本期或上年同期 net_profit 缺失、上年同期为 0 时返回 NULL；
    - 按业务规则，基期为负时仍按同一公式计算，不额外改写方向。
    """
    formula = "(net_profit_current - net_profit_prior) / net_profit_prior"
    inputs = {
        "net_profit_current": _field_input(current_row, "net_profit", period_text),
        "net_profit_prior": _field_input(prior_row, "net_profit", prior_period_text),
    }

    if current_row is None:
        return _metric_result(
            None,
            formula,
            inputs,
            _missing_period_reason(code, period_text),
        )

    net_profit_current = current_row["net_profit"]
    net_profit_prior = prior_row["net_profit"] if prior_row is not None else None
    issues: list[str] = []

    if net_profit_current is None:
        issues.append("net_profit_current 缺失")
    if prior_row is None:
        issues.append(f"上年同期（{prior_period_text}）财务数据缺失")
    elif net_profit_prior is None:
        issues.append(f"上年同期（{prior_period_text}）net_profit_prior 缺失")
    elif net_profit_prior == 0:
        issues.append("net_profit_prior 为 0，无法计算同比")

    if issues:
        return _metric_result(None, formula, inputs, "；".join(issues))

    return _metric_result(
        (net_profit_current - net_profit_prior) / net_profit_prior,
        formula,
        inputs,
    )


def _build_ttm_net_profit(
    current_row: dict | None,
    prior_annual_row: dict | None,
    prior_ytd_row: dict | None,
    period_text: str,
    prior_period_text: str,
    prior_annual_text: str,
    is_annual: bool,
) -> tuple[float | None, dict]:
    """构造 TTM 归母净利润及其可追溯输入明细。

    口径：
    - 年报期间（12-31）：TTM 净利润 = 当年 net_profit；
    - 非年报期间：TTM = 本期累计 + 上年年报 - 上年同期累计；
    - 任一分项缺失时 TTM 为 None。

    返回
    ----
    tuple[float | None, dict]
        ``(ttm_value, ttm_input)``。ttm_input 的 components 中保留每个
        分项的原始值、来源和报告期，便于核对计算过程。
    """
    current_input = _field_input(current_row, "net_profit", period_text)

    if is_annual:
        ttm_input = {
            "value": current_input["value"],
            "source": "financial_report.net_profit",
            "formula": "net_profit（年报期间直接使用当年净利润）",
            "components": {
                "current_annual": current_input,
            },
        }
        return current_input["value"], ttm_input

    prior_annual_input = _field_input(
        prior_annual_row,
        "net_profit",
        prior_annual_text,
    )
    prior_ytd_input = _field_input(
        prior_ytd_row,
        "net_profit",
        prior_period_text,
    )
    components = {
        "current_ytd": current_input,
        "prior_annual": prior_annual_input,
        "prior_ytd": prior_ytd_input,
    }

    # 三个分项都非空才能相加；任何一个缺失都让 TTM 保持 None，
    # 不能用 0 代替缺失分项。
    if all(item["value"] is not None for item in components.values()):
        ttm_value = (
            current_input["value"]
            + prior_annual_input["value"]
            - prior_ytd_input["value"]
        )
    else:
        ttm_value = None

    ttm_input = {
        "value": ttm_value,
        "source": "financial_report.net_profit",
        "formula": "current_ytd + prior_annual - prior_ytd",
        "components": components,
    }
    return ttm_value, ttm_input


def _compute_pe(
    current_row: dict | None,
    prior_annual_row: dict | None,
    prior_ytd_row: dict | None,
    price_row: tuple[date, float] | None,
    code: str,
    period_text: str,
    prior_period_text: str,
    prior_annual_text: str,
    is_annual: bool,
) -> dict:
    """计算市盈率 PE：price * total_shares / net_profit_ttm。

    口径与边界：
    - price 为报告期末或之前最近一个交易日的不复权收盘价；
    - total_shares 为当期期末总股本；
    - net_profit_ttm 为 TTM 归母净利润；
    - 价格、股本、TTM 净利润任一缺失，或 total_shares <= 0、
      TTM 净利润 <= 0 时返回 NULL（亏损公司 PE 无意义）。
    """
    formula = "price * total_shares / net_profit_ttm"
    ttm_value, ttm_input = _build_ttm_net_profit(
        current_row,
        prior_annual_row,
        prior_ytd_row,
        period_text,
        prior_period_text,
        prior_annual_text,
        is_annual,
    )
    inputs = {
        "price": _price_input(price_row),
        "total_shares": _field_input(current_row, "total_shares", period_text),
        "net_profit_ttm": ttm_input,
    }

    if current_row is None:
        return _metric_result(
            None,
            formula,
            inputs,
            _missing_period_reason(code, period_text),
        )

    price = inputs["price"]["value"]
    total_shares = current_row["total_shares"]
    issues: list[str] = []

    if total_shares is None:
        issues.append("total_shares 缺失")
    elif total_shares <= 0:
        issues.append("total_shares <= 0，无法计算 PE")
    if price is None:
        issues.append(f"price_daily 中不存在 {period_text} 及之前的收盘价")

    # 按年报/非年报分别说明 TTM 缺的是哪个分项，方便定位数据缺口。
    if is_annual:
        if current_row["net_profit"] is None:
            issues.append("net_profit 缺失，无法计算 TTM 净利润")
    else:
        if current_row["net_profit"] is None:
            issues.append("本期 net_profit 缺失，无法计算 TTM 净利润")
        if prior_annual_row is None:
            issues.append(
                f"上年年报（{prior_annual_text}）财务数据缺失，无法计算 TTM 净利润"
            )
        elif prior_annual_row["net_profit"] is None:
            issues.append(
                f"上年年报（{prior_annual_text}）net_profit 缺失，无法计算 TTM 净利润"
            )
        if prior_ytd_row is None:
            issues.append(
                f"上年同期（{prior_period_text}）财务数据缺失，无法计算 TTM 净利润"
            )
        elif prior_ytd_row["net_profit"] is None:
            issues.append(
                f"上年同期（{prior_period_text}）net_profit 缺失，无法计算 TTM 净利润"
            )

    if ttm_value is not None and ttm_value <= 0:
        issues.append("TTM 净利润 <= 0，PE 不可用")

    if issues:
        return _metric_result(None, formula, inputs, "；".join(issues))

    return _metric_result(price * total_shares / ttm_value, formula, inputs)


def _compute_pb(
    current_row: dict | None,
    price_row: tuple[date, float] | None,
    code: str,
    period_text: str,
) -> dict:
    """计算市净率 PB：price * total_shares / equity。

    口径与边界：
    - price 为报告期末或之前最近一个交易日的不复权收盘价；
    - total_shares 为当期期末总股本；
    - balance_missing=True 表示当期资产负债表缺失，PB 不可用；
    - 价格、股本、归母权益任一缺失，或 total_shares <= 0、
      equity <= 0 时返回 NULL。
    """
    formula = "price * total_shares / equity"
    inputs = {
        "price": _price_input(price_row),
        "total_shares": _field_input(current_row, "total_shares", period_text),
        "equity": _field_input(current_row, "equity", period_text),
    }

    if current_row is None:
        return _metric_result(
            None,
            formula,
            inputs,
            _missing_period_reason(code, period_text),
        )

    price = inputs["price"]["value"]
    total_shares = current_row["total_shares"]
    equity = current_row["equity"]
    issues: list[str] = []

    if current_row["balance_missing"]:
        issues.append("当期资产负债表缺失（balance_missing=True），PB 不可用")
    if total_shares is None:
        issues.append("total_shares 缺失")
    elif total_shares <= 0:
        issues.append("total_shares <= 0，无法计算 PB")
    if price is None:
        issues.append(f"price_daily 中不存在 {period_text} 及之前的收盘价")
    if equity is None:
        issues.append("equity 缺失")
    elif equity <= 0:
        issues.append("equity <= 0，PB 不可用")

    if issues:
        return _metric_result(None, formula, inputs, "；".join(issues))

    return _metric_result(price * total_shares / equity, formula, inputs)


# ---------------------------------------------------------------------------
# 单期指标计算核心与多年度趋势辅助
# ---------------------------------------------------------------------------

def _calculate_period_metrics(
    conn: duckdb.DuckDBPyConnection,
    normalized_code: str,
    metric_names: list[str],
    period_date: date,
) -> dict[str, dict]:
    """在已打开的数据库连接上计算单只股票、单个报告期的全部指标。

    参数
    ----
    conn:
        已打开的 DuckDB 连接。
    normalized_code:
        校验后的 6 位股票代码。
    metric_names:
        校验、去重后的指标名列表。
    period_date:
        解析后的报告期日期。

    返回
    ----
    dict[str, dict]
        指标名到 ``value / formula / inputs / reason`` 结果的映射；
    只负责按现有口径计算，不访问数据库连接之外的外部资源。

    说明
    ----
    calc_metrics 与 calc_metrics_series 共用本函数，保证单期与趋势查询
    使用完全相同的指标公式、缺失标记和价格回溯逻辑，避免两套口径漂移。
    """
    period_text = period_date.isoformat()
    prior_period_date = _prior_year_date(period_date)
    prior_period_text = prior_period_date.isoformat()
    prior_annual_date = date(period_date.year - 1, 12, 31)
    prior_annual_text = prior_annual_date.isoformat()
    is_annual = _is_annual_period(period_date)

    # 根据请求的指标决定需要额外查询哪些数据，避免无意义 IO。
    metric_set = set(metric_names)
    needs_prior_ytd = bool(
        metric_set & {"revenue_yoy", "profit_yoy"}
        or ("pe" in metric_set and not is_annual)
    )
    needs_prior_annual = "pe" in metric_set and not is_annual
    needs_price = bool(metric_set & {"pe", "pb"})

    current_row = _load_financial_row(conn, normalized_code, period_date)
    prior_row = None
    prior_annual_row = None
    price_row = None

    # 当期整行缺失时，所有指标都直接返回“报告期数据不存在”，
    # 不需要再查询上年同期和行情。
    if current_row is not None:
        if needs_prior_ytd:
            prior_row = _load_financial_row(
                conn,
                normalized_code,
                prior_period_date,
            )
        if needs_prior_annual:
            prior_annual_row = _load_financial_row(
                conn,
                normalized_code,
                prior_annual_date,
            )
        if needs_price:
            price_row = _load_latest_price(
                conn,
                normalized_code,
                period_date,
            )

    # 按调用方请求顺序计算指标。
    results: dict[str, dict] = {}
    for name in metric_names:
        if name == "gross_margin":
            results[name] = _compute_gross_margin(
                current_row,
                normalized_code,
                period_text,
            )
        elif name == "roe":
            results[name] = _compute_roe(
                current_row,
                normalized_code,
                period_text,
            )
        elif name == "revenue_yoy":
            results[name] = _compute_revenue_yoy(
                current_row,
                prior_row,
                normalized_code,
                period_text,
                prior_period_text,
            )
        elif name == "profit_yoy":
            results[name] = _compute_profit_yoy(
                current_row,
                prior_row,
                normalized_code,
                period_text,
                prior_period_text,
            )
        elif name == "pe":
            results[name] = _compute_pe(
                current_row,
                prior_annual_row,
                prior_row,
                price_row,
                normalized_code,
                period_text,
                prior_period_text,
                prior_annual_text,
                is_annual,
            )
        elif name == "pb":
            results[name] = _compute_pb(
                current_row,
                price_row,
                normalized_code,
                period_text,
            )
    return results


def _validate_series_periods(periods: object) -> list[date] | None:
    """校验趋势查询的 periods 参数并升序去重。

    参数
    ----
    periods:
        ``None`` 表示由数据库自动选择可用年报期；否则必须是非空列表/元组，
        元素为 ``YYYY-MM-DD`` 或 ``YYYYMMDD`` 字符串。

    返回
    ----
    list[date] | None
        ``None`` 保留自动选择语义；否则返回去重升序后的报告期日期列表。

    异常
    ----
    ValueError
        periods 不是列表/元组、为空、包含非字符串/非法日期，或去重后
        超过 ``MAX_SERIES_PERIODS`` 期时抛出。
    """
    if periods is None:
        return None
    if not isinstance(periods, (list, tuple)) or not periods:
        raise ValueError(
            "periods 必须是非空列表，例如 ['2020-12-31', '2025-12-31']"
        )

    unique_dates: set[date] = set()
    for item in periods:
        if not isinstance(item, str):
            raise ValueError(f"periods 中的报告期必须是字符串，实际为：{item!r}")
        unique_dates.add(parse_date(item, "periods", allow_compact=True))
    ordered = sorted(unique_dates)
    if len(ordered) > MAX_SERIES_PERIODS:
        raise ValueError(
            f"periods 最多支持 {MAX_SERIES_PERIODS} 期，实际为 {len(ordered)} 期"
        )
    return ordered


def _point_ref(point: dict) -> dict:
    """从数据点中抽取摘要用的 period/value 两字段。"""
    return {
        "period": point["period"],
        "value": point["value"],
    }


def _compute_series_cagr(
    metric: str,
    start_point: dict,
    end_point: dict,
    valid_count: int,
) -> tuple[float | None, str | None]:
    """计算水平类指标首尾复合年均增长率（CAGR）。

    参数
    ----
    metric:
        标准指标名。
    start_point:
        首个有效数据点（含 period/value）。
    end_point:
        最后一个有效数据点（含 period/value）。
    valid_count:
        有效数据点总数。

    返回
    ----
    tuple[float | None, str | None]
        ``(CAGR, reason)``；可计算时 reason 为 None，否则 CAGR 为 None
        并通过 reason 说明原因。

    规则
    ----
    - 仅 roe / gross_margin / pe / pb 等水平类指标参与计算；
    - 首尾值都必须大于 0，亏损/负值/0 时 CAGR 无明确含义；
    - 跨年数优先按日历年差计算（同日同月，如各年 12-31 年报）；
      首尾月日不同时退回实际天数 / 365.25，避免闰年造成 2020→2022
      被算成 1.9986 年；
    - 有效点不足 2 个或首尾日期相同也返回 None。
    """
    if metric not in SERIES_CAGR_METRICS:
        return (
            None,
            "CAGR 仅适用于水平类指标 roe / gross_margin / pe / pb；"
            "revenue_yoy 与 profit_yoy 本身已是增长率",
        )
    if valid_count < 2:
        return None, "有效数据点不足 2 个，无法计算 CAGR"

    start_value = start_point.get("value")
    end_value = end_point.get("value")
    if start_value is None or end_value is None:
        return None, "首尾有效数据点缺失，无法计算 CAGR"
    if start_value <= 0 or end_value <= 0:
        return None, "首尾值必须均大于 0 才能计算 CAGR"

    start_date = date.fromisoformat(start_point["period"])
    end_date = date.fromisoformat(end_point["period"])
    if (start_date.month, start_date.day) == (end_date.month, end_date.day):
        elapsed_years = float(end_date.year - start_date.year)
    else:
        elapsed_years = (end_date - start_date).days / 365.25
    if elapsed_years <= 0:
        return None, "首尾报告期跨度不足一年，无法计算 CAGR"

    cagr = (end_value / start_value) ** (1.0 / elapsed_years) - 1.0
    if not math.isfinite(cagr):
        return None, "CAGR 计算结果不是有限数值"
    return cagr, None


def _build_metric_series(
    metric: str,
    points: list[dict],
    formula: str | None,
) -> dict:
    """根据某指标的逐年数据点生成摘要统计。

    参数
    ----
    metric:
        标准指标名。
    points:
        按报告期升序排列的数据点列表，每项含
        ``period / value / status / reason``。
    formula:
        指标公式；用于帮助 compose 解释口径。

    返回
    ----
    dict
        包含 formula、unit、status、points、start、end、change、
        direction、avg、high、low、CAGR、CAGR_reason、missing_periods、
        issues 的指标序列结果。

    规则
    ----
    - start / end 取首/末个有效数据点，而不是强行用缺失的边界点；
    - change = end.value - start.value，direction 取 up / down / flat；
    - 有效点不足 2 个时 change、direction、CAGR 均为 None 并写入 issues；
    - avg/high/low 只在有效点上计算，缺失期不补 0。
    """
    valid_points = [point for point in points if point["status"] == "ok"]
    missing_periods = [
        point["period"] for point in points if point["status"] != "ok"
    ]
    issues: list[str] = []
    if missing_periods:
        issues.append(
            "以下报告期指标缺失或不可计算：" + "、".join(missing_periods)
        )

    start = _point_ref(valid_points[0]) if valid_points else None
    end = _point_ref(valid_points[-1]) if valid_points else None

    change: float | None = None
    direction: str | None = None
    if len(valid_points) >= 2:
        change = end["value"] - start["value"]
        if change > 0:
            direction = "up"
        elif change < 0:
            direction = "down"
        else:
            direction = "flat"
    elif len(valid_points) == 1:
        issues.append("有效数据点不足 2 个，无法计算变化与方向")
    else:
        issues.append("所有报告期指标均缺失，无法计算趋势")

    if valid_points:
        values = [point["value"] for point in valid_points]
        average = sum(values) / len(values)
        high_point = max(valid_points, key=lambda point: point["value"])
        low_point = min(valid_points, key=lambda point: point["value"])
        high = _point_ref(high_point)
        low = _point_ref(low_point)
    else:
        average = None
        high = None
        low = None

    if start is not None and end is not None:
        cagr, cagr_reason = _compute_series_cagr(
            metric,
            start,
            end,
            len(valid_points),
        )
    else:
        cagr = None
        cagr_reason = "有效数据点不足 2 个，无法计算 CAGR"
    if cagr_reason and cagr_reason.startswith("有效数据点不足"):
        issues.append(cagr_reason)

    if not valid_points:
        status = "missing"
    elif missing_periods:
        status = "partial"
    else:
        status = "ok"

    return {
        "formula": formula,
        "unit": METRIC_UNITS.get(metric),
        "status": status,
        "points": points,
        "start": start,
        "end": end,
        "change": change,
        "direction": direction,
        "avg": average,
        "high": high,
        "low": low,
        "CAGR": cagr,
        "CAGR_reason": cagr_reason,
        "missing_periods": missing_periods,
        "issues": issues,
    }


# ---------------------------------------------------------------------------
# 对外工具接口
# ---------------------------------------------------------------------------

# 统一工具守卫：参数绑定校验、10 秒超时兜底、异常归一和调用审计。
@tool_guard()
def calc_metrics(
    code: str,
    metrics: list[str],
    period: str,
    *,
    db_path: str | Path | None = None,
) -> dict:
    """按股票代码、报告期计算指定财务指标。

    参数
    ----
    code:
        6 位股票代码字符串，例如 ``"601088"``；允许首尾空白。
    metrics:
        需要计算的指标名称列表，可选值：
        ``roe``、``gross_margin``、``revenue_yoy``、``profit_yoy``、
        ``pe``、``pb``。重复的指标名按首次出现顺序去重。
    period:
        报告期，支持 ``YYYY-MM-DD`` 和 ``YYYYMMDD`` 两种格式；
        返回结果中的 period 统一为 ``YYYY-MM-DD``。
    db_path:
        可选数据库路径，主要供测试或显式指定数据文件使用；
        默认读取项目 ``data/research_lens.duckdb``。

    返回
    ----
    dict
        结构如下::

            {
                "code": "601088",
                "company_name": "中国神华",
                "period": "2025-12-31",
                "metrics": {
                    "gross_margin": {
                        "value": 0.350781,
                        "formula": "gross_profit / revenue",
                        "inputs": {
                            "gross_profit": {
                                "value": 103451000000.0,
                                "source": "financial_report.gross_profit",
                                "period": "2025-12-31",
                            },
                            "revenue": {...},
                        },
                        "reason": None,
                    },
                    ...
                },
            }

        - 比率指标返回小数，不返回百分数；
        - 指标无法计算时 ``value`` 为 None，``reason`` 说明原因，
          ``inputs`` 仍保留原始值（缺失项为 None）便于排查；
        - 股票或报告期不存在时不会抛异常，而是返回对应指标为 None 的结构。

    异常
    ----
    ValueError
        ``code``、``period`` 或 ``metrics`` 不合法。
    RuntimeError
        数据库文件不存在，或读取表结构、执行查询失败。

    说明
    ----
    - 只读查询，直接从财务/行情表实时计算，不写物理指标表；
    - 毛利率、ROE、同比基于 ``financial_report`` 的 YTD 累计口径；
    - PE 使用 TTM 归母净利润；PE/PB 的股价取报告期末及之前最近
      一个交易日的收盘价，股本取当期期末总股本。
    """
    # 1. 先校验全部参数，非法输入不应触发任何数据库 IO。
    normalized_code = validate_stock_code(code)
    metric_names = _validate_metrics(metrics)
    period_date = parse_date(period, "period", allow_compact=True)
    period_text = period_date.isoformat()

    try:
        with open_existing_db(db_path) as conn:
            company_name = _load_company_name(conn, normalized_code)
            results = _calculate_period_metrics(
                conn,
                normalized_code,
                metric_names,
                period_date,
            )
    except duckdb.Error as exc:
        # 缺表、数据库损坏、锁冲突等底层错误统一包装为工具层异常。
        raise RuntimeError(
            errors.database_query_failed_error(
                normalized_code,
                period_text,
                exc,
            )
        ) from exc

    return {
        "code": normalized_code,
        "company_name": company_name,
        "period": period_text,
        "metrics": results,
    }


@tool_guard(timeout_seconds=30.0)
def calc_metrics_series(
    code: str,
    metrics: list[str],
    periods: list[str] | None = None,
    *,
    db_path: str | Path | None = None,
) -> dict:
    """按股票代码和多个报告期计算指标序列与趋势摘要。

    参数
    ----
    code:
        6 位股票代码字符串，例如 ``"601088"``；允许首尾空白。
    metrics:
        需要计算趋势的指标名称列表，可选值与 ``calc_metrics`` 相同；
        重复指标按首次出现顺序去重。
    periods:
        可选报告期列表，元素支持 ``YYYY-MM-DD`` 或 ``YYYYMMDD``；内部会
        去重并升序排列，最多 ``MAX_SERIES_PERIODS``（12）期。
        传 ``None`` 时自动读取该股票在财务表中已有的年报期（12-31），
        按升序保留最近 12 期；显式传空列表会抛 ``ValueError``。
    db_path:
        可选数据库路径，默认项目 ``data/research_lens.duckdb``。

    返回
    ----
    dict
        结构如下（节选）::

            {
                "code": "601088",
                "company_name": "中国神华",
                "periods": ["2020-12-31", ...],
                "status": "ok" | "partial" | "missing",
                "metrics": {
                    "roe": {
                        "formula": "net_profit / equity",
                        "unit": "ratio",
                        "status": "partial",
                        "points": [
                            {"period": "2020-12-31", "value": 0.12,
                             "status": "ok", "reason": None},
                            {"period": "2021-06-30", "value": None,
                             "status": "missing", "reason": "..."}
                        ],
                        "start": {"period": "2020-12-31", "value": 0.12},
                        "end": {"period": "2025-12-31", "value": 0.15},
                        "change": 0.03,
                        "direction": "up",
                        "avg": 0.135,
                        "high": {"period": "...", "value": ...},
                        "low": {"period": "...", "value": ...},
                        "CAGR": 0.0456,
                        "CAGR_reason": None,
                        "missing_periods": ["2021-06-30"],
                        "issues": ["以下报告期指标缺失或不可计算：..."]
                    }
                }
            }

        - 每个数据点只保留 period/value/status/reason，不包含单期工具的
          ``inputs``，控制 Prompt 长度；
        - 缺失期 ``value=None``、``status="missing"``，不补 0；
        - start/end 取首个/最后一个有效数据点，有效点不足 2 个时
          change/direction/CAGR 为 None；
        - CAGR 仅对 roe/gross_margin/pe/pb 且在首尾值均 > 0 时计算，
          其余返回 None 并给出 ``CAGR_reason``；
        - 比率类指标 value 仍为小数，展示为百分数由回答层处理。

    异常
    ----
    ValueError
        ``code``、``metrics`` 或 ``periods`` 不合法。
    RuntimeError
        数据库文件不存在，或读取表结构、执行查询失败。
    """
    # 1. 校验参数，非法输入在打开数据库前直接失败。
    normalized_code = validate_stock_code(code)
    metric_names = _validate_metrics(metrics)
    requested_periods = _validate_series_periods(periods)

    try:
        with open_existing_db(db_path) as conn:
            company_name = _load_company_name(conn, normalized_code)

            if requested_periods is None:
                rows = conn.execute(
                    _ANNUAL_PERIODS_SQL,
                    [normalized_code],
                ).fetchall()
                available_periods: list[date] = []
                for row in rows:
                    if not row or row[0] is None:
                        continue
                    raw_period = row[0]
                    if isinstance(raw_period, date):
                        available_periods.append(raw_period)
                    else:
                        available_periods.append(
                            parse_date(str(raw_period)[:10], "period")
                        )
                period_dates = sorted(set(available_periods))[-MAX_SERIES_PERIODS:]
            else:
                period_dates = requested_periods

            period_texts = [item.isoformat() for item in period_dates]
            raw_by_period: list[tuple[str, dict[str, dict]]] = []
            for period_date in period_dates:
                raw_results = _calculate_period_metrics(
                    conn,
                    normalized_code,
                    metric_names,
                    period_date,
                )
                raw_by_period.append((period_date.isoformat(), raw_results))
    except duckdb.Error as exc:
        # 缺表、数据库损坏、锁冲突等底层错误统一包装为工具层异常。
        raise RuntimeError(
            errors.database_query_failed_error(
                normalized_code,
                None,
                exc,
            )
        ) from exc

    # 2. 按指标整理逐年数据点与摘要统计。
    metrics_result: dict[str, dict] = {}
    for name in metric_names:
        points: list[dict] = []
        formula: str | None = None
        for period_text, raw_results in raw_by_period:
            raw_metric = raw_results.get(name, {})
            if formula is None:
                formula = raw_metric.get("formula")
            value = raw_metric.get("value")
            if value is None:
                points.append(
                    {
                        "period": period_text,
                        "value": None,
                        "status": "missing",
                        "reason": raw_metric.get("reason"),
                    }
                )
            else:
                points.append(
                    {
                        "period": period_text,
                        "value": float(value),
                        "status": "ok",
                        "reason": None,
                    }
                )
        metrics_result[name] = _build_metric_series(name, points, formula)

    # 3. 顶层状态汇总：全部指标完整为 ok，全部缺失为 missing，其余 partial。
    statuses = [item["status"] for item in metrics_result.values()]
    if not statuses or all(status == "missing" for status in statuses):
        overall_status = "missing"
    elif any(status != "ok" for status in statuses):
        overall_status = "partial"
    else:
        overall_status = "ok"

    return {
        "code": normalized_code,
        "company_name": company_name,
        "periods": period_texts,
        "status": overall_status,
        "metrics": metrics_result,
    }
