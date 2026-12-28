"""股票因子计算工具：动量、价值、质量三类风格因子。

本模块是 Agent 工具层的因子计算入口：给定股票代码（或横截面股票列表）
与基准日期 ``as_of``，从本地 DuckDB 的 ``price_daily``、
``financial_report``、``stock`` 实时计算风格因子，返回可追溯的
``value + formula + inputs + reason`` 结构，供后续回测工具与 Agent 使用。

因子定义与方向
--------------
三个因子均按“数值越大越符合该风格”统一方向，方便后续排序选股：

1. **momentum（动量）**：过去 60 个交易日收益率
   ``latest_close / base_close - 1``，越大表示近期趋势越强；
2. **value（价值）**：盈利收益率与账面市值比的平均
   ``(ttm_net_profit / market_cap + equity / market_cap) / 2``，
   越大表示相对盈利和净资产越便宜；
3. **quality（质量）**：TTM ROE
   ``ttm_net_profit / equity``，越大表示用股东权益赚钱的效率越高。

数据对齐规则
------------
1. **行情对齐**：``as_of`` 及之前最近一个交易日的收盘价作为最新价；
   动量使用该股票在 ``as_of`` 及之前（按交易日倒序）最近 61 条有效
   收盘价，首尾相隔 60 个交易日；
2. **财报对齐**：取 ``period <= as_of - report_lag_days`` 的最新一期
   ``financial_report``；当前数据没有公告披露日期，``report_lag_days``
   用于后续回测时近似模拟披露滞后（默认 0，与 ``calc_metrics`` 一致）；
3. **TTM 口径**：与 ``app.tools.metrics`` 的 PE TTM 口径保持一致：
   年报期直接使用当期 ``net_profit``；非年报期使用
   ``当期 net_profit + 上年年报 net_profit - 上年同期 net_profit``；
4. **总市值**：``as_of 最新收盘价 × 最新报告期 total_shares``。

缺失处理
--------
- 行情不足 61 条、缺少价格、缺少财报、``income_missing`` /
  ``balance_missing`` 为 True、总股本或权益非正、TTM 净利润非正等情况，
  对应因子 ``value`` 返回 ``None``，并在 ``reason`` 中写明具体原因；
- 不把缺失值当 0，不丢弃股票条目，保证横截面股票池稳定；
- 只读本地 DuckDB，不联网、不写库、不落物理因子表。
"""

from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path
from typing import Any

import duckdb

from app.common import errors
from app.common.validation import (
    parse_date,
    validate_non_negative_int,
    validate_stock_code,
)
from app.common.values import (
    to_bool_or_false,
    to_float_or_none,
    to_int_or_none,
)
from app.data.db import open_existing_db
from app.tools.guard import tool_guard


# 支持的因子名称与默认计算顺序。
SUPPORTED_FACTORS = ("momentum", "value", "quality")

# 动量因子回看交易日数量：需要 61 条有效收盘价（首尾相隔 60 个交易日）。
MOMENTUM_LOOKBACK_DAYS = 60

# 因子公式文本，写入返回结构供复核与前端展示。
MOMENTUM_FORMULA = "latest_close / base_close - 1"
VALUE_FORMULA = "(ttm_net_profit / market_cap + equity / market_cap) / 2"
QUALITY_FORMULA = "ttm_net_profit / equity"

# 财务报告查询字段（顺序与 _row_to_financial() 取值一一对应）。
_FINANCIAL_COLUMNS = (
    "period, revenue, net_profit, total_assets, total_liabilities, "
    "equity, minority_interest, operating_cash_flow, gross_profit, "
    "total_shares, income_missing, balance_missing"
)

__all__ = [
    "MOMENTUM_FORMULA",
    "MOMENTUM_LOOKBACK_DAYS",
    "QUALITY_FORMULA",
    "SUPPORTED_FACTORS",
    "VALUE_FORMULA",
    "calc_factor_panel",
    "calc_factors",
]


# ---------------------------------------------------------------------------
# 参数校验与通用工具
# ---------------------------------------------------------------------------


def _validate_factors(factors: object | None) -> list[str]:
    """校验因子名称列表并按首次出现顺序去重；None 返回全部支持因子。"""
    if factors is None:
        return list(SUPPORTED_FACTORS)
    if not isinstance(factors, (list, tuple)) or not factors:
        raise ValueError(
            "factors 必须是非空列表，例如 ['momentum', 'value', 'quality']"
        )
    ordered: list[str] = []
    for item in factors:
        if not isinstance(item, str):
            raise ValueError(f"factors 中的因子名必须是字符串，实际为：{item!r}")
        if item not in SUPPORTED_FACTORS:
            supported = "、".join(SUPPORTED_FACTORS)
            raise ValueError(f"不支持的因子：{item!r}，可选值：{supported}")
        if item not in ordered:
            ordered.append(item)
    return ordered


def _validate_codes(codes: object) -> list[str]:
    """校验横截面股票代码列表并按首次出现顺序去重。"""
    if not isinstance(codes, (list, tuple)) or not codes:
        raise ValueError("codes 必须是非空股票代码列表，例如 ['601088', '600900']")
    ordered: list[str] = []
    for item in codes:
        normalized = validate_stock_code(item, "codes")
        if normalized not in ordered:
            ordered.append(normalized)
    return ordered


def _parse_as_of(as_of: object | None) -> date | None:
    """解析可选的 as_of 日期；支持 YYYY-MM-DD 与 YYYYMMDD。"""
    if as_of is None:
        return None
    return parse_date(as_of, "as_of", allow_compact=True)


def _field_input(value: object, field: str, period_text: str) -> dict[str, Any]:
    """构造财报字段输入明细，统一附带来源表字段与报告期。"""
    return {
        "value": to_float_or_none(value),
        "source": f"financial_report.{field}",
        "period": period_text,
    }


def _price_input(price_row: tuple[date, Any] | None) -> dict[str, Any]:
    """构造收盘价输入明细；price_row 为 (trade_date, close) 或 None。"""
    if price_row is None:
        return {"value": None, "source": "price_daily.close", "trade_date": None}
    trade_date, close = price_row
    trade_date_text = (
        trade_date.isoformat()
        if hasattr(trade_date, "isoformat")
        else str(trade_date)
    )
    return {
        "value": float(close),
        "source": "price_daily.close",
        "trade_date": trade_date_text,
    }


def _factor_result(
    value: float | None,
    formula: str,
    inputs: dict[str, Any],
    reason: str = "",
) -> dict[str, Any]:
    """构造单个因子的统一返回结构。"""
    return {
        "value": value,
        "formula": formula,
        "inputs": inputs,
        "reason": reason,
    }


def _shift_year(period_date: date) -> date:
    """返回上一年同一天；2 月 29 日按 2 月 28 日处理（报告期通常为季末）。"""
    try:
        return period_date.replace(year=period_date.year - 1)
    except ValueError:
        return date(period_date.year - 1, 2, 28)


def _is_annual_period(period_date: date) -> bool:
    """判断报告期是否为年报期（12 月 31 日）。"""
    return period_date.month == 12 and period_date.day == 31


# ---------------------------------------------------------------------------
# 数据库读取
# ---------------------------------------------------------------------------


def _resolve_as_of(
    conn: duckdb.DuckDBPyConnection,
    parsed_as_of: date | None,
) -> date:
    """确定基准日期：显式传入优先，否则取 price_daily 最新交易日。"""
    if parsed_as_of is not None:
        return parsed_as_of
    row = conn.execute("SELECT MAX(trade_date) FROM price_daily").fetchone()
    if row is None or row[0] is None:
        raise RuntimeError("price_daily 中没有可用行情数据，无法确定 as_of 日期")
    return row[0]


def _load_company(
    conn: duckdb.DuckDBPyConnection,
    code: str,
) -> tuple[str | None, str | None]:
    """查询公司名称与行业；股票不存在时返回 (None, None)。"""
    row = conn.execute(
        "SELECT name, industry FROM stock WHERE code = ?",
        [code],
    ).fetchone()
    if row is None:
        return None, None
    return row[0], row[1]


def _load_latest_price(
    conn: duckdb.DuckDBPyConnection,
    code: str,
    as_of: date,
) -> tuple[date, Any] | None:
    """查询 as_of 及之前最近一个交易日的收盘价。"""
    row = conn.execute(
        "SELECT trade_date, close FROM price_daily "
        "WHERE code = ? AND trade_date <= ? AND close IS NOT NULL "
        "ORDER BY trade_date DESC LIMIT 1",
        [code, as_of],
    ).fetchone()
    return (row[0], row[1]) if row is not None else None


def _load_momentum_prices(
    conn: duckdb.DuckDBPyConnection,
    code: str,
    as_of: date,
) -> list[tuple[date, Any]]:
    """按交易日倒序取 as_of 及之前最近 61 条有效收盘价。"""
    rows = conn.execute(
        "SELECT trade_date, close FROM price_daily "
        "WHERE code = ? AND trade_date <= ? AND close IS NOT NULL "
        "ORDER BY trade_date DESC LIMIT ?",
        [code, as_of, MOMENTUM_LOOKBACK_DAYS + 1],
    ).fetchall()
    return [(row[0], row[1]) for row in rows]


def _row_to_financial(row: tuple[Any, ...] | None) -> dict[str, Any] | None:
    """把 financial_report 查询行转换为字段字典；None 原样返回。"""
    if row is None:
        return None
    keys = (
        "period",
        "revenue",
        "net_profit",
        "total_assets",
        "total_liabilities",
        "equity",
        "minority_interest",
        "operating_cash_flow",
        "gross_profit",
        "total_shares",
        "income_missing",
        "balance_missing",
    )
    data = dict(zip(keys, row))
    data["period"] = data["period"]
    data["income_missing"] = to_bool_or_false(data["income_missing"])
    data["balance_missing"] = to_bool_or_false(data["balance_missing"])
    return data


def _load_latest_financial(
    conn: duckdb.DuckDBPyConnection,
    code: str,
    cutoff: date,
) -> dict[str, Any] | None:
    """查询 period <= cutoff 的最新一期财务报告。"""
    row = conn.execute(
        f"SELECT {_FINANCIAL_COLUMNS} FROM financial_report "
        "WHERE code = ? AND period <= ? "
        "ORDER BY period DESC LIMIT 1",
        [code, cutoff],
    ).fetchone()
    return _row_to_financial(row)


def _load_financial_by_period(
    conn: duckdb.DuckDBPyConnection,
    code: str,
    period: date,
) -> dict[str, Any] | None:
    """按代码与精确报告期查询财务报告（用于 TTM 上年同期/上年年报）。"""
    row = conn.execute(
        f"SELECT {_FINANCIAL_COLUMNS} FROM financial_report "
        "WHERE code = ? AND period = ?",
        [code, period],
    ).fetchone()
    return _row_to_financial(row)


# ---------------------------------------------------------------------------
# 因子计算内部实现
# ---------------------------------------------------------------------------


def _compute_momentum(prices: list[tuple[date, Any]]) -> dict[str, Any]:
    """根据倒序收盘价列表计算动量因子。"""
    inputs: dict[str, Any] = {
        "lookback_trading_days": MOMENTUM_LOOKBACK_DAYS,
    }
    needed = MOMENTUM_LOOKBACK_DAYS + 1
    if len(prices) < needed:
        latest_row = prices[0] if prices else None
        inputs["latest_close"] = _price_input(latest_row)
        inputs["base_close"] = {"value": None, "source": "price_daily.close", "trade_date": None}
        return _factor_result(
            None,
            MOMENTUM_FORMULA,
            inputs,
            f"行情不足 {needed} 个交易日（仅有 {len(prices)} 条有效收盘价），无法计算动量",
        )

    latest_row = prices[0]
    base_row = prices[-1]
    latest_close = float(latest_row[1])
    base_close = float(base_row[1])
    inputs["latest_close"] = _price_input(latest_row)
    inputs["base_close"] = _price_input(base_row)
    if base_close <= 0:
        return _factor_result(
            None,
            MOMENTUM_FORMULA,
            inputs,
            f"{MOMENTUM_LOOKBACK_DAYS} 个交易日前收盘价 <= 0，无法计算动量",
        )
    return _factor_result(
        latest_close / base_close - 1,
        MOMENTUM_FORMULA,
        inputs,
    )


def _build_ttm_net_profit(
    conn: duckdb.DuckDBPyConnection,
    code: str,
    current: dict[str, Any],
) -> dict[str, Any]:
    """基于最新报告期计算 TTM 归母净利润及相关输入/问题列表。

    返回字典包含 ``value / formula / inputs / issues``；口径与
    ``app.tools.metrics`` 的 PE TTM 保持一致。
    """
    period_date: date = current["period"]
    period_text = period_date.isoformat()
    inputs: dict[str, Any] = {
        "net_profit_current": _field_input(
            current["net_profit"], "net_profit", period_text
        ),
    }
    issues: list[str] = []
    if current["income_missing"]:
        issues.append("当期利润表缺失（income_missing=True），TTM 净利润不可用")

    if _is_annual_period(period_date):
        if current["net_profit"] is None:
            issues.append("net_profit_current 缺失")
        value = (
            None
            if current["net_profit"] is None
            else float(current["net_profit"])
        )
        return {
            "value": value,
            "formula": "net_profit_current",
            "inputs": inputs,
            "issues": issues,
        }

    prior_ytd_date = _shift_year(period_date)
    prior_annual_date = date(period_date.year - 1, 12, 31)
    prior_ytd = _load_financial_by_period(conn, code, prior_ytd_date)
    prior_annual = _load_financial_by_period(conn, code, prior_annual_date)
    prior_ytd_text = prior_ytd_date.isoformat()
    prior_annual_text = prior_annual_date.isoformat()
    inputs["net_profit_prior_annual"] = _field_input(
        prior_annual["net_profit"] if prior_annual is not None else None,
        "net_profit",
        prior_annual_text,
    )
    inputs["net_profit_prior_ytd"] = _field_input(
        prior_ytd["net_profit"] if prior_ytd is not None else None,
        "net_profit",
        prior_ytd_text,
    )

    if current["net_profit"] is None:
        issues.append("net_profit_current 缺失")
    if prior_annual is None:
        issues.append(f"上年年报（{prior_annual_text}）财务数据缺失")
    elif prior_annual["net_profit"] is None:
        issues.append(f"上年年报（{prior_annual_text}）net_profit 缺失")
    if prior_ytd is None:
        issues.append(f"上年同期（{prior_ytd_text}）财务数据缺失")
    elif prior_ytd["net_profit"] is None:
        issues.append(f"上年同期（{prior_ytd_text}）net_profit 缺失")

    value: float | None = None
    if (
        current["net_profit"] is not None
        and prior_annual is not None
        and prior_annual["net_profit"] is not None
        and prior_ytd is not None
        and prior_ytd["net_profit"] is not None
    ):
        value = float(
            current["net_profit"]
            + prior_annual["net_profit"]
            - prior_ytd["net_profit"]
        )
    return {
        "value": value,
        "formula": (
            "net_profit_current + net_profit_prior_annual "
            "- net_profit_prior_ytd"
        ),
        "inputs": inputs,
        "issues": issues,
    }


def _compute_value(
    price_row: tuple[date, Any] | None,
    current: dict[str, Any] | None,
    ttm: dict[str, Any] | None,
    missing_report_reason: str,
) -> dict[str, Any]:
    """计算价值因子：盈利收益率与账面市值比的平均值。"""
    inputs: dict[str, Any] = {"price": _price_input(price_row)}
    if current is None or ttm is None:
        return _factor_result(None, VALUE_FORMULA, inputs, missing_report_reason)

    period_text = current["period"].isoformat()
    inputs["total_shares"] = _field_input(
        current["total_shares"], "total_shares", period_text
    )
    inputs["ttm_net_profit"] = {
        "value": ttm["value"],
        "source": "financial_report.net_profit(TTM)",
        "formula": ttm["formula"],
        "period": period_text,
    }
    inputs["equity"] = _field_input(current["equity"], "equity", period_text)

    issues: list[str] = list(ttm["issues"])
    if current["balance_missing"]:
        issues.append("当期资产负债表缺失（balance_missing=True），价值因子不可用")
    price = inputs["price"]["value"]
    if price is None:
        issues.append("price_daily 中不存在 as_of 及之前的收盘价")
    total_shares = to_int_or_none(current["total_shares"])
    if total_shares is None:
        issues.append("total_shares 缺失")
    elif total_shares <= 0:
        issues.append("total_shares <= 0，无法计算总市值")
    ttm_value = ttm["value"]
    if ttm_value is not None and ttm_value <= 0:
        issues.append("TTM 净利润 <= 0，价值因子不可用")
    equity = to_float_or_none(current["equity"])
    if equity is None:
        issues.append("equity 缺失")
    elif equity <= 0:
        issues.append("equity <= 0，价值因子不可用")
    if issues:
        return _factor_result(None, VALUE_FORMULA, inputs, "；".join(issues))

    market_cap = float(price) * float(total_shares)
    earnings_yield = float(ttm_value) / market_cap
    book_to_price = equity / market_cap
    inputs["market_cap"] = {
        "value": market_cap,
        "formula": "price * total_shares",
    }
    inputs["earnings_yield"] = {
        "value": earnings_yield,
        "formula": "ttm_net_profit / market_cap",
    }
    inputs["book_to_price"] = {
        "value": book_to_price,
        "formula": "equity / market_cap",
    }
    return _factor_result(
        (earnings_yield + book_to_price) / 2,
        VALUE_FORMULA,
        inputs,
    )


def _compute_quality(
    current: dict[str, Any] | None,
    ttm: dict[str, Any] | None,
    missing_report_reason: str,
) -> dict[str, Any]:
    """计算质量因子：TTM 归母净利润 / 期末归母权益。"""
    if current is None or ttm is None:
        return _factor_result(
            None,
            QUALITY_FORMULA,
            {"ttm_net_profit": {"value": None}, "equity": {"value": None}},
            missing_report_reason,
        )
    period_text = current["period"].isoformat()
    inputs: dict[str, Any] = {
        "ttm_net_profit": {
            "value": ttm["value"],
            "source": "financial_report.net_profit(TTM)",
            "formula": ttm["formula"],
            "period": period_text,
        },
        "equity": _field_input(current["equity"], "equity", period_text),
    }
    issues: list[str] = list(ttm["issues"])
    if current["balance_missing"]:
        issues.append("当期资产负债表缺失（balance_missing=True），质量因子不可用")
    equity = to_float_or_none(current["equity"])
    if equity is None:
        issues.append("equity 缺失")
    elif equity <= 0:
        issues.append("equity <= 0，质量因子不可用")
    if issues:
        return _factor_result(None, QUALITY_FORMULA, inputs, "；".join(issues))
    return _factor_result(
        float(ttm["value"]) / equity,
        QUALITY_FORMULA,
        inputs,
    )


def _calc_factors_with_conn(
    conn: duckdb.DuckDBPyConnection,
    code: str,
    as_of_date: date,
    factor_names: list[str],
    report_lag_days: int,
) -> dict[str, Any]:
    """使用已打开的连接计算单只股票在基准日的指定因子。"""
    # 先读公司、最近交易日价格与动量窗口价格；财报按披露滞后天数截断。
    company_name, industry = _load_company(conn, code)
    price_row = _load_latest_price(conn, code, as_of_date)
    momentum_prices = _load_momentum_prices(conn, code, as_of_date)

    cutoff = as_of_date - timedelta(days=report_lag_days)
    current = _load_latest_financial(conn, code, cutoff)
    ttm: dict[str, Any] | None = None
    missing_report_reason = (
        f"financial_report 中不存在 {code} 在 {cutoff.isoformat()} 及之前"
        f"可用报告期的数据（report_lag_days={report_lag_days}）"
    )
    if current is not None:
        ttm = _build_ttm_net_profit(conn, code, current)

    # 按因子名分发计算；缺失数据的因子由各自计算函数返回 value=None + reason。
    results: dict[str, Any] = {}
    for name in factor_names:
        if name == "momentum":
            results[name] = _compute_momentum(momentum_prices)
        elif name == "value":
            results[name] = _compute_value(
                price_row,
                current,
                ttm,
                missing_report_reason,
            )
        elif name == "quality":
            results[name] = _compute_quality(
                current,
                ttm,
                missing_report_reason,
            )

    return {
        "code": code,
        "company_name": company_name,
        "industry": industry,
        "as_of": as_of_date.isoformat(),
        "trade_date": (
            price_row[0].isoformat() if price_row is not None else None
        ),
        "report_period": (
            current["period"].isoformat() if current is not None else None
        ),
        "report_lag_days": report_lag_days,
        "factors": results,
    }


# ---------------------------------------------------------------------------
# 对外工具接口
# ---------------------------------------------------------------------------


@tool_guard()
def calc_factors(
    code: str,
    as_of: str | None = None,
    factors: list[str] | None = None,
    *,
    report_lag_days: int = 0,
    db_path: str | Path | None = None,
) -> dict:
    """计算单只股票在基准日的风格因子。

    参数
    ----
    code:
        6 位股票代码字符串，例如 ``"601088"``；允许首尾空白。
    as_of:
        可选基准日期，支持 ``YYYY-MM-DD`` 和 ``YYYYMMDD``；不传时使用
        ``price_daily`` 中最新交易日。
    factors:
        需要计算的因子列表，默认全部；可选值：
        ``momentum``（动量）、``value``（价值）、``quality``（质量）。
        重复因子按首次出现顺序去重。
    report_lag_days:
        财务报告披露滞后天数（非负整数，默认 0）；只有
        ``period <= as_of - report_lag_days`` 的财报才会被使用。
    db_path:
        可选数据库路径，主要供测试或显式指定数据文件使用；默认读取项目
        ``data/research_lens.duckdb``。

    返回
    ----
    dict
        包含 ``code / company_name / industry / as_of / trade_date /
        report_period / report_lag_days / factors``；每个因子包含
        ``value / formula / inputs / reason``。缺失数据时 ``value`` 为
        ``None`` 且 ``reason`` 说明原因。

    异常
    ----
    ValueError
        股票代码、日期、因子列表或 report_lag_days 不合法。
    RuntimeError
        数据库文件不存在、price_daily 无行情无法确定 as_of，或查询失败。
    """
    # 参数校验通过后才连接数据库；as_of 缺失时从最新交易日推断。
    normalized_code = validate_stock_code(code)
    parsed_as_of = _parse_as_of(as_of)
    factor_names = _validate_factors(factors)
    lag = validate_non_negative_int(report_lag_days, "report_lag_days")

    try:
        with open_existing_db(db_path) as conn:
            as_of_date = _resolve_as_of(conn, parsed_as_of)
            return _calc_factors_with_conn(
                conn,
                normalized_code,
                as_of_date,
                factor_names,
                lag,
            )
    except duckdb.Error as exc:
        raise RuntimeError(
            errors.database_query_failed_error(
                normalized_code,
                parsed_as_of.isoformat() if parsed_as_of is not None else None,
                exc,
            )
        ) from exc


@tool_guard()
def calc_factor_panel(
    as_of: str | None = None,
    factors: list[str] | None = None,
    codes: list[str] | None = None,
    *,
    report_lag_days: int = 0,
    db_path: str | Path | None = None,
) -> dict:
    """计算横截面股票池在基准日的因子面板（供回测按日排序选股）。

    参数
    ----
    as_of:
        可选基准日期；不传时使用 ``price_daily`` 最新交易日。
    factors:
        需要计算的因子列表，默认全部支持因子。
    codes:
        可选股票代码列表；不传时取 ``stock`` 表全部股票并按 code 升序。
        传入时校验格式、去重保序；不存在的代码仍保留条目（因子值为空）。
    report_lag_days:
        财务报告披露滞后天数（非负整数，默认 0）。
    db_path:
        可选数据库路径；默认读取项目 ``data/research_lens.duckdb``。

    返回
    ----
    dict
        包含 ``as_of / trade_date / factors / items``；``items`` 每项结构
        与 ``calc_factors`` 相同，所有股票共用同一个基准日期。

    异常
    ----
    ValueError
        日期、因子列表、股票代码列表或 report_lag_days 不合法。
    RuntimeError
        数据库文件不存在、price_daily 无行情无法确定 as_of，或查询失败。
    """
    parsed_as_of = _parse_as_of(as_of)
    factor_names = _validate_factors(factors)
    lag = validate_non_negative_int(report_lag_days, "report_lag_days")
    explicit_codes = _validate_codes(codes) if codes is not None else None

    try:
        with open_existing_db(db_path) as conn:
            as_of_date = _resolve_as_of(conn, parsed_as_of)
            if explicit_codes is None:
                rows = conn.execute(
                    "SELECT code FROM stock ORDER BY code"
                ).fetchall()
                target_codes = [row[0] for row in rows]
            else:
                target_codes = explicit_codes
            trade_row = conn.execute(
                "SELECT MAX(trade_date) FROM price_daily WHERE trade_date <= ?",
                [as_of_date],
            ).fetchone()
            trade_date = (
                trade_row[0].isoformat()
                if trade_row is not None and trade_row[0] is not None
                else None
            )
            items = [
                _calc_factors_with_conn(
                    conn,
                    code,
                    as_of_date,
                    factor_names,
                    lag,
                )
                for code in target_codes
            ]
    except duckdb.Error as exc:
        raise RuntimeError(
            errors.database_query_failed_error(
                None,
                parsed_as_of.isoformat() if parsed_as_of is not None else None,
                exc,
            )
        ) from exc

    return {
        "as_of": as_of_date.isoformat(),
        "trade_date": trade_date,
        "factors": factor_names,
        "report_lag_days": lag,
        "items": items,
    }
