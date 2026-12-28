"""简单向量化因子回测工具：月度调仓、等权持仓、输出净值曲线。

本模块把因子计算结果串成一条可复核的回测链路：

1. **调仓日历**：取回测区间内每个自然月的第一个交易日作为调仓日
   （``start_date`` 落在月中时，区间第一个交易日作为首次调仓日）；
2. **选股**：每个调仓日调用 ``calc_factor_panel``，按指定因子值从高到低
   排序，取前 ``top_n`` 只有效股票等权持有；因子值为空或非有限、
   调仓日没有有效正收盘价的股票自动跳过；
3. **持仓收益**：调仓后到下一调仓日之间按买入持有计算，权重随各股票
   涨跌自然漂移；停牌或缺少收盘价的交易日沿用前值，当日收益按 0 计；
4. **交易成本**：调仓时按换手率扣费
   ``换手率 = Σ|目标权重 - 当前权重|``，``成本 = 换手率 × 交易成本率``；
   初始建仓（从现金到满仓）换手率为 1.0，持仓全部换掉时换手率为 2.0；
5. **净值曲线**：初始资金 1.0，每个交易日输出收盘后净值与当日收益率，
   输出结构全部可 JSON 序列化。

口径假设
--------
- 只做多、不做空、不加杠杆；现金收益按 0 计；
- 调仓日收盘价成交，因子使用调仓日及之前数据计算（简单回测的理想化
  假设，不模拟盘中冲击成本与滑点）；
- 有效候选不足 ``top_n`` 只时按实际选中数量等权（权重 ``1 / k``），
  没有有效候选时当期空仓并记录 warning；
- 财报通过 ``report_lag_days`` 控制可用时点，默认 90 天，用于近似模拟
  财报披露滞后，降低回测使用未披露财报的未来函数风险；
- 只读本地 DuckDB，不写库、不落物理回测结果表；不计算年化收益、
  最大回撤、Sharpe 与基准对比（由后续绩效指标工具在净值曲线基础上扩展）。
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from datetime import date
from pathlib import Path
from typing import Any

import duckdb
import pandas as pd

from app.common import errors
from app.common.validation import (
    parse_date,
    validate_non_negative_int,
    validate_positive_int,
    validate_stock_code,
)
from app.data.db import open_existing_db
from app.tools.factors import SUPPORTED_FACTORS, calc_factor_panel
from app.tools.guard import tool_guard


# 回测固定的调仓频率与默认参数。
REBALANCE_FREQUENCY = "monthly"
DEFAULT_FACTOR = "momentum"
DEFAULT_TOP_N = 3
DEFAULT_TRANSACTION_COST = 0.001
DEFAULT_REPORT_LAG_DAYS = 90

# 绩效指标年化换算使用的年交易日数。
TRADING_DAYS_PER_YEAR = 252

# 默认基准指数与已知指数名称映射；未在映射中的 6 位代码以代码本身展示。
DEFAULT_BENCHMARK_INDEX = "000300"
BENCHMARK_INDEX_NAMES = {
    "000300": "沪深300",
}

# 初始资金；有持仓时首日净值会先扣除初始建仓成本。
INITIAL_NAV = 1.0

__all__ = [
    "BENCHMARK_INDEX_NAMES",
    "DEFAULT_BENCHMARK_INDEX",
    "DEFAULT_FACTOR",
    "DEFAULT_REPORT_LAG_DAYS",
    "DEFAULT_TOP_N",
    "DEFAULT_TRANSACTION_COST",
    "INITIAL_NAV",
    "REBALANCE_FREQUENCY",
    "TRADING_DAYS_PER_YEAR",
    "run_factor_backtest",
]


# ---------------------------------------------------------------------------
# 参数校验
# ---------------------------------------------------------------------------


def _validate_factor(factor: object) -> str:
    """校验因子名称必须是已支持的风格因子之一。"""
    if not isinstance(factor, str) or factor not in SUPPORTED_FACTORS:
        supported = "、".join(SUPPORTED_FACTORS)
        raise ValueError(
            f"不支持的因子：{factor!r}，可选值：{supported}"
        )
    return factor


def _validate_transaction_cost(value: object) -> float:
    """校验单边交易成本率为非负有限数值。"""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(
            f"transaction_cost 必须是非负有限数值，实际为：{value!r}"
        )
    cost = float(value)
    if not math.isfinite(cost) or cost < 0:
        raise ValueError(
            f"transaction_cost 必须是非负有限数值，实际为：{value!r}"
        )
    return cost


def _validate_risk_free_rate(value: object) -> float:
    """校验年化无风险利率为非负有限数值。"""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(
            f"risk_free_rate 必须是非负有限数值，实际为：{value!r}"
        )
    rate = float(value)
    if not math.isfinite(rate) or rate < 0:
        raise ValueError(
            f"risk_free_rate 必须是非负有限数值，实际为：{value!r}"
        )
    return rate


def _validate_benchmark_index(value: object) -> str | None:
    """校验基准指数代码；None 表示不启用基准对比。

    参数
    ----
    value:
        6 位指数代码字符串（如 ``"000300"``）或 None。

    返回
    ----
    str | None
        规范化后的 6 位指数代码；None 原样返回。

    异常
    ----
    ValueError
        不是字符串、不是 6 位 ASCII 数字字符串时抛出。
    """
    if value is None:
        return None
    if not isinstance(value, str):
        raise ValueError(
            "benchmark_index 必须是 6 位数字字符串或 None，"
            f"实际为：{value!r}"
        )
    normalized = value.strip()
    if (
        len(normalized) != 6
        or not normalized.isascii()
        or not normalized.isdigit()
    ):
        raise ValueError(
            "benchmark_index 必须是 6 位数字字符串或 None，"
            f"实际为：{value!r}"
        )
    return normalized


def _validate_codes(codes: object) -> list[str]:
    """校验显式股票池列表并按首次出现顺序去重。"""
    if not isinstance(codes, (list, tuple)) or not codes:
        raise ValueError(
            "codes 必须是非空股票代码列表，例如 ['601088', '600900']"
        )
    ordered: list[str] = []
    for item in codes:
        normalized = validate_stock_code(item, "codes")
        if normalized not in ordered:
            ordered.append(normalized)
    return ordered


def _parse_optional_date(value: object | None, field_name: str) -> date | None:
    """解析可选日期参数，支持 YYYY-MM-DD 与 YYYYMMDD。"""
    if value is None:
        return None
    return parse_date(value, field_name, allow_compact=True)


# ---------------------------------------------------------------------------
# 数据库读取与行情矩阵
# ---------------------------------------------------------------------------


def _load_universe(
    conn: duckdb.DuckDBPyConnection,
    explicit_codes: list[str] | None,
) -> list[str]:
    """确定回测股票池：显式传入优先，否则取 stock 表全部代码升序。"""
    if explicit_codes is not None:
        return list(explicit_codes)
    rows = conn.execute("SELECT code FROM stock ORDER BY code").fetchall()
    universe = [row[0] for row in rows]
    if not universe:
        raise ValueError("股票池为空：stock 表中没有可用股票")
    return universe


def _load_trading_calendar(
    conn: duckdb.DuckDBPyConnection,
    start_date: date | None,
    end_date: date | None,
) -> list[date]:
    """读取回测区间内的交易日历（price_daily 去重交易日升序）。"""
    query = "SELECT DISTINCT trade_date FROM price_daily WHERE trade_date IS NOT NULL"
    params: list[Any] = []
    if start_date is not None:
        query += " AND trade_date >= ?"
        params.append(start_date)
    if end_date is not None:
        query += " AND trade_date <= ?"
        params.append(end_date)
    query += " ORDER BY trade_date ASC"

    rows = conn.execute(query, params).fetchall()
    calendar = [row[0] for row in rows]
    if not calendar:
        raise ValueError("回测区间内没有可用的交易日行情数据")
    if len(calendar) < 2:
        raise ValueError("回测区间内交易日不足（至少需要 2 个交易日）")
    return calendar


def _load_close_matrix(
    conn: duckdb.DuckDBPyConnection,
    universe: list[str],
    calendar: list[date],
) -> pd.DataFrame:
    """构建交易日 × 股票收盘价矩阵，并按交易日做前向填充。

    说明
    ----
    - 行索引是交易日，列是股票池代码；
    - 缺失收盘价（停牌、未上市等）沿用最近一次已知收盘价，
      首次有行情之前保持 NaN；
    - 非有限收盘价视为缺失，不参与后续收益率计算。
    """
    rows = conn.execute(
        "SELECT code, trade_date, close FROM price_daily "
        "WHERE trade_date >= ? AND trade_date <= ?",
        [calendar[0], calendar[-1]],
    ).fetchall()

    universe_set = set(universe)
    records: list[tuple[date, str, float]] = []
    for code, trade_date, close in rows:
        if code not in universe_set or close is None:
            continue
        try:
            close_value = float(close)
        except (TypeError, ValueError):
            continue
        if not math.isfinite(close_value):
            continue
        records.append((trade_date, code, close_value))

    if not records:
        matrix = pd.DataFrame(
            index=calendar,
            columns=universe,
            dtype="float64",
        )
    else:
        raw = pd.DataFrame(
            records,
            columns=["trade_date", "code", "close"],
        )
        matrix = raw.pivot(
            index="trade_date",
            columns="code",
            values="close",
        )
        matrix = matrix.reindex(index=calendar, columns=universe)
    return matrix.astype("float64").ffill()


def _build_daily_returns(close_matrix: pd.DataFrame) -> pd.DataFrame:
    """由收盘价矩阵计算日收益率矩阵。

    规则
    ----
    - 缺少前一日收盘价、前一日收盘价 <= 0、或当日无价格时，收益率记 0；
    - 停牌日经过前向填充后收盘价不变，收益率自然为 0；
    - 结果中的 NaN / Inf 统一归零，保证后续组合收益计算稳定。
    """
    previous = close_matrix.shift(1)
    valid_previous = previous.notna() & (previous > 0)
    returns = (close_matrix / previous - 1.0).where(valid_previous, 0.0)
    return (
        returns.replace([float("inf"), float("-inf")], 0.0)
        .fillna(0.0)
        .astype("float64")
    )


def _load_benchmark_prices(
    conn: duckdb.DuckDBPyConnection,
    index_code: str,
    calendar: list[date],
) -> tuple[list[float], list[str]]:
    """读取基准指数收盘价并对齐到回测交易日历。

    参数
    ----
    conn:
        已打开的只读 DuckDB 连接。
    index_code:
        规范化后的 6 位基准指数代码。
    calendar:
        回测交易日列表（升序）。

    返回
    ----
    tuple[list[float], list[str]]
        ``(aligned_closes, warnings)``：
        - ``aligned_closes`` 与 ``calendar`` 等长，每个交易日对应的指数收盘价；
          区间内缺失的日期沿用之前最近一个有效收盘价；
        - ``warnings`` 记录缺失填充提示（没有缺失时为空列表）。

    异常
    ----
    RuntimeError
        回测起始日及之前没有任何可用的指数行情时抛出。
    duckdb.Error
        查询失败时向上抛出，由调用方包装成业务异常。

    说明
    ----
    查询范围包含起始日之前的历史收盘价，以便只在区间内缺失个别日期时
    可以用前值填充；非有限或非正的指数收盘价视为无效数据跳过。
    """
    rows = conn.execute(
        "SELECT trade_date, close FROM index_daily "
        "WHERE index_code = ? AND trade_date <= ? AND close IS NOT NULL "
        "ORDER BY trade_date ASC",
        [index_code, calendar[-1]],
    ).fetchall()

    prices: dict[date, float] = {}
    for trade_date, close in rows:
        try:
            close_value = float(close)
        except (TypeError, ValueError):
            continue
        if not math.isfinite(close_value) or close_value <= 0:
            continue
        prices[trade_date] = close_value

    price_dates = sorted(prices)
    aligned_closes: list[float] = []
    missing_count = 0
    pointer = 0
    last_price: float | None = None

    for calendar_date in calendar:
        has_direct_price = False
        while pointer < len(price_dates) and price_dates[pointer] <= calendar_date:
            last_price = prices[price_dates[pointer]]
            if price_dates[pointer] == calendar_date:
                has_direct_price = True
            pointer += 1

        if has_direct_price and last_price is not None:
            aligned_closes.append(last_price)
            continue

        if last_price is None:
            raise RuntimeError(
                f"基准指数 {index_code} 在回测起始日 "
                f"{calendar[0].isoformat()} 之前没有可用行情（index_daily）"
            )

        missing_count += 1
        aligned_closes.append(last_price)

    warnings: list[str] = []
    if missing_count > 0:
        warnings.append(
            f"基准指数 {index_code} 有 {missing_count} 个交易日缺少行情，"
            "已按前值填充"
        )
    return aligned_closes, warnings


def _build_benchmark_curve(
    calendar: list[date],
    closes: list[float],
) -> list[dict[str, Any]]:
    """把基准指数收盘价序列转换为以首个交易日为 1.0 的净值曲线。

    规则
    ----
    ``benchmark_nav_t = close_t / close_first_day``；首个交易日净值为 1.0、
    当日收益率为 0，之后每日收益率按相邻净值计算，结构与策略
    ``nav_curve`` 保持一致。
    """
    if len(calendar) != len(closes) or not calendar:
        raise ValueError("基准净值曲线的交易日历与收盘价数量不一致")
    base_close = closes[0]
    if base_close <= 0 or not math.isfinite(base_close):
        raise ValueError("基准指数首日收盘价必须是有效正数")

    curve: list[dict[str, Any]] = []
    previous_nav = INITIAL_NAV
    for index, (trade_date, close_price) in enumerate(zip(calendar, closes)):
        nav = close_price / base_close
        daily_return = (
            0.0 if index == 0 else nav / previous_nav - 1.0
        )
        curve.append(
            {
                "date": trade_date.isoformat(),
                "nav": float(nav),
                "daily_return": float(daily_return),
            }
        )
        previous_nav = nav
    return curve


def _calc_performance_metrics(
    nav_curve: list[dict[str, Any]],
    *,
    initial_nav: float = INITIAL_NAV,
    risk_free_rate: float = 0.0,
) -> dict[str, Any]:
    """根据净值曲线计算回测绩效指标。

    指标公式
    --------
    设交易日数 ``N = len(nav_curve)``，日收益率序列从初始资金开始计算：

    - ``r_1 = nav_1 / initial_nav - 1``
    - ``r_t = nav_t / nav_{t-1} - 1``

    指标定义：

    1. ``total_return = final_nav / initial_nav - 1``；
    2. ``annualized_return = (final_nav / initial_nav) ** (252 / N) - 1``；
    3. ``annualized_volatility = std(r, ddof=1) * sqrt(252)``；
    4. ``max_drawdown = max((peak - nav) / peak)``，以正数幅度表示；
       峰值从 ``initial_nav`` 开始，因此首日建仓成本也计入回撤；
    5. ``sharpe_ratio = (mean(r) - risk_free_rate / 252) / std(r) * sqrt(252)``。

    边界
    ----
    - 日收益率标准差为 0 时，``annualized_volatility`` 为 0，``sharpe_ratio``
      返回 None，不产生 Inf/NaN；
    - 净值非正或非有限导致收益率无法定义时，相关指标返回 None；
    - 返回结果全部是 Python 原生类型，可 JSON 序列化。
    """
    if not nav_curve:
        raise ValueError("nav_curve 不能为空，无法计算绩效指标")

    initial = float(initial_nav)
    navs = [float(point["nav"]) for point in nav_curve]
    trading_days = len(navs)
    final_nav = navs[-1]

    total_return: float | None = None
    if initial > 0 and math.isfinite(final_nav):
        total_return = final_nav / initial - 1.0

    annualized_return: float | None = None
    if total_return is not None:
        growth = final_nav / initial
        if growth > 0:
            annualized_return = (
                growth ** (TRADING_DAYS_PER_YEAR / trading_days) - 1.0
            )

    valid_navs = initial > 0 and all(
        math.isfinite(value) and value > 0 for value in navs
    )

    max_drawdown: float | None = None
    if valid_navs:
        peak = initial
        max_drawdown = 0.0
        for nav_value in navs:
            if nav_value > peak:
                peak = nav_value
            drawdown = (peak - nav_value) / peak
            if drawdown > max_drawdown:
                max_drawdown = drawdown

    annualized_volatility: float | None = None
    sharpe_ratio: float | None = None
    if valid_navs and trading_days >= 2:
        daily_returns: list[float] = []
        previous_nav = initial
        for nav_value in navs:
            daily_returns.append(nav_value / previous_nav - 1.0)
            previous_nav = nav_value

        count = len(daily_returns)
        mean_daily = sum(daily_returns) / count
        variance = (
            sum((value - mean_daily) ** 2 for value in daily_returns)
            / (count - 1)
        )
        daily_std = math.sqrt(max(variance, 0.0))
        annualized_volatility = daily_std * math.sqrt(TRADING_DAYS_PER_YEAR)
        if daily_std > 0:
            sharpe_ratio = (
                (mean_daily - risk_free_rate / TRADING_DAYS_PER_YEAR)
                / daily_std
                * math.sqrt(TRADING_DAYS_PER_YEAR)
            )

    return {
        "trading_days": trading_days,
        "total_return": total_return,
        "annualized_return": annualized_return,
        "annualized_volatility": annualized_volatility,
        "max_drawdown": max_drawdown,
        "sharpe_ratio": sharpe_ratio,
    }


def _monthly_rebalance_dates(calendar: list[date]) -> list[date]:
    """从交易日历中取每个自然月的第一个交易日作为调仓日。

    区间起点落在月中时，该月第一次出现的交易日（即区间首日）也会
    作为首次调仓日；之后每个自然月只在该月首个交易日调仓一次。
    """
    rebalance_dates: list[date] = []
    seen_months: set[tuple[int, int]] = set()
    for trade_date in calendar:
        month_key = (trade_date.year, trade_date.month)
        if month_key not in seen_months:
            seen_months.add(month_key)
            rebalance_dates.append(trade_date)
    return rebalance_dates


# ---------------------------------------------------------------------------
# 选股与回测计算
# ---------------------------------------------------------------------------


def _select_portfolio(
    panel: Mapping[str, Any],
    factor: str,
    top_n: int,
    price_row: pd.Series,
) -> list[dict[str, Any]]:
    """从因子面板中选出因子值最高的 top_n 只股票并等权分配权重。

    选股规则
    --------
    1. 跳过因子值缺失（None）、无法转换为数值或非有限的股票；
    2. 跳过调仓日没有有效正收盘价的股票（避免用异常价格计算收益）；
    3. 因子值从大到小排序，因子值相同时按股票代码升序，保证结果稳定；
    4. 最多取 top_n 只，按实际选中数量等权（权重 ``1 / k``）；
       没有有效候选时返回空列表，由调用方按空仓处理。

    返回的每项包含 ``code / company_name / factor_value / weight``。
    """
    candidates: list[dict[str, Any]] = []
    for item in panel.get("items", []) or []:
        code = item.get("code")
        if not isinstance(code, str) or code not in price_row.index:
            continue

        factors = item.get("factors") or {}
        factor_entry = factors.get(factor) or {}
        raw_value = factor_entry.get("value")
        if raw_value is None:
            continue
        try:
            factor_value = float(raw_value)
        except (TypeError, ValueError):
            continue
        if not math.isfinite(factor_value):
            continue

        raw_price = price_row.get(code)
        if raw_price is None or pd.isna(raw_price):
            continue
        price = float(raw_price)
        if not math.isfinite(price) or price <= 0:
            continue

        candidates.append(
            {
                "code": code,
                "company_name": item.get("company_name"),
                "factor_value": factor_value,
                "weight": 0.0,
            }
        )

    candidates.sort(key=lambda entry: (-entry["factor_value"], entry["code"]))
    selected = candidates[:top_n]
    if not selected:
        return []

    equal_weight = 1.0 / len(selected)
    for entry in selected:
        entry["weight"] = equal_weight
    return selected


def _weights_from_selected(selected: list[dict[str, Any]]) -> dict[str, float]:
    """把选股结果转换为 ``{股票代码: 目标权重}`` 字典。"""
    return {entry["code"]: float(entry["weight"]) for entry in selected}


def _compute_turnover(
    current_weights: Mapping[str, float],
    target_weights: Mapping[str, float],
) -> float:
    """计算换手率：所有股票目标权重与当前权重差的绝对值之和。

    示例
    ----
    - 从空仓（现金）建立满仓组合：换手率 = 1.0；
    - 持仓 A 全部换成 B：卖出 A 1.0 + 买入 B 1.0，换手率 = 2.0；
    - 持仓不变但权重因涨跌漂移：换手率等于再平衡回目标权重的差额。
    """
    codes = set(current_weights) | set(target_weights)
    return float(
        sum(
            abs(
                target_weights.get(code, 0.0)
                - current_weights.get(code, 0.0)
            )
            for code in codes
        )
    )


def _build_rebalance_record(
    trade_date: date,
    selected: list[dict[str, Any]],
    turnover: float,
    cost: float,
    nav: float,
) -> dict[str, Any]:
    """构造单个调仓日的可追溯记录。"""
    return {
        "date": trade_date.isoformat(),
        "selected": selected,
        "turnover": float(turnover),
        "cost": float(cost),
        "nav": float(nav),
    }


def _simulate_backtest(
    calendar: list[date],
    selections: Mapping[date, list[dict[str, Any]]],
    daily_returns: pd.DataFrame,
    *,
    factor: str,
    transaction_cost: float,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[str]]:
    """按交易日推进回测，返回净值曲线、调仓记录与告警。

    计算顺序（每个交易日）
    ----------------------
    1. 首个交易日：从初始资金 1.0 开始，按当日选股结果建仓并扣成本；
    2. 后续交易日：先按前一交易日收盘后的实际权重计算当日组合收益，
       再让各持仓权重随涨跌自然漂移；
    3. 若当日是调仓日：在收盘时用漂移后的权重计算换手率并扣成本，
       再切换到当日选出的目标权重；
    4. 记录当日收盘后净值与相对前一日净值的收益率。
    """
    rebalance_set = set(selections.keys())
    nav = INITIAL_NAV
    weights: dict[str, float] = {}
    nav_curve: list[dict[str, Any]] = []
    rebalances: list[dict[str, Any]] = []
    warnings: list[str] = []

    for day_index, current_date in enumerate(calendar):
        if day_index == 0:
            # 首个交易日按初始资金 1.0 建仓，换手率 1.0、扣一次建仓成本。
            selected = selections.get(current_date, [])
            target_weights = _weights_from_selected(selected)
            turnover = _compute_turnover({}, target_weights)
            cost = turnover * transaction_cost
            nav = INITIAL_NAV * (1.0 - cost)
            weights = target_weights
            rebalances.append(
                _build_rebalance_record(
                    current_date, selected, turnover, cost, nav
                )
            )
            if not target_weights:
                # 无有效因子候选时保持空仓，并记录告警供报告展示。
                warnings.append(
                    f"{current_date.isoformat()} 无有效 {factor} 因子候选，当期空仓"
                )
            nav_curve.append(
                {
                    "date": current_date.isoformat(),
                    "nav": float(nav),
                    "daily_return": float(nav / INITIAL_NAV - 1.0),
                }
            )
            continue

        previous_nav = nav
        day_returns = daily_returns.loc[current_date]
        portfolio_return = 0.0
        for code, weight in weights.items():
            # 持仓权重按上一交易日收盘后的权重加权计算当日组合收益。
            portfolio_return += weight * float(day_returns.get(code, 0.0))

        nav *= 1.0 + portfolio_return

        # 买入持有：权重按各股票当日收益相对组合收益漂移。
        if weights:
            gross_return = 1.0 + portfolio_return
            if gross_return > 0:
                weights = {
                    code: weight
                    * (1.0 + float(day_returns.get(code, 0.0)))
                    / gross_return
                    for code, weight in weights.items()
                }
            else:
                # 极端情况下组合价值归零或为负，无法继续按权重漂移，直接清仓。
                weights = {}

        if current_date in rebalance_set:
            # 调仓日收盘后先按漂移权重计算换手率和成本，再切换到目标持仓。
            selected = selections.get(current_date, [])
            target_weights = _weights_from_selected(selected)
            turnover = _compute_turnover(weights, target_weights)
            cost = turnover * transaction_cost
            nav *= 1.0 - cost
            weights = target_weights
            rebalances.append(
                _build_rebalance_record(
                    current_date, selected, turnover, cost, nav
                )
            )
            if not target_weights:
                warnings.append(
                    f"{current_date.isoformat()} 无有效 {factor} 因子候选，当期空仓"
                )

        nav_curve.append(
            {
                "date": current_date.isoformat(),
                "nav": float(nav),
                "daily_return": float(nav / previous_nav - 1.0),
            }
        )

    return nav_curve, rebalances, warnings


# ---------------------------------------------------------------------------
# 对外工具接口
# ---------------------------------------------------------------------------


@tool_guard(timeout_seconds=30.0)
def run_factor_backtest(
    factor: str = DEFAULT_FACTOR,
    top_n: int = DEFAULT_TOP_N,
    start_date: str | None = None,
    end_date: str | None = None,
    *,
    codes: list[str] | None = None,
    transaction_cost: float = DEFAULT_TRANSACTION_COST,
    report_lag_days: int = DEFAULT_REPORT_LAG_DAYS,
    benchmark_index: str | None = DEFAULT_BENCHMARK_INDEX,
    risk_free_rate: float = 0.0,
    db_path: str | Path | None = None,
) -> dict:
    """运行简单因子回测：按月调仓、因子排序选股、输出净值与绩效指标。

    参数
    ----
    factor:
        排序因子，默认 ``"momentum"``；可选 ``momentum / value / quality``，
        三个因子均为数值越大越优先入选。
    top_n:
        每期最多持有的股票数量（正整数，默认 3）；有效候选不足时按实际
        数量等权，没有有效候选时当期空仓。
    start_date:
        可选回测起始日期，支持 ``YYYY-MM-DD`` / ``YYYYMMDD``；不传时从
        ``price_daily`` 最早交易日开始。落在非交易日时自动取区间内第一个
        交易日。
    end_date:
        可选回测结束日期，格式同 start_date；不传时到 ``price_daily``
        最新交易日。
    codes:
        可选股票池列表；不传时取 ``stock`` 表全部代码按 code 升序。
        显式传入时校验代码格式、去重保序。
    transaction_cost:
        单边交易成本率（非负有限数值，默认 0.001，即 0.1%）。
        换手率按 ``Σ|目标权重 - 当前权重|`` 计算，成本为
        ``换手率 × transaction_cost``；初始建仓换手率 1.0，全部换仓 2.0。
    report_lag_days:
        财报披露滞后天数（非负整数，默认 90），透传给因子计算，只有
        ``period <= 调仓日 - report_lag_days`` 的财报才会被使用。
    benchmark_index:
        基准指数代码，默认 ``"000300"``（沪深300）；传 ``None`` 可关闭
        基准对比。指数行情从 ``index_daily`` 读取，按回测交易日历对齐并以
        首日收盘价归一化为 1.0 的基准净值曲线。
    risk_free_rate:
        年化无风险利率（非负有限数值，默认 0.0），用于策略与基准的
        Sharpe 计算，按 ``risk_free_rate / 252`` 折算到每日。
    db_path:
        可选数据库路径，默认读取项目 ``data/research_lens.duckdb``。

    返回
    ----
    dict
        JSON 可序列化的回测结果，包含：
        - ``factor / top_n / rebalance_frequency / transaction_cost /
          report_lag_days / risk_free_rate``：本次回测参数；
        - ``start_date / end_date``：实际回测区间（首尾交易日）；
        - ``initial_nav / final_nav``：初始净值与期末净值；
        - ``codes``：实际使用的股票池；
        - ``nav_curve``：每个交易日的 ``{date, nav, daily_return}``；
        - ``rebalances``：每个调仓日的 ``{date, selected, turnover, cost, nav}``，
          ``selected`` 每项包含 ``code / company_name / factor_value / weight``；
        - ``warnings``：空仓、基准行情缺失填充等提示信息；
        - ``metrics``：策略绩效指标，包含 ``trading_days / total_return /
          annualized_return / annualized_volatility / max_drawdown /
          sharpe_ratio``；
        - ``benchmark``：基准对比结果，包含 ``index_code / index_name /
          initial_nav / final_nav / nav_curve / metrics``；关闭基准时为 None；
        - ``excess_return``：策略总收益率减基准总收益率；关闭基准时为 None。

    异常
    ----
    ValueError
        因子、持仓数量、日期、股票池、交易成本、财报滞后、基准指数或
        无风险利率参数不合法，回测区间内没有交易日或交易日不足 2 天，
        或股票池为空。
    RuntimeError
        数据库文件不存在、缺表、查询失败、因子计算失败，或基准指数在
        回测区间缺少可用行情。
    """
    # 先集中校验全部参数，非法输入不打开数据库、不执行任何查询。
    factor_name = _validate_factor(factor)
    target_count = validate_positive_int(top_n, "top_n")
    cost_rate = _validate_transaction_cost(transaction_cost)
    lag_days = validate_non_negative_int(report_lag_days, "report_lag_days")
    rf_rate = _validate_risk_free_rate(risk_free_rate)
    benchmark_code = _validate_benchmark_index(benchmark_index)
    parsed_start = _parse_optional_date(start_date, "start_date")
    parsed_end = _parse_optional_date(end_date, "end_date")
    if (
        parsed_start is not None
        and parsed_end is not None
        and parsed_start > parsed_end
    ):
        raise ValueError(
            "start_date 不能晚于 end_date"
            f"（start_date={start_date!r}, end_date={end_date!r}）"
        )
    explicit_codes = _validate_codes(codes) if codes is not None else None

    benchmark_closes: list[float] | None = None
    benchmark_warnings: list[str] = []
    try:
        with open_existing_db(db_path) as conn:
            universe = _load_universe(conn, explicit_codes)
            calendar = _load_trading_calendar(conn, parsed_start, parsed_end)
            close_matrix = _load_close_matrix(conn, universe, calendar)
            if benchmark_code is not None:
                benchmark_closes, benchmark_warnings = (
                    _load_benchmark_prices(conn, benchmark_code, calendar)
                )
    except duckdb.Error as exc:
        raise RuntimeError(
            errors.database_query_failed_error(None, None, exc)
        ) from exc

    daily_returns = _build_daily_returns(close_matrix)
    rebalance_dates = _monthly_rebalance_dates(calendar)

    # 预先按调仓日计算因子面板与选股结果；所有调仓日共用同一股票池与
    # 财报滞后参数，确保回测口径一致、结果可复现。
    selections: dict[date, list[dict[str, Any]]] = {}
    for rebalance_date in rebalance_dates:
        panel = calc_factor_panel(
            as_of=rebalance_date.isoformat(),
            factors=[factor_name],
            codes=universe,
            report_lag_days=lag_days,
            db_path=db_path,
        )
        selections[rebalance_date] = _select_portfolio(
            panel,
            factor_name,
            target_count,
            close_matrix.loc[rebalance_date],
        )

    nav_curve, rebalances, warnings = _simulate_backtest(
        calendar,
        selections,
        daily_returns,
        factor=factor_name,
        transaction_cost=cost_rate,
    )
    warnings = warnings + benchmark_warnings

    strategy_metrics = _calc_performance_metrics(
        nav_curve,
        initial_nav=INITIAL_NAV,
        risk_free_rate=rf_rate,
    )

    benchmark_result: dict[str, Any] | None = None
    excess_return: float | None = None
    if benchmark_code is not None and benchmark_closes is not None:
        benchmark_curve = _build_benchmark_curve(calendar, benchmark_closes)
        benchmark_metrics = _calc_performance_metrics(
            benchmark_curve,
            initial_nav=INITIAL_NAV,
            risk_free_rate=rf_rate,
        )
        benchmark_result = {
            "index_code": benchmark_code,
            "index_name": BENCHMARK_INDEX_NAMES.get(
                benchmark_code, benchmark_code
            ),
            "initial_nav": float(INITIAL_NAV),
            "final_nav": float(benchmark_curve[-1]["nav"]),
            "nav_curve": benchmark_curve,
            "metrics": benchmark_metrics,
        }
        if (
            strategy_metrics["total_return"] is not None
            and benchmark_metrics["total_return"] is not None
        ):
            excess_return = float(
                strategy_metrics["total_return"]
                - benchmark_metrics["total_return"]
            )

    return {
        "factor": factor_name,
        "top_n": target_count,
        "rebalance_frequency": REBALANCE_FREQUENCY,
        "transaction_cost": cost_rate,
        "report_lag_days": lag_days,
        "start_date": calendar[0].isoformat(),
        "end_date": calendar[-1].isoformat(),
        "initial_nav": float(INITIAL_NAV),
        "final_nav": float(nav_curve[-1]["nav"]),
        "codes": list(universe),
        "nav_curve": nav_curve,
        "rebalances": rebalances,
        "warnings": warnings,
        "risk_free_rate": rf_rate,
        "metrics": strategy_metrics,
        "benchmark": benchmark_result,
        "excess_return": excess_return,
    }
