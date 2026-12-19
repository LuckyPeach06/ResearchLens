"""股票财务条件筛选工具。

本模块是 Agent 工具层的横截面筛选入口：给定一组白名单化的财务/估值
筛选条件，在指定报告期（默认取最新报告期）上从 DuckDB 的原始事实表
实时计算指标，返回满足全部条件的股票列表。

设计原则
--------
1. **不落物理指标表**：当前股票池规模很小，直接通过 SQL CTE 从
   ``financial_report``、``price_daily``、``stock`` 计算指标，避免批量
   落表任务和公式双份维护；事实表就是唯一数据源。
2. **SQL 可审计**：指标公式集中在固定 CTE 中，指标名和比较符都通过
   白名单映射，筛选值和 LIMIT 使用参数占位符，不把用户输入拼进 SQL。
3. **口径与 calc_metrics 对齐**：
   - 毛利率、ROE、同比基于 ``financial_report`` 的 YTD 累计口径；
   - PE 使用 TTM 归母净利润，PB 使用归母权益；
   - PE/PB 股价取报告期末及之前最近一个交易日的收盘价；
   - 缺失值、分母非法、报表缺失标记为 True 时对应指标为 NULL。
4. **缺失值不入选**：SQL 中 NULL 参与比较的结果为 UNKNOWN，因此某项
   指标为 NULL 的股票不会通过该条件的筛选。
5. **只读**：只读本地 DuckDB，不联网、不写库。
"""

from __future__ import annotations

import math
from datetime import date
from pathlib import Path
from typing import Any

import duckdb

from app.common import errors
from app.common.validation import (
    parse_date,
    validate_positive_int,
)
from app.common.values import to_float_or_none
from app.data.db import open_existing_db
from app.tools.guard import tool_guard
from app.tools.metrics import SUPPORTED_METRICS


# 单次筛选最多返回的股票数量上限，防止调用方传入超大 LIMIT。
MAX_LIMIT = 100

# 允许的比较符 -> SQL 比较符映射表。
# 用户传入的 op 必须命中该白名单，不能直接拼接原始字符串。
_OPERATOR_SQL = {
    ">": ">",
    ">=": ">=",
    "<": "<",
    "<=": "<=",
    "==": "=",
    "!=": "!=",
}

# 指标名 -> SQL CTE 中对应列名。
# 与 app.tools.metrics.SUPPORTED_METRICS 保持一致；这里显式写出映射，
# 便于审计筛选条件最终落到哪个 SQL 列上。
_METRIC_SQL = {
    "roe": "roe",
    "gross_margin": "gross_margin",
    "revenue_yoy": "revenue_yoy",
    "profit_yoy": "profit_yoy",
    "pe": "pe",
    "pb": "pb",
}

# 筛选指标 SQL 的主体部分。
#
# 参数占位符按出现顺序为：
# 1. 当前报告期 -> current_financials
# 2. 上年同期报告期 -> prior_ytd
# 3. 上年年报报告期 -> prior_annual
# 4. 报告期中用于股价截止日的日期 -> latest_price
# 5. 各筛选条件的 value（按 filters 顺序）
# 6. LIMIT 值
#
# 说明：
# - prior_ytd 提供 revenue_yoy / profit_yoy 的上年同期值，以及非年报
#   期间计算 TTM 所需的“上年同期累计”；
# - prior_annual 提供非年报期间计算 TTM 所需的“上年年报”；
# - net_profit_ttm 单独在 ttm_metrics CTE 中计算，PE 直接复用它；
# - income_missing / balance_missing 兼容 NULL，按 FALSE 处理，与
#   app.tools.metrics 的读取口径一致。
_SCREEN_SQL_TEMPLATE = """
WITH current_financials AS (
    SELECT
        code,
        period,
        revenue,
        net_profit,
        equity,
        gross_profit,
        total_shares,
        income_missing,
        balance_missing
    FROM financial_report
    WHERE period = ?
),
prior_ytd AS (
    SELECT
        code,
        revenue AS revenue_prior,
        net_profit AS net_profit_prior
    FROM financial_report
    WHERE period = ?
),
prior_annual AS (
    SELECT
        code,
        net_profit AS net_profit_prior_annual
    FROM financial_report
    WHERE period = ?
),
latest_price AS (
    SELECT code, trade_date, close
    FROM (
        SELECT
            code,
            trade_date,
            close,
            ROW_NUMBER() OVER (
                PARTITION BY code
                ORDER BY trade_date DESC
            ) AS rn
        FROM price_daily
        WHERE trade_date <= ?
          AND close IS NOT NULL
    ) ranked_price
    WHERE rn = 1
),
base_metrics AS (
    SELECT
        s.code,
        s.name AS company_name,
        s.industry,
        cf.period,
        cf.revenue,
        cf.net_profit,
        cf.equity,
        cf.gross_profit,
        cf.total_shares,
        COALESCE(cf.income_missing, FALSE) AS income_missing,
        COALESCE(cf.balance_missing, FALSE) AS balance_missing,
        py.revenue_prior,
        py.net_profit_prior,
        pa.net_profit_prior_annual,
        lp.close AS price
    FROM stock s
    JOIN current_financials cf ON cf.code = s.code
    LEFT JOIN prior_ytd py ON py.code = s.code
    LEFT JOIN prior_annual pa ON pa.code = s.code
    LEFT JOIN latest_price lp ON lp.code = s.code
),
ttm_metrics AS (
    SELECT
        *,
        CASE
            WHEN EXTRACT(MONTH FROM period) = 12
             AND EXTRACT(DAY FROM period) = 31
            THEN net_profit
            WHEN net_profit IS NOT NULL
             AND net_profit_prior_annual IS NOT NULL
             AND net_profit_prior IS NOT NULL
            THEN net_profit + net_profit_prior_annual - net_profit_prior
            ELSE NULL
        END AS net_profit_ttm
    FROM base_metrics
),
metric_values AS (
    SELECT
        code,
        company_name,
        industry,
        period,
        CASE
            WHEN NOT balance_missing
             AND net_profit IS NOT NULL
             AND equity IS NOT NULL
             AND equity > 0
            THEN net_profit / equity
            ELSE NULL
        END AS roe,
        CASE
            WHEN NOT income_missing
             AND gross_profit IS NOT NULL
             AND revenue IS NOT NULL
             AND revenue <> 0
            THEN gross_profit / revenue
            ELSE NULL
        END AS gross_margin,
        CASE
            WHEN revenue IS NOT NULL
             AND revenue_prior IS NOT NULL
             AND revenue_prior <> 0
            THEN (revenue - revenue_prior) / revenue_prior
            ELSE NULL
        END AS revenue_yoy,
        CASE
            WHEN net_profit IS NOT NULL
             AND net_profit_prior IS NOT NULL
             AND net_profit_prior <> 0
            THEN (net_profit - net_profit_prior) / net_profit_prior
            ELSE NULL
        END AS profit_yoy,
        CASE
            WHEN price IS NOT NULL
             AND total_shares IS NOT NULL
             AND total_shares > 0
             AND net_profit_ttm IS NOT NULL
             AND net_profit_ttm > 0
            THEN price * total_shares / net_profit_ttm
            ELSE NULL
        END AS pe,
        CASE
            WHEN NOT balance_missing
             AND price IS NOT NULL
             AND total_shares IS NOT NULL
             AND total_shares > 0
             AND equity IS NOT NULL
             AND equity > 0
            THEN price * total_shares / equity
            ELSE NULL
        END AS pb
    FROM ttm_metrics
)
SELECT
    code,
    company_name,
    industry,
    period,
    roe,
    gross_margin,
    revenue_yoy,
    profit_yoy,
    pe,
    pb
FROM metric_values
WHERE {where_clause}
ORDER BY code ASC
LIMIT ?
"""

__all__ = ["MAX_LIMIT", "build_screen_sql", "screen_stocks"]


# ---------------------------------------------------------------------------
# 参数校验
# ---------------------------------------------------------------------------

def _validate_filters(filters: object) -> list[dict]:
    """校验筛选条件列表并返回规范化后的条件。

    参数
    ----
    filters:
        筛选条件列表，每项必须是只包含 ``metric``、``op``、``value``
        三个键的字典。例如::

            [{"metric": "roe", "op": ">=", "value": 0.10}]

    返回
    ----
    list[dict]
        规范化后的条件列表，保持调用方传入顺序；每项为
        ``{"metric": str, "op": str, "value": int | float}``。

    异常
    ----
    ValueError
        filters 不是非空 list/tuple、某项不是字典、缺少或包含未知字段、
        指标不在白名单、操作符不在白名单，或 value 不是有限数值时抛出。
    """
    if not isinstance(filters, (list, tuple)) or not filters:
        raise ValueError("filters 必须是非空列表，例如 [{'metric': 'roe', 'op': '>=', 'value': 0.1}]")

    required_keys = {"metric", "op", "value"}
    normalized_filters: list[dict] = []

    for index, item in enumerate(filters, start=1):
        if not isinstance(item, dict):
            raise ValueError(f"第 {index} 个筛选条件必须是字典")

        missing_keys = required_keys - set(item.keys())
        if missing_keys:
            missing_text = ", ".join(sorted(missing_keys))
            raise ValueError(f"第 {index} 个筛选条件缺少字段：{missing_text}")

        extra_keys = set(item.keys()) - required_keys
        if extra_keys:
            extra_text = ", ".join(sorted(str(key) for key in extra_keys))
            raise ValueError(f"第 {index} 个筛选条件包含未知字段：{extra_text}")

        metric = item["metric"]
        if not isinstance(metric, str) or metric not in _METRIC_SQL:
            supported = "、".join(SUPPORTED_METRICS)
            raise ValueError(
                f"第 {index} 个筛选条件的指标不支持：{metric!r}，可选值：{supported}"
            )

        operator = item["op"]
        if not isinstance(operator, str) or operator not in _OPERATOR_SQL:
            supported_ops = "、".join(_OPERATOR_SQL)
            raise ValueError(
                f"第 {index} 个筛选条件的操作符不支持：{operator!r}，可选值：{supported_ops}"
            )

        value = item["value"]
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
        ):
            raise ValueError(
                f"第 {index} 个筛选条件的 value 必须是有限数值，实际为：{value!r}"
            )

        normalized_filters.append(
            {
                "metric": metric,
                "op": operator,
                "value": value,
            }
        )

    return normalized_filters


def _parse_period(period: str | date) -> date:
    """把报告期参数解析为 date；支持 date 对象和工具层日期字符串。"""
    if isinstance(period, date):
        return period
    return parse_date(period, "period", allow_compact=True)


def _prior_year_date(period_date: date) -> date:
    """计算上年同期日期；2 月 29 日遇到平年时退到 2 月 28 日。"""
    try:
        return period_date.replace(year=period_date.year - 1)
    except ValueError:
        return date(period_date.year - 1, 2, 28)


# ---------------------------------------------------------------------------
# SQL 构建与查询
# ---------------------------------------------------------------------------

def build_screen_sql(
    filters: list[dict],
    period: str | date,
    limit: int = 20,
) -> tuple[str, list[Any]]:
    """构建可审计的股票筛选 SQL 和对应参数列表。

    参数
    ----
    filters:
        筛选条件列表，格式见 ``screen_stocks``。
    period:
        报告期，支持 ``YYYY-MM-DD``、``YYYYMMDD`` 或 ``datetime.date``。
    limit:
        最多返回的股票数量，正整数，默认 20，最大 ``MAX_LIMIT``。

    返回
    ----
    tuple[str, list[Any]]
        ``(sql, params)``。SQL 中所有用户输入均以 ``?`` 占位符表示，
        params 顺序与占位符一致；测试和审计可直接检查二者。

    异常
    ----
    ValueError
        filters、period 或 limit 不合法。
    """
    normalized_filters = _validate_filters(filters)
    limit_value = validate_positive_int(limit, "limit", max_value=MAX_LIMIT)
    period_date = _parse_period(period)

    prior_period_date = _prior_year_date(period_date)
    prior_annual_date = date(period_date.year - 1, 12, 31)

    conditions: list[str] = []
    filter_values: list[Any] = []
    for item in normalized_filters:
        metric_column = _METRIC_SQL[item["metric"]]
        operator_sql = _OPERATOR_SQL[item["op"]]
        conditions.append(f"{metric_column} {operator_sql} ?")
        filter_values.append(item["value"])

    # 条件列表非空，_validate_filters 已保证至少一条。
    where_clause = " AND ".join(conditions)
    sql = _SCREEN_SQL_TEMPLATE.format(where_clause=where_clause)
    params: list[Any] = [
        period_date,
        prior_period_date,
        prior_annual_date,
        period_date,
        *filter_values,
        limit_value,
    ]
    return sql, params


def _load_latest_period(conn: duckdb.DuckDBPyConnection) -> date | None:
    """查询 financial_report 中最新的报告期；表为空时返回 None。"""
    rows = conn.execute("SELECT MAX(period) FROM financial_report").fetchall()
    if not rows or rows[0][0] is None:
        return None
    latest = rows[0][0]
    return latest if isinstance(latest, date) else parse_date(str(latest), "period")


def _row_to_result(row: tuple) -> dict[str, Any]:
    """把一行筛选结果转换成对外返回结构。

    SQL 输出列顺序必须与 ``_SCREEN_SQL_TEMPLATE`` 末尾的 SELECT 顺序一致：
    code, company_name, industry, period, roe, gross_margin, revenue_yoy,
    profit_yoy, pe, pb。
    """
    period_value = row[3]
    period_text = (
        period_value.isoformat()
        if hasattr(period_value, "isoformat")
        else str(period_value)
    )
    return {
        "code": row[0],
        "company_name": row[1],
        "industry": row[2],
        "period": period_text,
        "metrics": {
            "roe": to_float_or_none(row[4]),
            "gross_margin": to_float_or_none(row[5]),
            "revenue_yoy": to_float_or_none(row[6]),
            "profit_yoy": to_float_or_none(row[7]),
            "pe": to_float_or_none(row[8]),
            "pb": to_float_or_none(row[9]),
        },
    }


# 统一工具守卫：参数绑定校验、10 秒超时兜底、异常归一和调用审计。
@tool_guard()
def screen_stocks(
    filters: list[dict],
    limit: int = 20,
    *,
    period: str | None = None,
    db_path: str | Path | None = None,
) -> list[dict]:
    """按财务/估值条件筛选股票。

    参数
    ----
    filters:
        筛选条件列表，每项为
        ``{"metric": 指标名, "op": 比较符, "value": 数值}``。
        支持指标：``roe``、``gross_margin``、``revenue_yoy``、
        ``profit_yoy``、``pe``、``pb``；
        支持操作符：``>``、``>=``、``<``、``<=``、``==``、``!=``。
        多个条件之间是 AND 关系，必须是非空列表。
    limit:
        最多返回多少只股票，默认 20，必须是 1 到 ``MAX_LIMIT`` 的正整数。
    period:
        可选报告期，支持 ``YYYY-MM-DD`` / ``YYYYMMDD``；不传时使用
        ``financial_report`` 中最新的报告期。传入历史报告期可做历史横截面筛选。
    db_path:
        可选数据库路径，主要供测试或显式指定数据文件使用；默认读取项目
        ``data/research_lens.duckdb``。

    返回
    ----
    list[dict]
        满足全部条件的股票列表，按 ``code`` 升序稳定排序，最多 ``limit`` 条。
        每项结构::

            {
                "code": "601088",
                "company_name": "中国神华",
                "industry": "煤炭",
                "period": "2026-09-30",
                "metrics": {
                    "roe": 0.1032,
                    "gross_margin": 0.3508,
                    "revenue_yoy": -0.1321,
                    "profit_yoy": -0.0530,
                    "pe": 15.2263,
                    "pb": 1.5716,
                },
            }

        没有任何股票满足条件时返回空列表；指标为 NULL 的股票不会通过
        对应条件。所有值均为 Python 原生类型，可直接 ``json.dumps``。

    异常
    ----
    ValueError
        filters、limit 或 period 不合法。
    RuntimeError
        数据库文件不存在，或读取表结构、执行 SQL 失败。

    说明
    ----
    - 只读查询，不落物理指标表；
    - 指标通过一条 SQL CTE 从 ``financial_report / price_daily / stock``
      实时计算，口径与 ``app.tools.metrics.calc_metrics`` 一致；
    - SQL 中的指标公式固定，指标名/比较符走白名单，值和 LIMIT 全部
      参数化，便于审计和防止注入。
    """
    # 先完成全部参数校验，非法输入不触发任何数据库 IO。
    normalized_filters = _validate_filters(filters)
    limit_value = validate_positive_int(limit, "limit", max_value=MAX_LIMIT)
    period_date = _parse_period(period) if period is not None else None

    try:
        with open_existing_db(db_path) as conn:
            if period_date is None:
                period_date = _load_latest_period(conn)
                if period_date is None:
                    # 财务表为空时没有任何可筛选股票，返回空列表而不是报错。
                    return []

            sql, params = build_screen_sql(
                normalized_filters,
                period_date,
                limit_value,
            )
            rows = conn.execute(sql, params).fetchall()
    except duckdb.Error as exc:
        period_text = period_date.isoformat() if period_date is not None else None
        raise RuntimeError(
            errors.database_query_failed_error(None, period_text, exc)
        ) from exc

    return [_row_to_result(row) for row in rows]
