"""财务数据查询工具。

本模块是 Agent 工具层的只读数据访问入口，把 DuckDB 中的
``financial_report``（财务报表原始科目）与 ``stock``（公司基础信息）
整理成结构化、可直接 JSON 序列化的字典，供后续规划器、执行器或
其他工具调用。

设计约束
--------
1. 只读本地 DuckDB，不发起网络请求，也不写数据库；
2. 金额字段保持 ``float | None``，股数保持 ``int | None``，缺失字段返回
   ``None``，不补 0，避免把“未知”误当成“零”；
3. 报告期按降序返回，最新一期排在最前面，与“最近 N 期”的查询语义一致；
4. ``financial_report`` 中的利润表科目是年初至今（YTD）累计口径，
   本工具只负责读取，不做单季还原，也不计算衍生指标；
5. 查询参数统一走参数化 SQL，不把用户输入拼进 SQL 字符串。
"""

from __future__ import annotations

import re
from pathlib import Path

import duckdb

from app.data.db import DEFAULT_DB_PATH, connect


# 允许的股票代码格式：固定 6 位 ASCII 数字，例如 "601088"。
# 使用 [0-9] 而不是 \\d，避免全角数字等 Unicode 数字通过校验。
_CODE_PATTERN = re.compile(r"[0-9]{6}")

# periods 允许的最大值：10 年按季度共 40 个报告期。
# 加这个上限是为了防止调用方传入超大整数，让 LIMIT 失去保护意义。
MAX_PERIODS = 40

# 查询公司名称。stock.code 是主键，最多返回一行。
_STOCK_NAME_SQL = """
SELECT name
FROM stock
WHERE code = ?
"""

# 查询最近 N 期财务数据。
# 列顺序必须与 _row_to_period_dict() 中的下标严格对应；
# LIMIT 使用参数占位符，periods 已在进入查询前完成类型与范围校验。
_FINANCIAL_QUERY_SQL = """
SELECT
    period,
    revenue,
    net_profit,
    total_assets,
    total_liabilities,
    equity,
    minority_interest,
    operating_cash_flow,
    gross_profit,
    total_shares,
    income_missing,
    balance_missing
FROM financial_report
WHERE code = ?
ORDER BY period DESC
LIMIT ?
"""

__all__ = ["MAX_PERIODS", "get_financials"]


def _validate_code(code: str) -> str:
    """校验并规范化股票代码。

    参数
    ----
    code:
        调用方传入的股票代码，期望是 6 位数字字符串。

    返回
    ----
    str
        去掉首尾空白后的 6 位股票代码。

    异常
    ----
    ValueError
        当 code 不是字符串、去掉空白后不是 6 位 ASCII 数字时抛出。
        这里采用宽松一点的规范化（允许首尾空白），但拒绝
        ``int``、带交易所后缀、全角数字等写法，保证入库查询的 code
        口径唯一。
    """
    if not isinstance(code, str):
        raise ValueError("code 必须是 6 位数字字符串，例如 '601088'")

    normalized = code.strip()
    if not _CODE_PATTERN.fullmatch(normalized):
        raise ValueError(f"code 必须是 6 位数字字符串，实际为：{code!r}")
    return normalized


def _validate_periods(periods: int) -> int:
    """校验查询的报告期数量。

    参数
    ----
    periods:
        需要返回的最近报告期数量，默认 4 期。

    返回
    ----
    int
        校验通过后的报告期数量。

    异常
    ----
    ValueError
        当 periods 不是 int（bool 也拒绝），或不在
        ``1 <= periods <= MAX_PERIODS`` 范围内时抛出。
        显式排除 bool 是因为 Python 中 ``True == 1``，不排除会把
        ``periods=True`` 当成查询 1 期。
    """
    if isinstance(periods, bool) or not isinstance(periods, int):
        raise ValueError("periods 必须是正整数")

    if periods < 1 or periods > MAX_PERIODS:
        raise ValueError(f"periods 必须在 1 到 {MAX_PERIODS} 之间，实际为：{periods}")
    return periods


def _resolve_db_path(db_path: str | Path | None) -> Path:
    """解析并检查 DuckDB 数据库文件路径。

    参数
    ----
    db_path:
        调用方指定的数据库文件路径；传 None 时使用项目默认的
        ``data/research_lens.duckdb``。

    返回
    ----
    Path
        存在的数据库文件路径。

    异常
    ----
    RuntimeError
        数据库文件不存在时抛出。

    说明
    ----
    提前检查文件是否存在，而不是交给 duckdb.connect() 直接创建空库：
    查询工具是只读的，不能因为一次错误路径调用就在磁盘上留下空数据库。
    """
    path = Path(db_path) if db_path is not None else DEFAULT_DB_PATH
    if not path.is_file():
        raise RuntimeError(f"财务数据库不存在：{path}")
    return path


def _as_float(value) -> float | None:
    """把数据库返回的金额字段转成 float；NULL 保持 None。"""
    return float(value) if value is not None else None


def _as_int(value) -> int | None:
    """把数据库返回的股数字段转成 int；NULL 保持 None。"""
    return int(value) if value is not None else None


def _as_bool(value) -> bool:
    """把缺失标记归一化为 bool。

    建表定义中两个缺失标记默认 FALSE，但旧数据或手工导入可能留下 NULL。
    从业务含义看，NULL 不应被当成“报表缺失”，这里统一视为 False。
    """
    return bool(value) if value is not None else False


def _row_to_period_dict(row: tuple) -> dict:
    """把一行财务查询结果转换成结构化字典。

    参数
    ----
    row:
        DuckDB 返回的单行元组，列顺序必须与 ``_FINANCIAL_QUERY_SQL``
        中的 SELECT 顺序一致。

    返回
    ----
    dict
        一期财务数据，包含报告期、9 个原始金额/股数字段以及
        2 个报表缺失标记；所有值均为 Python 原生类型，可直接
        ``json.dumps``。
    """
    period = row[0]
    # DuckDB 的 DATE 列返回 datetime.date，用 isoformat() 转成 YYYY-MM-DD；
    # 若驱动或测试替身返回字符串，则原样转为 str。
    period_text = period.isoformat() if hasattr(period, "isoformat") else str(period)

    return {
        "period": period_text,
        # 利润表/现金流量表科目：报告期年初至今累计值。
        "revenue": _as_float(row[1]),
        "net_profit": _as_float(row[2]),
        # 资产负债表科目：期末时点数。
        "total_assets": _as_float(row[3]),
        "total_liabilities": _as_float(row[4]),
        "equity": _as_float(row[5]),
        "minority_interest": _as_float(row[6]),
        # 现金流量表科目：报告期年初至今累计值。
        "operating_cash_flow": _as_float(row[7]),
        "gross_profit": _as_float(row[8]),
        "total_shares": _as_int(row[9]),
        # 缺失标记：TRUE 表示当期对应报表在数据源中缺失。
        # 下游计算毛利率、ROE 等指标时需要结合标记判断结果是否可信。
        "income_missing": _as_bool(row[10]),
        "balance_missing": _as_bool(row[11]),
    }


def get_financials(
    code: str,
    periods: int = 4,
    *,
    db_path: str | Path | None = None,
) -> dict:
    """按股票代码查询最近若干期财务数据。

    参数
    ----
    code:
        6 位股票代码字符串，例如 ``"601088"``；允许首尾空白，
        不接受整数或带交易所后缀的写法。
    periods:
        返回最近多少期报告数据，默认 4 期，必须是
        ``1 ~ MAX_PERIODS`` 之间的正整数。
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
                "periods": [
                    {
                        "period": "2025-12-31",
                        "revenue": 294916000000.0,
                        "net_profit": 52849000000.0,
                        "total_assets": None,
                        "total_liabilities": None,
                        "equity": None,
                        "minority_interest": None,
                        "operating_cash_flow": None,
                        "gross_profit": None,
                        "total_shares": None,
                        "income_missing": False,
                        "balance_missing": False,
                    },
                    ...
                ],
            }

        - ``periods`` 按报告期降序排列，最多包含请求的期数；
        - 股票在 ``stock`` 表但尚无财务数据时，``periods`` 为空列表；
        - 股票和财务数据都不存在时，``company_name`` 为 None，
          ``periods`` 为空列表；
        - 财务字段缺失时保持 None，不补 0。

    异常
    ----
    ValueError
        ``code`` 或 ``periods`` 不合法。
    RuntimeError
        数据库文件不存在，或读取表结构、执行查询失败。

    说明
    ----
    利润表与现金流量表字段是 YTD 累计口径，不是单季值；本函数只负责
    原始科目查询，不计算毛利率、ROE、同比等衍生指标。
    """
    # 先校验参数，再触碰数据库：非法输入不应触发任何 IO。
    normalized_code = _validate_code(code)
    periods = _validate_periods(periods)
    path = _resolve_db_path(db_path)

    conn = None
    try:
        conn = connect(path)

        # 单独查公司名称，这样即使公司已入库但财务表暂无数据，
        # 返回值里仍然能带上 company_name。
        # DuckDB 的结果集必须完整消费，使用 fetchall() 而不是 fetchone()。
        name_rows = conn.execute(_STOCK_NAME_SQL, [normalized_code]).fetchall()
        company_name = name_rows[0][0] if name_rows else None

        rows = conn.execute(
            _FINANCIAL_QUERY_SQL,
            [normalized_code, periods],
        ).fetchall()
    except duckdb.Error as exc:
        # 数据库文件损坏、缺表、锁冲突等底层错误统一包装成工具层异常，
        # 调用方不需要感知 DuckDB 的具体异常类型。
        raise RuntimeError(
            f"查询财务数据失败（code={normalized_code}）："
            f"{type(exc).__name__}: {exc}"
        ) from exc
    finally:
        # 无论查询成功与否都关闭连接，避免文件句柄泄漏。
        if conn is not None:
            conn.close()

    return {
        "code": normalized_code,
        "company_name": company_name,
        "periods": [_row_to_period_dict(row) for row in rows],
    }
