"""财务数据抓取、转换与入库（W1.4）。

整体数据流
----------
    AkShare 三个财务接口
        ├─ stock_financial_abstract            财务摘要（宽表）
        ├─ stock_financial_report_sina(利润表)  营业收入 / 营业成本 / 归母净利润
        └─ stock_financial_report_sina(资产负债表) 资产 / 负债 / 权益 / 股本
                    │
                    ▼
            transform_financials()      纯转换：对齐报告期、映射字段、处理缺失
                    │
                    ▼
            insert_financial_report()   写库：NaN→NULL，按 (code, period) 幂等 upsert
                    │
                    ▼
                  DuckDB

股票基础信息单独走一条链路：
    fetch_stock_info() → insert_stock()（按 code 幂等 upsert）

核心口径
----------------------------------------
- 报告期是年初至今累计值（YTD），不还原单季；
- revenue 优先利润表的“营业收入”，缺失时才回退 abstract 的“营业总收入”；
- net_profit 只取“归属于母公司所有者的净利润”，不拿“净利润”代替；
- gross_profit 只在利润表自身的“营业收入”和“营业成本”都拿到时计算；
  abstract 的“营业成本”实际是“营业总成本”，绝不能用于毛利率；
- operating_cash_flow 取 abstract 的“经营现金流量净额”；
- equity 优先“归属于母公司股东权益合计”，缺失时才用
  “所有者权益合计 − 少数股东权益”反推；
- 取不到的金额/日期/股数一律写 NULL，不补 0；
- income_missing / balance_missing 标记当期利润表/资产负债表是否缺失，
  下游据此判断毛利、ROE 等指标是否可用。
"""

from __future__ import annotations

import math
import time
import warnings
from datetime import date, datetime

import akshare as ak
import duckdb
import pandas as pd

from app.data.download_data import to_market_symbol


FINANCIAL_COLUMNS = [
    "code",                 # 股票代码，如 601088
    "period",               # 报告期，DATE 类型，如 2025-12-31
    "revenue",              # 营业收入
    "net_profit",           # 归属于母公司所有者的净利润
    "total_assets",         # 总资产
    "total_liabilities",    # 总负债
    "equity",               # 归属于母公司股东权益
    "minority_interest",    # 少数股东权益
    "operating_cash_flow",  # 经营活动产生的现金流量净额
    "gross_profit",         # 毛利润 = 营业收入 - 营业成本
    "total_shares",         # 期末总股本
    "income_missing",       # TRUE：当期利润表缺失
    "balance_missing",      # TRUE：当期资产负债表缺失
]

FINANCIAL_START = "20220101"

# 股票基础信息表的标准列
STOCK_COLUMNS = ["code", "name", "industry", "list_date", "total_shares"]


# ---------------------------------------------------------------------------
# 通用小工具
# ---------------------------------------------------------------------------

def _is_empty(value) -> bool:
    """判断一个数据源是否为空"""
    return value is None or not isinstance(value, pd.DataFrame) or value.empty


def _date_key(value) -> str | None:
    """把各种日期写法统一成 YYYYMMDD 字符串，解析失败返回 None。

    需要兼容的来源格式：
    - AkShare abstract 的列名：20231231（字符串或整数）
    - 新浪报表的“报告日”：20231231
    - pandas Timestamp：2023-12-31 00:00:00
    - Python date：date(2023, 12, 31)

    返回 None 而不是抛异常，是因为财务数据里经常出现空日期/异常日期，
    单条脏数据不应该让整批转换失败。
    """
    if value is None:
        return None

    # Python 的 date/datetime（pandas.Timestamp 也是 datetime 的子类）
    # 直接格式化，避免后面再做字符串清洗。
    if isinstance(value, (datetime, date)):
        return value.strftime("%Y%m%d")

    # pd.NaT、np.nan 等空值
    try:
        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        pass

    text = str(value).strip()
    if text.lower() in {"", "-", "--", "none", "nan", "nat"}:
        return None

    # 去掉 - 和 /，再去掉时间部分，只保留前 8 位数字。
    # 例如 "2023-12-31 00:00:00" -> "20231231"。
    text = text.replace("-", "").replace("/", "").split(" ")[0][:8]
    if len(text) != 8 or not text.isdigit():
        return None
    return text


def _period_to_date(value) -> date | None:
    """把报告期转成 Python date，供 DuckDB 的 DATE 列使用。

    先复用 _date_key 做格式归一化，再用 strptime 校验日期是否真实存在
    （例如 20230230 会被 strptime 判为非法，返回 None）。
    """
    key = _date_key(value)
    if key is None:
        return None
    try:
        return datetime.strptime(key, "%Y%m%d").date()
    except ValueError:
        return None


def _to_float(value) -> float | None:
    """把接口返回值转成 float，转不了就返回 None。

    需要处理的常见脏数据：
    - 千分位："1,234.5" -> 1234.5
    - 空串 / "-" / "--" / "None" / "nan" -> None
    - inf / -inf -> None（不是合法财务数值）
    - pandas 的 NA/NaT -> None
    """
    if value is None:
        return None

    if isinstance(value, str):
        text = value.strip().replace(",", "")
        if text.lower() in {"", "-", "--", "none", "nan", "nat"}:
            return None
        value = text

    try:
        number = float(value)
    except (TypeError, ValueError):
        return None

    # 财务数据里出现 inf 说明源数据异常，按缺失处理。
    if not math.isfinite(number):
        return None
    return number


def _to_int(value) -> int | None:
    """把股数等字段转成 int；转不了返回 None。

    先走 _to_float，兼容 "1,000,000"、1000000.0 这类写法
    """
    number = _to_float(value)
    return int(number) if number is not None else None


def _text_or_none(value) -> str | None:
    """把文本字段清洗成字符串；空值/“None”/“nan”统一返回 None。

    避免把 None 写成字符串 "None"
    """
    if value is None:
        return None

    try:
        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        pass

    text = str(value).strip()
    if not text or text.lower() in {"none", "nan", "nat"}:
        return None
    return text


def _cell(row, *names):
    """按候选列名依次取值，返回第一个非空值；都取不到返回 None。

    为什么需要多个候选名？
    不同数据源/不同年份的列名可能有细微差异，例如：
    - "所有者权益(或股东权益)合计"（半角括号）
    - "所有者权益（或股东权益）合计"（全角括号）
    - "归属于母公司股东的净利润" / "归属于母公司所有者的净利润"

    row 既可能是 pandas Series，也可能是普通 dict；
    用 `name in row` 对两者都能判断“是否存在这个字段”。
    """
    for name in names:
        try:
            if name not in row:
                continue
        except TypeError:
            continue

        value = row[name]
        try:
            if pd.isna(value):
                continue
        except (TypeError, ValueError):
            pass
        return value
    return None


def _abstract_common(abstract: pd.DataFrame) -> pd.DataFrame | None:
    """把 abstract 宽表整理成“指标 × 报告期”的二维表。

    abstract 的原始结构大致是：
        选项      指标          20231231  20230930 ...
        常用指标  营业总收入     1000      ...
        常用指标  归母净利润     200       ...
        ...

    处理步骤：
    1. 优先只保留“选项 == 常用指标”的行，避免同名/派生指标干扰；
    2. 按“指标”去重（保留第一条），防止同一指标出现多行；
    3. 把“指标”设为行索引；
    4. 把报告期列名统一转成字符串，方便后面用 "20231231" 查找。

    返回 None 表示 abstract 不可用（为空或没有“指标”列）。
    """
    if _is_empty(abstract) or "指标" not in abstract.columns:
        return None

    work = abstract.copy()

    # 有些版本/接口没有“选项”列；有的话优先取常用指标。
    if "选项" in work.columns:
        common = work[work["选项"].astype(str) == "常用指标"]
        if not common.empty:
            work = common

    work = work.drop_duplicates(subset=["指标"], keep="first")
    work["指标"] = work["指标"].astype(str).str.strip()
    work = work.set_index("指标")

    # 报告期列名可能是 int 20231231、Timestamp 等，统一转字符串
    work.columns = [str(column) for column in work.columns]
    return work


def _abstract_value(common: pd.DataFrame | None, names: tuple[str, ...], period: str):
    """从 abstract 常用指标里按候选名称取一个数值；取不到返回 None。

    names 是候选指标名，按顺序尝试。例如经营现金流在不同版本里可能叫：
    - "经营现金流量净额"
    - "经营活动产生的现金流量净额"

    只有值真正非空才返回，避免第一个候选名存在但值为空时提前结束。
    """
    if common is None:
        return None

    for name in names:
        if name in common.index and period in common.columns:
            value = _to_float(common.at[name, period])
            if value is not None:
                return value
    return None


def _abstract_periods(common: pd.DataFrame | None, start_key: str, end_key: str) -> set[str]:
    """从 abstract 的列名里收集报告期，并过滤到 [start_key, end_key] 范围。

    abstract 宽表的列就是报告期；这里把列名统一成 YYYYMMDD 后去重。
    """
    if common is None:
        return set()

    periods = set()
    for column in common.columns:
        key = _date_key(column)
        if key is not None and start_key <= key <= end_key:
            periods.add(key)
    return periods


def _statement_index(statement: pd.DataFrame, start_key: str, end_key: str) -> dict[str, pd.Series]:
    """把利润表/资产负债表整理成 {报告期: 该行数据} 的字典。

    处理步骤：
    1. 必须有“报告日”列，否则视为空表；
    2. 把“报告日”统一成 YYYYMMDD；
    3. 过滤到日期范围；
    4. 同一报告期出现多行时保留最后一行（通常是最新修订版）；
    5. 转成 dict，主流程按 period 直接取行，避免反复 DataFrame 查询。
    """
    if _is_empty(statement) or "报告日" not in statement.columns:
        return {}

    work = statement.copy()
    # 把这一列的每一个元素，都单独交给 _date_key 函数去处理一遍。
    # 然后把转换后的新结果，作为新的一列，命名为 _period
    work["_period"] = work["报告日"].map(_date_key)
    # notna判断 _period 这一列里，哪些不是空值（NaN 或 None）。返回一列布尔值，比如 [True, True, False]。
    # 布尔索引。只保留 True 的那几行，把 False 直接删掉。
    work = work[work["_period"].notna()]
    work = work[(work["_period"] >= start_key) & (work["_period"] <= end_key)]
    # 如果同一个日期出现两遍，保留最后出现的那一条
    work = work.drop_duplicates(subset=["_period"], keep="last")

    # iterrows 在这里是可以接受的：每家公司只有约 19 个报告期，
    # 不是逐行处理几万条行情数据。
    return {row["_period"]: row for _, row in work.iterrows()}


def _prepare_for_duckdb(df: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    """入库前把 pandas 的空值统一转成 Python None。

    关键坑：pandas 的 NaN 和 DuckDB 的 NULL 不是一回事。
    DuckDB 会把 float('nan') 当成一个特殊的浮点值存进去，
    之后用 `IS NULL` 查不到，指标计算也会被 NaN 污染。

    做法：
    1. 只保留目标列，避免 DataFrame 里的临时列被注册；
    2. 转成 object 类型，让 None 可以替代 NaN/NaT/pd.NA；
    3. `where(pd.notna(series), None)` 把空值位置替换成 None。

    注意：0.0 是“真值”，pd.notna(0.0) 为 True，所以不会被替换。
    """
    view = df[columns].copy()
    for column in columns:
        series = view[column]
        view[column] = series.astype(object).where(pd.notna(series), None)
    return view


# ---------------------------------------------------------------------------
# 转换：把三张原始表变成标准财务表
# ---------------------------------------------------------------------------

def transform_financials(
    code,
    abstract: pd.DataFrame,
    income: pd.DataFrame,
    balance: pd.DataFrame,
    start_date: str | date | None = None,
    end_date: str | date | None = None,
) -> pd.DataFrame:
    """把摘要、利润表、资产负债表转换成标准 13 列财务表。

    参数
    ----
    code:
        6 位股票代码，例如 "601088"。
    abstract:
        `ak.stock_financial_abstract` 返回的宽表，可以为空。
    income:
        `ak.stock_financial_report_sina(indicator="利润表")` 返回的明细表，可以为空。
    balance:
        `ak.stock_financial_report_sina(indicator="资产负债表")` 返回的明细表，可以为空。
    start_date / end_date:
        报告期过滤范围，支持 "20220101"、"2022-01-01"、date 等写法；
        传 None 表示不限制。

    返回
    ----
    pandas.DataFrame
        列顺序固定为 FINANCIAL_COLUMNS；
        没有任何有效报告期时返回空表（仍带 13 列），不抛异常。

    处理思路
    --------
    1. 三张表各自按报告期建立索引；
    2. 取三个来源报告期的并集（某张表缺某一期，其他表仍可能提供数据）；
    3. 逐期映射字段，按优先级选择来源；
    4. 记录 income_missing / balance_missing；
    5. 如果某一期所有字段都为空，则跳过该期，避免写入全 NULL 占位行。
    """
    # 日期范围转成 YYYYMMDD 字符串；None 用极小/极大值表示“不限制”。
    start_key = _date_key(start_date) or "00000000"
    end_key = _date_key(end_date) or "99999999"

    # 三个来源各自整理成“按报告期可查”的结构。
    common = _abstract_common(abstract)
    income_index = _statement_index(income, start_key, end_key)
    balance_index = _statement_index(balance, start_key, end_key)

    # 报告期并集：例如利润表有 2025Q3、资产负债表只有 2025H1，
    # 两个报告期都会进入候选，缺的那张表按缺失规则处理。
    periods = (
        set(income_index)
        | set(balance_index)
        | _abstract_periods(common, start_key, end_key)
    )

    rows: list[dict] = []

    # 按报告期升序处理，最终输出也是时间升序。
    for period in sorted(periods):
        period_date = _period_to_date(period)
        if period_date is None:
            # 无法解析的报告期不能作为主键，直接跳过。
            continue

        income_row = income_index.get(period)
        balance_row = balance_index.get(period)

        # ------------------------------------------------------------------
        # 1) 利润表字段：收入、成本、归母净利润
        # ------------------------------------------------------------------
        income_revenue = None
        income_cost = None
        net_profit = None

        if income_row is not None:
            # 真实新浪利润表的收入列叫“营业收入”；
            # 这里同时兼容“营业总收入”，防止不同版本列名变化。
            income_revenue = _to_float(
                _cell(income_row, "营业收入", "营业总收入")
            )
            income_cost = _to_float(_cell(income_row, "营业成本"))

            # 只取归母净利润，不取“净利润”。
            # 少数股东损益不属于母公司股东，混入会让 ROE/净利率口径错误。
            net_profit = _to_float(
                _cell(
                    income_row,
                    "归属于母公司所有者的净利润",
                    "归属于母公司股东的净利润",
                )
            )

        # 利润表没有收入/利润时，才回退 abstract。
        # 注意：这里只回退“收入”和“归母净利润”，不回退成本。
        revenue = income_revenue
        if revenue is None:
            revenue = _abstract_value(common, ("营业总收入", "营业收入"), period)
        if net_profit is None:
            net_profit = _abstract_value(common, ("归母净利润",), period)

        # 毛利只认利润表口径：
        #   gross_profit = 利润表营业收入 - 利润表营业成本
        # 如果成本缺失，毛利必须是 NULL，不能用 abstract 的“营业成本”补。
        # 因为 abstract 的“营业成本”实际是“营业总成本”，
        # 包含税金、销售/管理/研发/财务费用，会严重低估毛利率。
        gross_profit = (
            income_revenue - income_cost
            if income_revenue is not None and income_cost is not None
            else None
        )

        # 经营现金流不在利润表里，统一从 abstract 的常用指标取。
        operating_cash_flow = _abstract_value(
            common,
            ("经营现金流量净额", "经营活动产生的现金流量净额"),
            period,
        )

        # ------------------------------------------------------------------
        # 2) 资产负债表字段：资产、负债、权益、少数股东权益、期末股本
        # ------------------------------------------------------------------
        total_assets = None
        total_liabilities = None
        equity = None
        minority_interest = None
        total_shares = None

        if balance_row is not None:
            total_assets = _to_float(_cell(balance_row, "资产总计"))
            total_liabilities = _to_float(_cell(balance_row, "负债合计"))
            minority_interest = _to_float(_cell(balance_row, "少数股东权益"))

            # 优先直接取“归属于母公司股东权益合计”。
            equity = _to_float(
                _cell(
                    balance_row,
                    "归属于母公司股东权益合计",
                    "归属于母公司所有者权益合计",
                )
            )

            # 如果没有归母权益行，才尝试“总权益 - 少数股东权益”。
            # 注意：只有总权益和少数股东权益都拿到时才做减法；
            # 少了任何一个都不能把未知当 0，否则 equity 会偏大。
            if equity is None:
                total_equity = _to_float(
                    _cell(
                        balance_row,
                        "所有者权益(或股东权益)合计",
                        "所有者权益（或股东权益）合计",
                    )
                )
                if total_equity is not None and minority_interest is not None:
                    equity = total_equity - minority_interest

            # 期末总股本
            total_shares = _to_int(
                _cell(
                    balance_row,
                    "实收资本(或股本)",
                    "实收资本（或股本）",
                )
            )

        # 资产负债表整张缺失时：
        # - 总资产/总负债是时点数，abstract 有同口径数据，可以兜底；
        # - 归母权益/少数股东权益/期末股本没有可靠拆分，必须保持 NULL。
        if total_assets is None:
            total_assets = _abstract_value(common, ("总资产",), period)
        if total_liabilities is None:
            total_liabilities = _abstract_value(common, ("总负债",), period)

        # ------------------------------------------------------------------
        # 3) 空期判断与缺失标记
        # ------------------------------------------------------------------
        values = (
            revenue,
            net_profit,
            total_assets,
            total_liabilities,
            equity,
            minority_interest,
            operating_cash_flow,
            gross_profit,
            total_shares,
        )

        # 如果这一期三源都没有任何有效字段，就不写行。
        if all(value is None for value in values):
            continue

        rows.append(
            {
                "code": str(code),
                "period": period_date,
                "revenue": revenue,
                "net_profit": net_profit,
                "total_assets": total_assets,
                "total_liabilities": total_liabilities,
                "equity": equity,
                "minority_interest": minority_interest,
                "operating_cash_flow": operating_cash_flow,
                "gross_profit": gross_profit,
                "total_shares": total_shares,
                # 标记的是“当期报表行是否存在”，不是“字段是否为空”。
                "income_missing": income_row is None,
                "balance_missing": balance_row is None,
            }
        )

    # 没有任何有效报告期：返回带列名的空表，保持调用方处理逻辑一致。
    if not rows:
        return pd.DataFrame(columns=FINANCIAL_COLUMNS)

    result = pd.DataFrame(rows, columns=FINANCIAL_COLUMNS)
    return result.sort_values("period").reset_index(drop=True)


# ---------------------------------------------------------------------------
# 抓取：只负责联网，不写库
# ---------------------------------------------------------------------------

def _call_with_retry(func, *args, retries: int = 3, base_delay: float = 1.0, **kwargs):
    """调用一个可能失败的网络函数，失败后按指数退避重试。

    参数
    ----
    func:
        要调用的函数（通常是 AkShare 接口）。
    retries:
        总尝试次数，默认 3 次。
    base_delay:
        第一次重试前等待 base_delay 秒，第二次等待 base_delay * 2 秒。
        给服务端恢复时间，但也不能把脚本卡太久。

    返回值
    ------
    最后一次成功调用的返回值；全部失败时抛出最后一次异常。
    """
    last_error = None
    for attempt in range(1, retries + 1):
        try:
            return func(*args, **kwargs)
        except Exception as exc:  # 网络/限流类异常重试
            last_error = exc
            if attempt < retries:
                time.sleep(base_delay * attempt)
    raise last_error


def _fetch_source(label: str, func):
    """抓取单个数据源，返回 (DataFrame, 异常或 None)。

    这个函数不会把异常直接抛给主流程，而是：
    - 重试 3 次；
    - 仍失败则打印 warning，并返回空表 + 异常对象；
    - 主流程据此决定“降级”还是“三源全失败时报错”。
    """
    try:
        result = _call_with_retry(func)
    except Exception as exc:
        warnings.warn(
            f"{label}获取失败（已重试 3 次）：{type(exc).__name__}: {exc}",
            RuntimeWarning,
            stacklevel=2,
        )
        return pd.DataFrame(), exc

    if result is None:
        return pd.DataFrame(), None

    # AkShare 正常返回 DataFrame；如果返回 list/dict，尽量转成 DataFrame。
    if not isinstance(result, pd.DataFrame):
        try:
            result = pd.DataFrame(result)
        except Exception:
            return pd.DataFrame(), None

    return result, None


def fetch_financials(code, start_date=FINANCIAL_START, end_date=None) -> pd.DataFrame:
    """抓取摘要、利润表、资产负债表，并转换为标准财务表。

    参数
    ----
    code:
        6 位股票代码。
    start_date:
        起始报告期，默认 20220101（2022 年作为 2023 同比基期）。
    end_date:
        截止报告期，默认今天。

    行为
    ----
    - 三个数据源分别重试 3 次；
    - 单个源失败：warning + 降级，继续用其余源；
    - 三源均为空且存在异常：抛 RuntimeError（不能静默当成“公司无数据”）；
    - 三源均为空且无异常：返回空标准表（数据源确实没有数据）。
    """
    if end_date is None:
        end_date = datetime.now().strftime("%Y%m%d")

    # 新浪接口需要交易所前缀，例如 sh601088 / sz000858。
    market_code = to_market_symbol(code)

    abstract, abstract_error = _fetch_source(
        "财务摘要",
        lambda: ak.stock_financial_abstract(symbol=code),
    )
    income, income_error = _fetch_source(
        "利润表",
        lambda: ak.stock_financial_report_sina(
            symbol=market_code,
            indicator="利润表",
        ),
    )
    balance, balance_error = _fetch_source(
        "资产负债表",
        lambda: ak.stock_financial_report_sina(
            symbol=market_code,
            indicator="资产负债表",
        ),
    )

    errors = [
        error
        for error in (abstract_error, income_error, balance_error)
        if error is not None
    ]

    # 三源全空：有异常就是“接口失败”，没有异常就是“确实没有数据”。
    if _is_empty(abstract) and _is_empty(income) and _is_empty(balance):
        if errors:
            details = "; ".join(
                f"{type(error).__name__}: {error}" for error in errors
            )
            raise RuntimeError(f"三大财务数据源均获取失败：{details}")

        warnings.warn(
            f"{code} 三大财务数据源均返回空数据",
            RuntimeWarning,
            stacklevel=2,
        )
        return pd.DataFrame(columns=FINANCIAL_COLUMNS)

    # 只要还有一个源有数据，就进入转换；缺失的源由 transform 打标记/置 NULL。
    return transform_financials(
        code,
        abstract,
        income,
        balance,
        start_date,
        end_date,
    )


def fetch_stock_info(
    code,
    fallback_name,
    fallback_industry=None,
    fallback_list_date=None,
    fallback_total_shares=None,
    use_eastmoney: bool = True,
) -> pd.DataFrame:
    """取股票基础信息；东财接口失败时使用股票池兜底。

    参数
    ----
    code:
        6 位股票代码。
    fallback_name:
        股票池里的公司名称，必填；`stock.name` 是 NOT NULL。
    fallback_industry / fallback_list_date / fallback_total_shares:
        可选兜底值。东财接口限流时，名称/行业至少还能从股票池拿到。
    use_eastmoney:
        是否调用东财 `stock_individual_info_em`。
        False 时不发起东财请求，直接用股票池兜底；
        本地东财持续限流时，可通过 `--skip-eastmoney` 使用这个模式。

    返回
    ----
    单行 DataFrame，列顺序为 STOCK_COLUMNS。
    DataFrame.attrs["stock_info_source"] 记录来源：
    - "eastmoney"：东财调用成功并解析到数据；
    - "pool_fallback"：跳过东财，或东财失败/返回空数据。

    说明
    ----
    东财 `stock_individual_info_em` 是 push2 接口，容易限流。
    因此这里把“接口成功”视为增强信息，把“股票池”视为最低保障：
    - name 为空 → 用 fallback_name，仍为空则报错；
    - industry 为空 → 用 fallback_industry，不写字符串 "None"；
    - list_date 为空 → 保持 NULL；
    - total_shares 为空 → 保持 NULL，后续脚本可用财报期末股本回填。
    """
    raw = None
    info = {}

    # 默认来源是股票池；只有东财真正解析到 item/value 数据时才改成 eastmoney。
    stock_info_source = "pool_fallback"

    if use_eastmoney:
        try:
            raw = _call_with_retry(ak.stock_individual_info_em, symbol=code)
        except Exception as exc:
            warnings.warn(
                f"股票基础信息获取失败，使用股票池兜底：{type(exc).__name__}: {exc}",
                RuntimeWarning,
                stacklevel=2,
            )

        # 东财返回的是两列：item / value。转成 dict 后按中文键取值。
        if (
            isinstance(raw, pd.DataFrame)
            and not raw.empty
            and {"item", "value"}.issubset(raw.columns)
        ):
            info = dict(zip(raw["item"].astype(str), raw["value"]))
            if info:
                stock_info_source = "eastmoney"

    # 名称是 stock.name NOT NULL 的唯一保障，必须先兜底再校验。
    name = _text_or_none(info.get("股票简称")) or _text_or_none(fallback_name)
    if name is None:
        raise ValueError(f"股票 {code} 名称为空，无法写入 stock.name")

    industry = _text_or_none(info.get("行业")) or _text_or_none(fallback_industry)

    # 上市时间可能是 20010827，也可能是 2001-08-27；
    # 解析失败时保持 None，不伪造一个默认日期。
    list_date = _period_to_date(info.get("上市时间"))
    if list_date is None:
        list_date = _period_to_date(fallback_list_date)

    total_shares = _to_int(info.get("总股本"))
    if total_shares is None:
        total_shares = _to_int(fallback_total_shares)

    result = pd.DataFrame(
        [
            {
                "code": str(code),
                "name": name,
                "industry": industry,
                "list_date": list_date,
                "total_shares": total_shares,
            }
        ],
        columns=STOCK_COLUMNS,
    )
    result.attrs["stock_info_source"] = stock_info_source
    return result


# ---------------------------------------------------------------------------
# 四、入库：只负责写库，不做业务映射
# ---------------------------------------------------------------------------

def insert_financial_report(
    conn: duckdb.DuckDBPyConnection,
    df: pd.DataFrame,
) -> int:
    """财务数据入库，按 (code, period) 幂等 upsert。

    参数
    ----
    conn:
        DuckDB 连接。
    df:
        `transform_financials` 产出的标准 13 列表。

    返回
    ----
    本次尝试写入的行数（不是数据库最终行数）。

    实现要点
    --------
    1. 先 `_prepare_for_duckdb` 把 NaN/NaT/pd.NA 转成 None；
    2. `register` 把 DataFrame 注册成临时视图，DuckDB 可以直接 SELECT；
    3. `INSERT ... ON CONFLICT (code, period) DO UPDATE`：
       - 主键已存在时更新，不产生重复行；
       - `EXCLUDED.xxx` 表示“本次准备插入的新值”；
    4. `try/finally` 保证异常时也会 `unregister`，避免临时视图残留。

    DuckDB 注意点
    -------------
    不要在 `register` 前留下未消费的查询结果（例如只 fetchone 一条），
    否则可能报 ResourceInUseException；项目统一用 fetchall() 消费结果。
    """
    if df is None or df.empty:
        return 0

    view = _prepare_for_duckdb(df, FINANCIAL_COLUMNS)

    # 把 DataFrame 变成 DuckDB 能查询的临时视图。
    # 视图名固定即可：每次 insert 结束都会 unregister。
    conn.register("financial_temp", view)
    try:
        conn.execute(
            """
            INSERT INTO financial_report (
                code, period, revenue, net_profit, total_assets, total_liabilities,
                equity, minority_interest, operating_cash_flow, gross_profit,
                total_shares, income_missing, balance_missing
            )
            SELECT
                code, period, revenue, net_profit, total_assets, total_liabilities,
                equity, minority_interest, operating_cash_flow, gross_profit,
                total_shares, income_missing, balance_missing
            FROM financial_temp
            ON CONFLICT (code, period) DO UPDATE SET
                revenue = EXCLUDED.revenue,
                net_profit = EXCLUDED.net_profit,
                total_assets = EXCLUDED.total_assets,
                total_liabilities = EXCLUDED.total_liabilities,
                equity = EXCLUDED.equity,
                minority_interest = EXCLUDED.minority_interest,
                operating_cash_flow = EXCLUDED.operating_cash_flow,
                gross_profit = EXCLUDED.gross_profit,
                total_shares = EXCLUDED.total_shares,
                income_missing = EXCLUDED.income_missing,
                balance_missing = EXCLUDED.balance_missing;
            """
        )
    finally:
        # 无论 insert 成功还是失败，都释放临时视图，保持连接干净。
        conn.unregister("financial_temp")

    return len(view)


def insert_stock(conn: duckdb.DuckDBPyConnection, df: pd.DataFrame) -> int:
    """股票基础信息入库，按 code 幂等 upsert。

    与 insert_financial_report 的结构一致：
    DataFrame → 临时视图 → INSERT ... ON CONFLICT DO UPDATE。

    额外校验 `name`：
    - `stock.name` 是 NOT NULL；
    - 空字符串虽然不是 NULL，但同样没有业务意义，也拒绝写入。
    """
    if df is None or df.empty:
        return 0

    view = _prepare_for_duckdb(df, STOCK_COLUMNS)

    # 名称必须存在且非空白；否则直接报错，让调用方用股票池兜底后重试。
    if view["name"].isna().any() or (
        view["name"].fillna("").astype(str).str.strip() == ""
    ).any():
        raise ValueError("stock.name 不能为空")

    conn.register("stock_temp", view)
    try:
        conn.execute(
            """
            INSERT INTO stock (code, name, industry, list_date, total_shares)
            SELECT code, name, industry, list_date, total_shares
            FROM stock_temp
            ON CONFLICT (code) DO UPDATE SET
                name = EXCLUDED.name,
                -- 新数据为 NULL 时保留已有值，避免跳过东财后用 NULL
                -- 覆盖 backfill 补好的 industry / list_date / total_shares。
                industry = COALESCE(EXCLUDED.industry, stock.industry),
                list_date = COALESCE(EXCLUDED.list_date, stock.list_date),
                total_shares = COALESCE(EXCLUDED.total_shares, stock.total_shares);
            """
        )
    finally:
        conn.unregister("stock_temp")

    return len(view)
