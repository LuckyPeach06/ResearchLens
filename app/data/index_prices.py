"""指数日线行情抓取与入库。

本模块负责把基准指数的日线行情写入 DuckDB 的 ``index_daily`` 表，
供回测做基准对比（例如策略净值对比沪深300）。指数行情与股票行情
分表存放，不会进入股票池、因子计算和筛选流程。

数据源
------
使用 AkShare 的 ``index_zh_daily_tx``（腾讯证券指数日线接口），与现有
股票行情 ``stock_zh_a_hist_tx`` 同源，口径一致；东方财富指数接口在
当前本地环境存在限流，不作为主数据源。

腾讯接口返回字段
----------------
``date / open / close / high / low / volume / turnover / amount``：

- ``volume`` 单位是股，``amount`` 单位是元；
- ``turnover``（换手率）不写入数据库，指数换手率对回测不是必需字段；
- 指数价格不存在复权概念，直接使用接口返回的收盘价。

入库约定
--------
- 按 ``(index_code, trade_date)`` 主键幂等 upsert，同一日期重复抓取
  只更新不新增；
- 空结果（区间内没有交易日）返回标准空表，不写库、不报错；
- 接口网络异常先重试，全部失败后抛 ``RuntimeError``，不写入半截数据。
"""

from __future__ import annotations

import time
from datetime import date, datetime, timedelta

import akshare as ak
import duckdb
import pandas as pd

from app.common.validation import parse_date

# index_daily 表的标准列顺序；抓取结果和入库入参都按这个顺序对齐。
INDEX_COLUMNS = [
    "index_code",
    "trade_date",
    "open",
    "high",
    "low",
    "close",
    "volume",
    "amount",
]

# 已确认可用的基准指数代码与中文简称映射。
# 指数名称不单独建表，先由代码常量维护；后续需要支持更多指数时再扩展。
BENCHMARK_INDEXES = {
    "000300": "沪深300",
}

# 网络接口总尝试次数与首次重试等待秒数。
# 第二次重试等待 base_delay * 2 秒，避免接口短暂抖动导致补录直接失败。
INDEX_FETCH_RETRIES = 3
INDEX_FETCH_RETRY_DELAY_SECONDS = 1.0

# 腾讯指数接口必须包含的原始字段；任一缺失说明接口结构变化，直接报错。
_REQUIRED_RAW_COLUMNS = (
    "date",
    "open",
    "high",
    "low",
    "close",
    "volume",
    "amount",
)

__all__ = [
    "BENCHMARK_INDEXES",
    "INDEX_COLUMNS",
    "INDEX_FETCH_RETRIES",
    "INDEX_FETCH_RETRY_DELAY_SECONDS",
    "compute_index_window",
    "fetch_index_prices",
    "insert_index_daily",
    "to_index_symbol",
]


def _validate_index_code(value: object) -> str:
    """校验指数代码格式并去掉首尾空白。

    参数
    ----
    value:
        待校验的指数代码，必须是 6 位 ASCII 数字字符串。

    返回
    ----
    str
        规范化后的 6 位指数代码。

    异常
    ----
    ValueError
        value 不是字符串，或格式不符合 6 位 ASCII 数字时抛出。
    """
    if not isinstance(value, str):
        raise ValueError("index_code 必须是 6 位数字字符串，例如 '000300'")
    normalized = value.strip()
    if (
        len(normalized) != 6
        or not normalized.isascii()
        or not normalized.isdigit()
    ):
        raise ValueError(
            f"index_code 必须是 6 位数字字符串，实际为：{value!r}"
        )
    return normalized


def to_index_symbol(index_code: str) -> str:
    """把 6 位指数代码转换为腾讯接口需要的交易所前缀代码。

    当前只支持沪深交易所常见指数前缀：
    - ``000`` 开头：上交所指数，加 ``sh`` 前缀，例如 ``000300 -> sh000300``；
    - ``399`` 开头：深交所指数，加 ``sz`` 前缀，例如 ``399300 -> sz399300``。

    参数
    ----
    index_code:
        6 位指数代码。

    返回
    ----
    str
        带交易所前缀的指数代码。

    异常
    ----
    ValueError
        指数代码格式不合法，或不属于支持的前缀时抛出。
    """
    normalized = _validate_index_code(index_code)
    if normalized.startswith("000"):
        return f"sh{normalized}"
    if normalized.startswith("399"):
        return f"sz{normalized}"
    raise ValueError(
        f"暂不支持该指数代码：{normalized}"
        "（仅支持 000 开头的上交所指数与 399 开头的深交所指数）"
    )


def _call_with_retry(
    func,
    *args,
    retries: int = INDEX_FETCH_RETRIES,
    base_delay: float = INDEX_FETCH_RETRY_DELAY_SECONDS,
    **kwargs,
):
    """调用可能失败的网络接口，失败后按指数退避重试。

    参数
    ----
    func:
        要调用的网络函数（通常是 AkShare 接口）。
    retries:
        总尝试次数，默认 ``INDEX_FETCH_RETRIES``（3 次）。
    base_delay:
        第一次重试前等待的秒数，第二次等待 ``base_delay * 2`` 秒。
    *args / **kwargs:
        透传给 ``func`` 的位置参数和关键字参数。

    返回
    ----
    object
        最后一次成功调用的返回值。

    异常
    ----
    Exception
        全部尝试都失败时，原样抛出最后一次异常，由调用方补充业务上下文。
    """
    last_error: Exception | None = None
    for attempt in range(1, retries + 1):
        try:
            return func(*args, **kwargs)
        except Exception as exc:  # 网络/限流/超时类异常统一重试
            last_error = exc
            if attempt < retries:
                time.sleep(base_delay * attempt)
    # 循环只有在最后一次尝试也失败时才会走到这里，last_error 必定存在。
    raise last_error  # type: ignore[misc]


def fetch_index_prices(
    index_code: str = "000300",
    start_date: str = "20230101",
    end_date: str | None = None,
) -> pd.DataFrame:
    """抓取指数日线行情并清洗为标准列结构。

    参数
    ----
    index_code:
        6 位指数代码，默认 ``"000300"``（沪深300）。
    start_date:
        起始日期，支持 ``YYYYMMDD`` 与 ``YYYY-MM-DD``。
    end_date:
        截止日期，支持 ``YYYYMMDD`` 与 ``YYYY-MM-DD``；不传时使用今天。

    返回
    ----
    pandas.DataFrame
        列顺序固定为 ``INDEX_COLUMNS``，按 ``trade_date`` 升序；
        接口返回空数据时返回带标准列名的空表，不抛异常。

    异常
    ----
    ValueError
        指数代码或日期格式不合法，或起始日期晚于截止日期。
    RuntimeError
        接口重试后仍失败，或返回字段结构不符合预期。
    """
    normalized_code = _validate_index_code(index_code)
    symbol = to_index_symbol(normalized_code)
    start_text = parse_date(
        start_date, "start_date", allow_compact=True
    ).strftime("%Y%m%d")
    if end_date is None:
        end_text = datetime.now().strftime("%Y%m%d")
    else:
        end_text = parse_date(
            end_date, "end_date", allow_compact=True
        ).strftime("%Y%m%d")
    if start_text > end_text:
        raise ValueError(
            "start_date 不能晚于 end_date"
            f"（start_date={start_date!r}, end_date={end_date!r}）"
        )

    try:
        raw = _call_with_retry(
            ak.index_zh_daily_tx,
            symbol=symbol,
            start_date=start_text,
            end_date=end_text,
        )
    except Exception as exc:
        raise RuntimeError(
            f"抓取指数行情失败（index_code={normalized_code}, "
            f"symbol={symbol}）：{type(exc).__name__}: {exc}"
        ) from exc

    if raw is None:
        return pd.DataFrame(columns=INDEX_COLUMNS)

    if not isinstance(raw, pd.DataFrame):
        try:
            raw = pd.DataFrame(raw)
        except Exception as exc:
            raise RuntimeError(
                f"指数行情接口返回格式异常（index_code={normalized_code}）："
                f"{type(exc).__name__}: {exc}"
            ) from exc

    if raw.empty:
        return pd.DataFrame(columns=INDEX_COLUMNS)

    missing_columns = [
        column
        for column in _REQUIRED_RAW_COLUMNS
        if column not in raw.columns
    ]
    if missing_columns:
        raise RuntimeError(
            f"指数行情接口返回字段缺失（index_code={normalized_code}）："
            f"{', '.join(missing_columns)}"
        )

    # 逐列清洗：日期解析失败的行丢弃，数值列无法解析的记为 NA 保持 NULL；
    # volume 与股票行情一样先 round 再转可空整数，避免浮点二进制误差导致
    # Int64 转换报错，也不把缺失成交量误写成 0。
    result = pd.DataFrame(
        {
            "index_code": [normalized_code] * len(raw),
            "trade_date": pd.to_datetime(
                raw["date"], errors="coerce"
            ).dt.date,
            "open": pd.to_numeric(raw["open"], errors="coerce"),
            "high": pd.to_numeric(raw["high"], errors="coerce"),
            "low": pd.to_numeric(raw["low"], errors="coerce"),
            "close": pd.to_numeric(raw["close"], errors="coerce"),
            "volume": pd.to_numeric(raw["volume"], errors="coerce")
            .round()
            .astype("Int64"),
            "amount": pd.to_numeric(raw["amount"], errors="coerce"),
        }
    )
    result = result[result["trade_date"].notna()].copy()
    if result.empty:
        return pd.DataFrame(columns=INDEX_COLUMNS)

    return (
        result.drop_duplicates(subset=["trade_date"], keep="last")
        .sort_values("trade_date")
        .reset_index(drop=True)[INDEX_COLUMNS]
    )


def insert_index_daily(
    conn: duckdb.DuckDBPyConnection,
    df: pd.DataFrame,
) -> int:
    """把指数日线行情幂等写入 ``index_daily`` 表。

    参数
    ----
    conn:
        已初始化的 DuckDB 连接（需已创建 ``index_daily`` 表）。
    df:
        包含 ``INDEX_COLUMNS`` 全部字段的行情 DataFrame；None 或空表直接跳过。

    返回
    ----
    int
        本次实际 upsert 的唯一 ``(index_code, trade_date)`` 行数。

    异常
    ----
    ValueError
        df 缺少必要字段时抛出。
    duckdb.Error
        写入失败时向上抛出，由调用方决定如何处理。
    """
    if df is None or df.empty:
        return 0

    missing_columns = [
        column for column in INDEX_COLUMNS if column not in df.columns
    ]
    if missing_columns:
        raise ValueError(
            f"指数行情数据缺少字段：{', '.join(missing_columns)}"
        )

    # 同一批数据内如果出现重复主键，保留最后一条，避免 DuckDB upsert
    # 在同一语句中多次命中同一行导致结果不确定。
    work = (
        df[INDEX_COLUMNS]
        .drop_duplicates(subset=["index_code", "trade_date"], keep="last")
        .copy()
    )
    if work.empty:
        return 0

    # 通过临时视图注册 DataFrame，再按 (index_code, trade_date) 幂等 upsert。
    conn.register("index_daily_temp", work)
    try:
        conn.execute(
            """
            INSERT INTO index_daily (
                index_code, trade_date, open, high, low, close, volume, amount
            )
            SELECT index_code, trade_date, open, high, low, close, volume, amount
            FROM index_daily_temp
            ON CONFLICT (index_code, trade_date) DO UPDATE SET
                open = EXCLUDED.open,
                high = EXCLUDED.high,
                low = EXCLUDED.low,
                close = EXCLUDED.close,
                volume = EXCLUDED.volume,
                amount = EXCLUDED.amount;
            """
        )
    finally:
        conn.unregister("index_daily_temp")
    return len(work)


def compute_index_window(
    latest: date | None,
    start_date: str,
    end_date: str | None,
    *,
    full: bool = False,
) -> tuple[date, bool]:
    """计算本次指数行情的实际抓取起点，以及是否需要跳过请求。

    规则
    ----
    1. ``full=True``：忽略本地已有数据，从 ``start_date`` 全量重抓；
    2. 本地没有该指数数据：从 ``start_date`` 开始；
    3. 本地已有数据：从 ``latest`` 的下一天开始增量抓取；
    4. 实际起点晚于截止日期：``skipped=True``，调用方不再请求接口。

    参数
    ----
    latest:
        本地 ``index_daily`` 中该指数的最新交易日；没有数据时为 None。
    start_date:
        起始日期，支持 ``YYYYMMDD`` 与 ``YYYY-MM-DD``。
    end_date:
        截止日期，支持 ``YYYYMMDD`` 与 ``YYYY-MM-DD``；不传时使用今天。
    full:
        是否强制全量重抓。

    返回
    ----
    tuple[date, bool]
        ``(actual_start, skipped)``：实际抓取起点与是否跳过请求。

    异常
    ----
    ValueError
        start_date 或 end_date 不合法，或 start_date 晚于 end_date。
    """
    # 先校验起止日期；未传结束日期时以今天作为增量抓取截止日。
    start = parse_date(start_date, "start_date", allow_compact=True)
    end = (
        date.today()
        if end_date is None
        else parse_date(end_date, "end_date", allow_compact=True)
    )
    if start > end:
        raise ValueError(
            "start_date 不能晚于 end_date"
            f"（start_date={start_date!r}, end_date={end_date!r}）"
        )

    if full or latest is None:
        actual_start = start
    else:
        actual_start = latest + timedelta(days=1)
    return actual_start, actual_start > end
