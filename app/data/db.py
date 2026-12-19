"""DuckDB 连接与表结构定义。

四张数据表的分工：
- stock：公司静态信息（代码、名称、行业、上市日、总股本）
- price_daily：日线行情（不复权价格）
- financial_report：财报原始科目（报告期口径）
- metric：由 financial_report + price_daily 计算出的衍生指标

另有一张运行日志表：
- logs.data_load_log：记录每次数据加载的批次、状态、行数、告警和耗时。

事实表与衍生表分离，任何指标都能回溯到原始科目重算；
日志表独立放在 logs schema，不参与数据表重置。
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import duckdb

from app.common import errors

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DB_PATH = PROJECT_ROOT / "data" / "research_lens.duckdb"


SCHEMA_SQL = """
-- 1. 股票基础信息表
CREATE TABLE IF NOT EXISTS stock (
    code VARCHAR PRIMARY KEY,
    name VARCHAR NOT NULL,
    industry VARCHAR,
    list_date DATE,
    total_shares BIGINT
);
COMMENT ON TABLE stock IS '股票基础信息维度表';
COMMENT ON COLUMN stock.code IS '股票代码，如 600519';
COMMENT ON COLUMN stock.name IS '公司名称';
COMMENT ON COLUMN stock.industry IS '所属行业';
COMMENT ON COLUMN stock.list_date IS '上市日期';
COMMENT ON COLUMN stock.total_shares IS '总股本';

-- 2. 日线行情表
CREATE TABLE IF NOT EXISTS price_daily (
    code VARCHAR NOT NULL,
    trade_date DATE NOT NULL,
    open DOUBLE,
    high DOUBLE,
    low DOUBLE,
    close DOUBLE,
    volume BIGINT,
    amount DOUBLE,
    PRIMARY KEY (code, trade_date)
);
COMMENT ON TABLE price_daily IS '股票日线行情表';
COMMENT ON COLUMN price_daily.code IS '股票代码';
COMMENT ON COLUMN price_daily.trade_date IS '交易日期';
COMMENT ON COLUMN price_daily.open IS '开盘价';
COMMENT ON COLUMN price_daily.high IS '最高价';
COMMENT ON COLUMN price_daily.low IS '最低价';
COMMENT ON COLUMN price_daily.close IS '收盘价';
COMMENT ON COLUMN price_daily.volume IS '成交量';
COMMENT ON COLUMN price_daily.amount IS '成交额';

-- 3. 财务报表汇总表
CREATE TABLE IF NOT EXISTS financial_report (
    code VARCHAR NOT NULL,
    period DATE NOT NULL,
    revenue DOUBLE,
    net_profit DOUBLE,
    total_assets DOUBLE,
    total_liabilities DOUBLE,
    equity DOUBLE,
    minority_interest DOUBLE,
    operating_cash_flow DOUBLE,
    gross_profit DOUBLE,
    total_shares BIGINT,
    -- 缺失标记：TRUE 表示当期来源报表缺失，供下游判断指标是否可用。
    -- 新库建表时直接带上这两列，不再对旧表做 ALTER 迁移。
    income_missing BOOLEAN DEFAULT FALSE,
    balance_missing BOOLEAN DEFAULT FALSE,
    PRIMARY KEY (code, period)
);
COMMENT ON TABLE financial_report IS '三大财务报表汇总表';
COMMENT ON COLUMN financial_report.code IS '股票代码';
COMMENT ON COLUMN financial_report.period IS '报告期(如 2023-12-31)';
COMMENT ON COLUMN financial_report.revenue IS '营业收入';
COMMENT ON COLUMN financial_report.net_profit IS '归属于母公司所有者的净利润';
COMMENT ON COLUMN financial_report.total_assets IS '总资产';
COMMENT ON COLUMN financial_report.total_liabilities IS '总负债';
COMMENT ON COLUMN financial_report.equity IS '归属于母公司股东权益';
COMMENT ON COLUMN financial_report.minority_interest IS '少数股东权益';
COMMENT ON COLUMN financial_report.operating_cash_flow IS '经营活动产生的现金流量净额';
COMMENT ON COLUMN financial_report.gross_profit IS '毛利润';
COMMENT ON COLUMN financial_report.total_shares IS '期末总股本';

-- 4. 财务指标表
CREATE TABLE IF NOT EXISTS metric (
    code VARCHAR NOT NULL,
    period DATE NOT NULL,
    pe DOUBLE,
    pb DOUBLE,
    roe DOUBLE,
    gross_margin DOUBLE,
    revenue_yoy DOUBLE,
    profit_yoy DOUBLE,
    PRIMARY KEY (code, period)
);
COMMENT ON TABLE metric IS '核心财务指标表';
COMMENT ON COLUMN metric.code IS '股票代码';
COMMENT ON COLUMN metric.period IS '报告期或交易日';
COMMENT ON COLUMN metric.pe IS '市盈率(PE)';
COMMENT ON COLUMN metric.pb IS '市净率(PB)';
COMMENT ON COLUMN metric.roe IS '净资产收益率(ROE)';
COMMENT ON COLUMN metric.gross_margin IS '毛利率';
COMMENT ON COLUMN metric.revenue_yoy IS '营收同比增长率';
COMMENT ON COLUMN metric.profit_yoy IS '净利润同比增长率';

-- 5. 数据加载运行日志表（logs schema）
-- 追加写，不设主键：同一次加载允许重跑，日志保留每次运行记录。
CREATE SCHEMA IF NOT EXISTS logs;
CREATE TABLE IF NOT EXISTS logs.data_load_log (
    batch_id VARCHAR NOT NULL,           -- 一次批量运行的唯一 ID
    task_type VARCHAR NOT NULL DEFAULT 'download', -- 任务类型：download / backfill_stock
    code VARCHAR NOT NULL,               -- 股票代码
    status VARCHAR NOT NULL,             -- ok / partial / no_financials / error
    stock_rows BIGINT,                   -- 本次写入或更新的 stock 行数
    price_rows BIGINT,                   -- 本次抓取或写入的行情行数
    financial_rows BIGINT,               -- 本次写入或更新的财务行数
    warnings VARCHAR,                    -- 逗号分隔的告警，如 price_empty
    error_message VARCHAR,               -- 异常类型和原因
    stock_info_source VARCHAR,           -- 股票信息来源：eastmoney / pool_fallback
    price_start VARCHAR,                 -- 行情起始日期 YYYYMMDD
    financial_start VARCHAR,             -- 财务起始报告期 YYYYMMDD
    end_date VARCHAR,                    -- 截止日期 YYYYMMDD
    started_at TIMESTAMP,                -- 本次加载开始时间
    finished_at TIMESTAMP,               -- 本次加载结束时间
    duration_ms BIGINT,                  -- 本次加载耗时（毫秒）
    created_at TIMESTAMP DEFAULT current_timestamp -- 日志写入时间
);
COMMENT ON TABLE logs.data_load_log IS '数据加载运行日志表';
COMMENT ON COLUMN logs.data_load_log.batch_id IS '一次批量运行的唯一 ID';
COMMENT ON COLUMN logs.data_load_log.task_type IS '任务类型：download / backfill_stock';
COMMENT ON COLUMN logs.data_load_log.code IS '股票代码';
COMMENT ON COLUMN logs.data_load_log.status IS '加载状态：ok / partial / no_financials / error';
COMMENT ON COLUMN logs.data_load_log.stock_rows IS '本次写入或更新的 stock 行数';
COMMENT ON COLUMN logs.data_load_log.price_rows IS '本次抓取或写入的行情行数';
COMMENT ON COLUMN logs.data_load_log.financial_rows IS '本次写入或更新的财务行数';
COMMENT ON COLUMN logs.data_load_log.warnings IS '逗号分隔的告警列表，如 price_empty,total_shares_backfilled';
COMMENT ON COLUMN logs.data_load_log.error_message IS '异常类型和原因';
COMMENT ON COLUMN logs.data_load_log.stock_info_source IS '股票信息来源：eastmoney / pool_fallback';
COMMENT ON COLUMN logs.data_load_log.price_start IS '行情起始日期 YYYYMMDD';
COMMENT ON COLUMN logs.data_load_log.financial_start IS '财务起始报告期 YYYYMMDD';
COMMENT ON COLUMN logs.data_load_log.end_date IS '截止日期 YYYYMMDD';
COMMENT ON COLUMN logs.data_load_log.started_at IS '本次加载开始时间';
COMMENT ON COLUMN logs.data_load_log.finished_at IS '本次加载结束时间';
COMMENT ON COLUMN logs.data_load_log.duration_ms IS '本次加载耗时（毫秒）';
COMMENT ON COLUMN logs.data_load_log.created_at IS '日志写入时间';
"""

# reset_schema 只清理四张数据表；
# logs.data_load_log 不在此列，历史运行日志会保留。
TABLES = ("metric", "financial_report", "price_daily", "stock")

def connect(db_path: str | Path | None = None) -> duckdb.DuckDBPyConnection:
    """连接 DuckDB；默认使用 data/research_lens.duckdb"""
    path = Path(db_path) if db_path is not None else DEFAULT_DB_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    return duckdb.connect(str(path))


def resolve_db_path(db_path: str | Path | None = None) -> Path:
    """解析并确认只读查询使用的 DuckDB 文件已存在。

    参数
    ----
    db_path:
        调用方指定的数据库路径；传 None 时使用项目默认的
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
    只读查询工具不能像 ``connect()`` 那样在磁盘上随手创建空库，
    因此先检查文件是否存在，再交给 ``open_existing_db()`` 打开。
    """
    path = Path(db_path) if db_path is not None else DEFAULT_DB_PATH
    if not path.is_file():
        raise RuntimeError(errors.database_not_found_error(path))
    return path


@contextmanager
def open_existing_db(
    db_path: str | Path | None = None,
) -> Iterator[duckdb.DuckDBPyConnection]:
    """打开一个已存在的 DuckDB 连接，并在退出上下文时自动关闭。

    参数
    ----
    db_path:
        数据库文件路径；传 None 时使用默认数据库。

    生成
    ----
    duckdb.DuckDBPyConnection
        可执行只读查询的连接。

    异常
    ----
    RuntimeError
        数据库文件不存在时由 ``resolve_db_path()`` 抛出。
    duckdb.Error
        打开数据库或执行查询时的底层错误不在这里吞掉，
        由调用方补充业务上下文后包装成 ``RuntimeError``。

    说明
    ----
    使用 ``with open_existing_db(...) as conn`` 可以保证查询异常时连接
    仍然被关闭，避免文件句柄泄漏。
    """
    conn = connect(resolve_db_path(db_path))
    try:
        yield conn
    finally:
        conn.close()

def init_schema(conn: duckdb.DuckDBPyConnection) -> None:
    """初始化四张数据表和加载日志表（幂等建表）。

    创建内容：
    - main schema 下的 stock / price_daily / financial_report / metric；
    - logs schema 下的 data_load_log。

    逐条执行 DDL：
    DuckDB 一次 execute 多条语句时，可能留下未消费的结果集，
    下一次 register/execute 会报 ResourceInUseException。
    因此这里按分号拆分，逐条 execute。
    """
    for statement in SCHEMA_SQL.split(";"):
        if statement.strip():
            conn.execute(statement)


def reset_schema(conn: duckdb.DuckDBPyConnection) -> None:
    """清空并重建四张数据表（危险操作，仅用于初始化/重下全量数据）。

    只删除 TABLES 中的四张数据表；
    logs.data_load_log 不在 TABLES 中，历史加载日志会保留。
    """
    for table in TABLES:
        conn.execute(f"DROP TABLE IF EXISTS {table}")
    init_schema(conn)


