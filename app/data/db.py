"""DuckDB 连接与表结构定义。

四张表的分工：
- stock：公司静态信息（代码、名称、行业、上市日、总股本）
- price_daily：日线行情（不复权价格）
- financial_report：财报原始科目（报告期口径）
- metric：由 financial_report + price_daily 计算出的衍生指标

事实表与衍生表分离，任何指标都能回溯到原始科目重算。
"""

from __future__ import annotations

from pathlib import Path

import duckdb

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
"""

TABLES = ("metric", "financial_report", "price_daily", "stock")

def connect(db_path: str | Path | None = None) -> duckdb.DuckDBPyConnection:
    """连接 DuckDB；默认使用 data/research_lens.duckdb"""
    path = Path(db_path) if db_path is not None else DEFAULT_DB_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    return duckdb.connect(str(path))

def init_schema(conn: duckdb.DuckDBPyConnection) -> None:
    """初始化四张表（幂等建表）。

    逐条执行 DDL：
    DuckDB 一次 execute 多条语句时，可能留下未消费的结果集，
    下一次 register/execute 会报 ResourceInUseException。
    因此这里按分号拆分，逐条 execute。
    """
    for statement in SCHEMA_SQL.split(";"):
        if statement.strip():
            conn.execute(statement)


def reset_schema(conn: duckdb.DuckDBPyConnection) -> None:
    """清空并重建四张表（危险操作，仅用于初始化/重下全量数据）"""
    for table in TABLES:
        conn.execute(f"DROP TABLE IF EXISTS {table}")
    init_schema(conn)


