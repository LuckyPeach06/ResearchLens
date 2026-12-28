"""DuckDB 连接与表结构定义。

四张数据表的分工：
- stock：公司静态信息（代码、名称、行业、上市日、总股本）
- price_daily：股票日线行情（不复权价格）
- index_daily：指数日线行情（如沪深300，用于回测基准对比）
- financial_report：财报原始科目（报告期口径）

另有四张运行日志 / 可观测表（均位于 logs schema）：
- logs.data_load_log：记录每次数据加载的批次、状态、行数、告警和耗时；
- logs.trace_run：记录一次 Agent 请求的执行摘要（问题、状态、耗时、错误等）；
- logs.trace_span：记录请求内节点与工具调用的链路明细（父 span、状态、耗时、摘要）；
- logs.llm_usage：记录请求内每次 LLM 调用的模型、token、耗时与费用。

指标不落物理 metric 表，由工具层根据财务和行情数据按需实时计算；
日志与 Trace 表独立放在 logs schema，不参与数据表重置。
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

-- 3. 指数日线行情表
-- 与股票行情表分开存放：指数不属于股票池，不能进入 stock / 因子计算，
-- 仅用于回测基准对比与市场收益参考。
CREATE TABLE IF NOT EXISTS index_daily (
    index_code VARCHAR NOT NULL,
    trade_date DATE NOT NULL,
    open DOUBLE,
    high DOUBLE,
    low DOUBLE,
    close DOUBLE,
    volume BIGINT,
    amount DOUBLE,
    PRIMARY KEY (index_code, trade_date)
);
COMMENT ON TABLE index_daily IS '指数日线行情表';
COMMENT ON COLUMN index_daily.index_code IS '指数代码，如 000300（沪深300）';
COMMENT ON COLUMN index_daily.trade_date IS '交易日期';
COMMENT ON COLUMN index_daily.open IS '开盘价';
COMMENT ON COLUMN index_daily.high IS '最高价';
COMMENT ON COLUMN index_daily.low IS '最低价';
COMMENT ON COLUMN index_daily.close IS '收盘价';
COMMENT ON COLUMN index_daily.volume IS '成交量（股）';
COMMENT ON COLUMN index_daily.amount IS '成交额（元）';

-- 4. 财务报表汇总表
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


# Trace 表结构独立于业务表定义：除 init_schema 会一并创建外，
# app.observe.trace 在第一次持久化 Trace 时也会调用 ensure_trace_schema，
# 让已有的主库无需重新初始化即可补建 logs.trace_run / logs.trace_span。
TRACE_SCHEMA_SQL = """
-- 1. Trace 请求运行记录表（logs schema）
-- 一次图调用对应一条 run 记录，trace_id 主键保证同一条链路可唯一定位。
CREATE SCHEMA IF NOT EXISTS logs;
CREATE TABLE IF NOT EXISTS logs.trace_run (
    trace_id VARCHAR PRIMARY KEY,                 -- 一次请求链路的唯一 ID
    thread_id VARCHAR,                            -- LangGraph 会话 ID，可为空
    question VARCHAR,                             -- 用户问题，超长会截断
    status VARCHAR NOT NULL,                      -- 执行状态：ok / error
    intent VARCHAR,                               -- 最终意图分类，未产生时为空
    verify_passed BOOLEAN,                        -- 最终校验是否通过
    retry_count INTEGER,                          -- 本轮校验重试次数
    duration_ms DOUBLE,                           -- 端到端耗时（毫秒）
    error_type VARCHAR,                           -- 执行异常类型
    error_message VARCHAR,                        -- 执行异常信息，超长会截断
    started_at TIMESTAMP NOT NULL,                -- 请求开始时间
    finished_at TIMESTAMP,                        -- 请求结束时间
    created_at TIMESTAMP DEFAULT current_timestamp -- 记录写入时间
);
COMMENT ON TABLE logs.trace_run IS 'Agent 请求 Trace 运行记录表';
COMMENT ON COLUMN logs.trace_run.trace_id IS '一次请求链路的唯一 ID';
COMMENT ON COLUMN logs.trace_run.thread_id IS 'LangGraph 会话 thread_id';
COMMENT ON COLUMN logs.trace_run.question IS '用户问题（超长截断）';
COMMENT ON COLUMN logs.trace_run.status IS '执行状态：ok / error';
COMMENT ON COLUMN logs.trace_run.intent IS '最终意图分类';
COMMENT ON COLUMN logs.trace_run.verify_passed IS '最终校验是否通过';
COMMENT ON COLUMN logs.trace_run.retry_count IS '本轮校验重试次数';
COMMENT ON COLUMN logs.trace_run.duration_ms IS '端到端耗时（毫秒）';
COMMENT ON COLUMN logs.trace_run.error_type IS '执行异常类型';
COMMENT ON COLUMN logs.trace_run.error_message IS '执行异常信息（超长截断）';
COMMENT ON COLUMN logs.trace_run.started_at IS '请求开始时间';
COMMENT ON COLUMN logs.trace_run.finished_at IS '请求结束时间';
COMMENT ON COLUMN logs.trace_run.created_at IS '记录写入时间';

-- 2. Trace span 明细表（logs schema）
-- seq 是 span 在本次请求内的顺序号，避免仅依赖时间戳排序在低精度时钟下不稳定。
CREATE TABLE IF NOT EXISTS logs.trace_span (
    span_id VARCHAR PRIMARY KEY,                  -- span 唯一 ID
    trace_id VARCHAR NOT NULL,                    -- 所属请求的 trace_id
    seq INTEGER NOT NULL,                         -- 本次请求内的顺序号，从 1 开始
    parent_span_id VARCHAR,                       -- 父 span ID，顶层节点为空
    kind VARCHAR NOT NULL,                        -- span 类型：node / tool
    name VARCHAR NOT NULL,                        -- 节点名或工具名
    status VARCHAR NOT NULL,                      -- 节点：ok / error；工具：ok / invalid_arguments / timeout / error
    started_at TIMESTAMP NOT NULL,                -- span 开始时间
    finished_at TIMESTAMP,                        -- span 结束时间
    duration_ms DOUBLE,                           -- span 耗时（毫秒）
    input_summary VARCHAR,                        -- 输入摘要（JSON 文本）
    output_summary VARCHAR,                       -- 输出摘要（JSON 文本）
    error_type VARCHAR,                           -- 异常类型
    error_message VARCHAR,                        -- 异常信息（超长截断）
    created_at TIMESTAMP DEFAULT current_timestamp -- 记录写入时间
);
COMMENT ON TABLE logs.trace_span IS 'Agent 请求 Trace span 明细表';
COMMENT ON COLUMN logs.trace_span.span_id IS 'span 唯一 ID';
COMMENT ON COLUMN logs.trace_span.trace_id IS '所属请求的 trace_id';
COMMENT ON COLUMN logs.trace_span.seq IS 'span 在本次请求内的顺序号，从 1 开始';
COMMENT ON COLUMN logs.trace_span.parent_span_id IS '父 span ID，顶层节点为空';
COMMENT ON COLUMN logs.trace_span.kind IS 'span 类型：node / tool';
COMMENT ON COLUMN logs.trace_span.name IS '节点名或工具名';
COMMENT ON COLUMN logs.trace_span.status IS '节点：ok / error；工具：ok / invalid_arguments / timeout / error';
COMMENT ON COLUMN logs.trace_span.started_at IS 'span 开始时间';
COMMENT ON COLUMN logs.trace_span.finished_at IS 'span 结束时间';
COMMENT ON COLUMN logs.trace_span.duration_ms IS 'span 耗时（毫秒）';
COMMENT ON COLUMN logs.trace_span.input_summary IS '输入摘要（JSON 文本）';
COMMENT ON COLUMN logs.trace_span.output_summary IS '输出摘要（JSON 文本）';
COMMENT ON COLUMN logs.trace_span.error_type IS '异常类型';
COMMENT ON COLUMN logs.trace_span.error_message IS '异常信息（超长截断）';
COMMENT ON COLUMN logs.trace_span.created_at IS '记录写入时间';
"""


# LLM Token / 成本明细表结构：一条 LLM 调用对应一行，与 logs.trace_run /
# logs.trace_span 通过 trace_id / span_id 关联；按请求与节点聚合计费。
# init_schema 会一并创建；已有主库在首次持久化带用量的 Trace 时也会补建。
USAGE_SCHEMA_SQL = """
-- LLM 调用用量明细表（logs schema）
-- seq 是本次请求内的调用顺序号，与 trace_span.seq 的稳定排序思路一致。
CREATE SCHEMA IF NOT EXISTS logs;
CREATE TABLE IF NOT EXISTS logs.llm_usage (
    usage_id VARCHAR PRIMARY KEY,                 -- 单次 LLM 调用唯一 ID
    trace_id VARCHAR NOT NULL,                    -- 所属请求的 trace_id
    seq INTEGER NOT NULL,                         -- 本次请求内第几次 LLM 调用，从 1 开始
    span_id VARCHAR,                              -- 当前节点 span ID，可为空
    node VARCHAR,                                 -- 当前节点名，可为空
    model VARCHAR NOT NULL,                       -- 实际模型名
    prompt_tokens BIGINT NOT NULL,                -- 输入 token 数
    completion_tokens BIGINT NOT NULL,            -- 输出 token 数
    total_tokens BIGINT NOT NULL,                 -- 总 token 数
    cost DOUBLE NOT NULL,                         -- 本次调用费用（元）
    latency_ms DOUBLE,                            -- LLM 调用耗时（毫秒）
    created_at TIMESTAMP DEFAULT current_timestamp -- 记录写入时间
);
COMMENT ON TABLE logs.llm_usage IS 'LLM 调用 Token 与费用明细表';
COMMENT ON COLUMN logs.llm_usage.usage_id IS '单次 LLM 调用唯一 ID';
COMMENT ON COLUMN logs.llm_usage.trace_id IS '所属请求的 trace_id';
COMMENT ON COLUMN logs.llm_usage.seq IS '本次请求内第几次 LLM 调用，从 1 开始';
COMMENT ON COLUMN logs.llm_usage.span_id IS '当前节点 span ID，可为空';
COMMENT ON COLUMN logs.llm_usage.node IS '当前节点名，可为空';
COMMENT ON COLUMN logs.llm_usage.model IS '实际模型名';
COMMENT ON COLUMN logs.llm_usage.prompt_tokens IS '输入 token 数';
COMMENT ON COLUMN logs.llm_usage.completion_tokens IS '输出 token 数';
COMMENT ON COLUMN logs.llm_usage.total_tokens IS '总 token 数';
COMMENT ON COLUMN logs.llm_usage.cost IS '本次调用费用（元）';
COMMENT ON COLUMN logs.llm_usage.latency_ms IS 'LLM 调用耗时（毫秒）';
COMMENT ON COLUMN logs.llm_usage.created_at IS '记录写入时间';
"""

# reset_schema 只清理四张业务数据表（含指数行情表）；
# logs.data_load_log / logs.trace_run / logs.trace_span / logs.llm_usage 不在
# 此列，历史日志、Trace 与用量记录会保留。
TABLES = ("financial_report", "index_daily", "price_daily", "stock")

def connect(db_path: str | Path | None = None) -> duckdb.DuckDBPyConnection:
    """连接 DuckDB；默认使用 data/research_lens.duckdb"""
    path = Path(db_path) if db_path is not None else DEFAULT_DB_PATH
    # 写库/初始化时才自动创建目录；只读查询走 resolve_db_path 不创建空库。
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
        # 只读工具不允许隐式创建空库，文件缺失直接转成业务异常。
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
        # 查询异常也必须关闭连接，避免 DuckDB 文件句柄泄漏。
        conn.close()

def _execute_ddl_script(conn: duckdb.DuckDBPyConnection, script: str) -> None:
    """逐条执行一段 DDL 脚本（按分号拆分，幂等）。

    参数
    ----
    conn:
        DuckDB 连接。
    script:
        由多条 SQL 语句组成的建表/注释脚本。

    说明
    ----
    DuckDB 一次 execute 多条语句时，可能留下未消费的结果集，
    下一次 register/execute 会报 ResourceInUseException。
    因此这里按分号拆分，逐条 execute。
    """
    # 按分号拆分并逐条执行，避免多语句一次执行留下未消费结果集。
    for statement in script.split(";"):
        if statement.strip():
            conn.execute(statement)


def ensure_trace_schema(conn: duckdb.DuckDBPyConnection) -> None:
    """确保 Trace 表 logs.trace_run / logs.trace_span 存在（幂等）。

    参数
    ----
    conn:
        DuckDB 连接；可以是已初始化的主库，也可以是只有业务表的旧库。

    说明
    ----
    只补建日志与 Trace 所需的 schema/表，不触碰 stock / price_daily /
    financial_report 等业务表；给已有的 data/research_lens.duckdb 升级
    时可直接调用，无需重新初始化数据。
    """
    _execute_ddl_script(conn, TRACE_SCHEMA_SQL)


def ensure_usage_schema(conn: duckdb.DuckDBPyConnection) -> None:
    """确保 LLM 用量表 logs.llm_usage 存在（幂等）。

    参数
    ----
    conn:
        DuckDB 连接；可以是已初始化的主库，也可以是只有 Trace 表的旧库。

    说明
    ----
    只补建 LLM 用量表，不触碰业务表与其他日志表；给已有的
    data/research_lens.duckdb 升级时可直接调用。
    """
    _execute_ddl_script(conn, USAGE_SCHEMA_SQL)


def init_schema(conn: duckdb.DuckDBPyConnection) -> None:
    """初始化四张业务数据表、加载日志表、Trace 表与 LLM 用量表（幂等建表）。

    创建内容：
    - main schema 下的 stock / price_daily / index_daily / financial_report；
    - logs schema 下的 data_load_log / trace_run / trace_span / llm_usage。

    逐条执行 DDL：见 ``_execute_ddl_script``。
    """
    _execute_ddl_script(conn, SCHEMA_SQL)
    ensure_trace_schema(conn)
    ensure_usage_schema(conn)


def reset_schema(conn: duckdb.DuckDBPyConnection) -> None:
    """清空并重建四张业务数据表（危险操作，仅用于初始化/重下全量数据）。

    只删除 TABLES 中的四张业务数据表；
    logs.data_load_log / logs.trace_run / logs.trace_span / logs.llm_usage
    不在 TABLES 中，历史加载日志、Trace 与用量记录会保留。
    """
    # 只清理业务表，logs 下的加载日志、Trace 与用量记录继续保留。
    for table in TABLES:
        conn.execute(f"DROP TABLE IF EXISTS {table}")
    init_schema(conn)


