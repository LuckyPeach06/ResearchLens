# 工具层说明

工具层位于 `app/tools/`，负责把本地 DuckDB 查询、公告混合检索和 Excel 导出
能力封装成**参数确定、异常统一、可审计**的工具函数，供 LangGraph 节点、脚本
和可选的 MCP 适配层调用。

工具层的设计原则：

1. 数字来自确定性计算或数据库查询，不依赖 LLM 记忆；
2. 每个工具先校验参数，再访问数据库/文件系统/外部服务；
3. 参数问题抛 `ValueError`，运行期问题抛 `RuntimeError`；
4. 所有对外工具都套用统一守卫 `tool_guard`，自动获得参数绑定校验、超时兜底、
   异常归一和审计日志；
5. 核心工具不依赖 MCP，也不需要启动服务即可在进程内直接调用。

## 1. 工具总览

| 工具 | 文件 | 作用 | 主要依赖 | 超时 |
|---|---|---|---|---|
| `get_financials` | `app/tools/financials.py` | 查询单只股票最近 N 期财务原始科目 | 本地 DuckDB | 10 秒 |
| `calc_metrics` | `app/tools/metrics.py` | 计算单只股票单期六项财务/估值指标 | 本地 DuckDB | 10 秒 |
| `calc_metrics_series` | `app/tools/metrics.py` | 计算单只股票多个报告期的指标序列与趋势摘要（变化/均值/高低点/CAGR） | 本地 DuckDB | 30 秒 |
| `screen_stocks` | `app/tools/screener.py` | 按财务/估值条件筛选股票 | 本地 DuckDB | 10 秒 |
| `calc_factors` / `calc_factor_panel` | `app/tools/factors.py` | 计算单股票 / 横截面动量、价值、质量因子 | 本地 DuckDB | 10 秒 |
| `run_factor_backtest` | `app/tools/backtest.py` | 月度调仓因子回测，输出净值曲线与调仓记录 | 本地 DuckDB | 30 秒 |
| `search_disclosures` | `app/tools/disclosures.py` | 检索带页码的公告/年报片段 | Qdrant、BM25、DashScope Embedding/Rerank | 90 秒 |
| `export_excel` | `app/tools/export.py` | 把筛选/财务/指标结果导出为 `.xlsx` | openpyxl、本地文件系统 | 30 秒 |

统一约定：

- 所有工具返回 Python 原生类型（`dict` / `list` / `str` / `int` / `float` /
  `bool` / `None`），结果可直接 `json.dumps`；
- 数据库查询工具只读，不写 DuckDB；`export_excel` 只写导出文件，不改数据库；
- `db_path` 参数仅供测试或显式指定本地数据文件使用，不通过 MCP 暴露给外部
  客户端；`export_excel` 的 `output_dir` 同理；
- 外部依赖缺失或服务不可用时，配置/连接问题统一包装成 `RuntimeError`。

## 2. 统一工具守卫 `app/tools/guard.py`

所有对外工具函数都通过 `@tool_guard(timeout_seconds=...)` 包装，横切逻辑集中在
`app/tools/guard.py`，业务参数规则仍留在各工具内部。

### 2.1 参数绑定校验

调用工具时，缺参、位置参数个数不对或传入未知关键字参数，原本由 Python 抛出
`TypeError`。守卫在工具执行前用 `inspect.signature().bind()` 捕获并统一转换为
`ValueError`：

```text
工具参数不合法（tool=get_financials）：missing a required argument: 'code'
```

业务参数校验继续复用 `app/common/validation.py`，例如股票代码必须是 6 位 ASCII
数字字符串、日期格式、正整数范围校验等。

### 2.2 超时兜底

工具在后台 daemon 线程中执行，调用方通过 `threading.Event.wait(timeout)` 等待
结果；超时抛出 `ToolTimeoutError`：

- `ToolTimeoutError` 继承 `RuntimeError`，因此 MCP 适配层现有的
  `RuntimeError -> ToolError` 转换和未来 Agent 异常处理都无需单独识别；
- 异常对象保留 `tool_name` 和 `timeout_seconds` 属性；
- Python 无法强制终止线程，超时的语义是“调用方不再等待并立即收到超时异常”，
  后台线程会自行结束；
- 当前查询类工具都是只读的，这一限制可以接受；`export_excel` 通过临时文件 +
  `os.replace` 原子写入降低超时或失败时留下半成品的风险。

### 2.3 异常归一

| 工具内部异常 | 守卫处理 | 审计状态 |
|---|---|---|
| `ValueError` | 原样向上抛出，表示调用方参数或数据不合法 | `invalid_arguments` |
| `RuntimeError` | 原样向上抛出，表示数据库、外部服务或 IO 失败 | `error` |
| `ToolTimeoutError` | 原样向上抛出 | `timeout` |
| 其他未预期异常 | 包装为 `RuntimeError`，通过 `raise ... from exc` 保留原始异常链 | `error` |

### 2.4 审计日志

每次工具调用都向标准库 logger `researchlens.tool_audit` 写入一行 JSON：

```json
{
  "timestamp": "2026-12-19T02:21:25.758306+00:00",
  "tool": "get_financials",
  "status": "ok",
  "duration_ms": 36.041,
  "timeout_seconds": 10.0,
  "arguments": {"code": "601088", "periods": 1},
  "error_type": null,
  "error_message": null
}
```

字段与约定：

| 字段 | 说明 |
|---|---|
| `timestamp` | 调用完成时的 UTC ISO 8601 时间 |
| `tool` | 工具函数名 |
| `status` | `ok` / `invalid_arguments` / `timeout` / `error` |
| `duration_ms` | 本次调用耗时（毫秒，保留 3 位小数） |
| `timeout_seconds` | 本次调用使用的超时上限 |
| `arguments` | 脱敏、截断后的参数摘要，排除 `db_path` |
| `error_type` / `error_message` | 失败时的异常类型与截断后的错误信息 |

参数脱敏与容错：

- `db_path` 不写入审计日志，避免暴露本机目录结构；
- 字符串最长保留 200 个字符，超长部分以 `...` 结尾；
- 列表/字典最多保留 20 项、最多递归 3 层，其他对象转成截断后的 `repr`；
- 审计日志写入失败会被忽略，不影响工具返回值。

> 审计日志始终通过 Python `logging` 输出，调用方可在应用启动时配置 `FileHandler`
> 落盘。在此之外，当工具调用处于 Trace 会话（`build_graph(trace_enabled=True)` 或
> `trace_session()`）中时，守卫还会通过 `record_tool_span` 向主库
> `logs.trace_span` 写入一条 `kind=tool` 的链路记录（含 `trace_id`、父节点 span、
> 工具名、状态、耗时、脱敏参数与异常信息），并复用上面的状态口径。Trace 记录与
> 日志写入一样属于旁路能力，失败会被忽略，不影响工具返回值。Trace 表结构、开启
> 方式与查询命令见 [observability.md](observability.md)。

## 3. 工具明细

### 3.1 `get_financials`

```python
get_financials(
    code: str,
    periods: int = 4,
    *,
    db_path: str | Path | None = None,
) -> dict
```

- `code`：6 位股票代码字符串，允许首尾空白；
- `periods`：返回最近多少期，默认 4，必须是 `1 ~ MAX_PERIODS` 的正整数，
  `MAX_PERIODS = 40`；
- 返回：

```json
{
  "code": "601088",
  "company_name": "中国神华",
  "periods": [
    {
      "period": "2025-12-31",
      "revenue": 294916000000.0,
      "net_profit": 52849000000.0,
      "total_assets": null,
      "total_liabilities": null,
      "equity": null,
      "minority_interest": null,
      "operating_cash_flow": null,
      "gross_profit": null,
      "total_shares": null,
      "income_missing": false,
      "balance_missing": false
    }
  ]
}
```

口径与行为：

- 只查询 `financial_report` 和 `stock`，报告期按 `DESC` 排序，最新一期在最前；
- 利润表与现金流量表字段是年初至今（YTD）累计值，本工具不做单季还原；
- 金额字段缺失返回 `None`，不补 0；
- `income_missing` / `balance_missing` 为 `True` 表示对应报表在数据源中缺失；
- 股票不存在或没有财务数据时返回 `periods: []`，不抛异常；
- 股票代码或 `periods` 非法抛 `ValueError`；数据库不存在或缺表抛 `RuntimeError`。

### 3.2 `calc_metrics`

```python
calc_metrics(
    code: str,
    metrics: list[str],
    period: str,
    *,
    db_path: str | Path | None = None,
) -> dict
```

支持的指标（`SUPPORTED_METRICS`）：

| 指标 | 公式/口径 |
|---|---|
| `gross_margin` | `gross_profit / revenue` |
| `roe` | `net_profit / equity`（同报告期 YTD，不年化） |
| `revenue_yoy` | `(本期营收 - 上年同期营收) / 上年同期营收` |
| `profit_yoy` | `(本期净利润 - 上年同期净利润) / 上年同期净利润` |
| `pe` | `price * total_shares / net_profit_ttm`，股价取报告期末及之前最近交易日不复权收盘价 |
| `pb` | `price * total_shares / equity` |

说明：

- `period` 支持 `YYYY-MM-DD` 和 `YYYYMMDD`，返回统一为 `YYYY-MM-DD`；
- 比率类指标返回小数（`0.35` 表示 `35%`），不返回百分数；
- 非年报期间计算 PE 时，TTM 净利润 =
  `current_ytd + prior_annual - prior_ytd`；
- 分母非法（为 0 或负数）、输入缺失、`income_missing` / `balance_missing`
  阻断对应指标时，`value` 为 `None`，`reason` 说明原因；
- 返回结构：

```json
{
  "code": "601088",
  "company_name": "中国神华",
  "period": "2025-12-31",
  "metrics": {
    "gross_margin": {
      "value": 0.35,
      "formula": "gross_profit / revenue",
      "inputs": {
        "gross_profit": {
          "value": 103451000000.0,
          "source": "financial_report.gross_profit",
          "period": "2025-12-31"
        }
      },
      "reason": null
    }
  }
}
```

每个指标的 `inputs` 标注来源表、字段和报告期/交易日，便于数字回查和引用。

### 3.2.1 `calc_metrics_series`

```python
calc_metrics_series(
    code: str,
    metrics: list[str],
    periods: list[str] | None = None,
    *,
    db_path: str | Path | None = None,
) -> dict
```

- 复用 `calc_metrics` 的指标公式，按报告期升序计算多期序列；`periods=None` 时自动取该股票财务表已有年报期（最多 12 期）；
- 返回每个指标的 `points`（`period/value/status/reason`，缺失期 `status="missing"`、`value=None`、不补 0）、`start / end / change / direction / avg / high / low / CAGR / CAGR_reason / missing_periods / issues`；
- `CAGR` 仅对 `roe / gross_margin / pe / pb` 等水平类指标且首尾值均大于 0 时计算；同比类指标不计算 CAGR 并在 `CAGR_reason` 说明；
- 不返回 `inputs` 深层明细；`tool_guard` 超时 30 秒；参数、缺库、缺表异常规则与 `calc_metrics` 一致。

### 3.3 `screen_stocks`

```python
screen_stocks(
    filters: list[dict],
    limit: int = 20,
    *,
    period: str | None = None,
    db_path: str | Path | None = None,
) -> list[dict]
```

筛选条件格式：

```python
[
    {"metric": "roe", "op": ">=", "value": 0.10},
    {"metric": "pe", "op": "<=", "value": 20},
]
```

- 支持的指标：`roe`、`gross_margin`、`revenue_yoy`、`profit_yoy`、`pe`、`pb`；
- 支持的比较符：`>`、`>=`、`<`、`<=`、`==`、`!=`；
- 多个条件之间是 AND 关系；
- `limit` 默认 20，范围 `1 ~ MAX_LIMIT`，`MAX_LIMIT = 100`；
- `period` 为空时使用 `financial_report` 中最新的报告期，传入历史报告期可做
  历史横截面筛选；
- 指标通过一条 SQL CTE 从 `financial_report / price_daily / stock` 实时计算，
  不维护物理指标表；指标名和比较符走白名单，值和 LIMIT 参数化；
- 指标为 `NULL` 的股票不会通过对应条件；
- 返回按 `code` 升序排列，每项结构：

```json
{
  "code": "601088",
  "company_name": "中国神华",
  "industry": "煤炭",
  "period": "2026-09-30",
  "metrics": {
    "roe": 0.1032,
    "gross_margin": 0.3508,
    "revenue_yoy": -0.1321,
    "profit_yoy": -0.053,
    "pe": 15.2263,
    "pb": 1.5716
  }
}
```

### 3.4 `search_disclosures`

```python
search_disclosures(
    query: str,
    code: str | None = None,
    year: int | None = None,
    top_k: int = 5,
) -> list[dict]
```

- `query`：非空检索问题/关键词；
- `code`：可选 6 位股票代码，允许首尾空白；
- `year`：可选年报年份，正整数；
- `top_k`：最终返回片段数，默认 5，范围 `1 ~ MAX_TOP_K`，`MAX_TOP_K = 20`；
- 内部调用 `app.rag.reranker.rerank_retrieve()`，完成 dense + BM25 + RRF +
  Rerank；候选数 `candidate_k = max(DEFAULT_CANDIDATE_K, top_k)`，
  `DEFAULT_CANDIDATE_K = 20`；
- `code` / `year` 在召回层下推（dense 使用 Qdrant filter，BM25 在排序前过滤），
  工具层不做检索后过滤或 Chunk Header 解析；
- 返回按最终重排分数排序的片段列表，每条字段：

```json
{
  "doc_id": "1225064293",
  "code": "601088",
  "company_name": "中国神华",
  "report_year": 2025,
  "page": 19,
  "section": "第四节 管理层讨论与分析",
  "section_index": 4,
  "chunk_index": 12,
  "text": "公告原文片段……",
  "score": 0.871,
  "rrf_score": 0.031
}
```

- `score` 是 Rerank 最终分数，`rrf_score` 是混合检索 RRF 分数；
- 不返回 `index_text`、`dense_rank`、`bm25_rank` 等内部调试字段；
- 无候选或过滤后无结果时返回 `[]`；
- 当前语料只有 2025 年报，传入其他年份会返回空列表；需要配置 DashScope
  Embedding/Rerank 与 Qdrant，配置缺失或服务失败抛 `RuntimeError`。

### 3.5 `export_excel`

```python
export_excel(
    data: list[dict] | dict,
    filename: str,
    *,
    output_dir: str | Path | None = None,
) -> str
```

支持的输入结构：

| 输入来源 | 输入类型 | Sheet 名 |
|---|---|---|
| `screen_stocks` | `list[dict]` | 股票筛选 |
| `get_financials` | `dict`（含 `periods`） | 财务数据 |
| `calc_metrics` | `dict`（含 `period` 和 `metrics`） | 财务指标 |

列名与字段：

- **股票筛选**：股票代码、公司名称、行业、报告期、ROE、毛利率、营收同比、
  净利润同比、PE、PB；
- **财务数据**：股票代码、公司名称、报告期、营业收入、归母净利润、总资产、
  总负债、归母权益、少数股东权益、经营活动现金流净额、毛利润、期末总股本、
  利润表缺失、资产负债表缺失；
- **财务指标**：股票代码、公司名称、报告期、指标、指标值、计算公式、原因。

文件与行为：

- 文件格式为 `.xlsx`（Office Open XML），由 `openpyxl` 读写；
- `filename` 必须是纯文件名并以 `.xlsx` 结尾，拒绝路径分隔符、`..` 和 Windows
  非法字符；
- `output_dir` 默认是项目根目录 `result/`（已在 `.gitignore` 忽略）；
- 表头加粗、冻结首行、开启自动筛选、按内容估算列宽；
- 筛选结果中的比率列显示为百分比、金额列显示千分位，但单元格实际数值不四舍五入；
- `None` 保持空单元格，不补 0；
- 空筛选列表、空 `periods`、空 `metrics` 会导出仅表头的合法工作簿；
- 先写同目录临时文件，再用 `os.replace` 原子替换目标文件；失败时清理临时文件
  并将 IO 错误包装为 `RuntimeError`；
- 返回导出文件的绝对路径字符串。

### 3.6 `calc_factors` / `calc_factor_panel`（因子计算）

`app/tools/factors.py` 基于 `price_daily`、`financial_report`、`stock` 实时计算三类风格因子（数值越大越符合该风格，便于后续排序选股）：

| 因子 | 定义 | 方向 |
|---|---|---|
| `momentum`（动量） | `latest_close / base_close - 1`：`as_of` 最近交易日收盘价相对前第 60 个交易日收盘价的涨幅 | 越大动量越强 |
| `value`（价值） | `(ttm_net_profit / market_cap + equity / market_cap) / 2`：盈利收益率 E/P 与账面市值比 B/P 的平均 | 越大越便宜 |
| `quality`（质量） | `ttm_net_profit / equity`：TTM ROE | 越大质量越高 |

数据对齐与口径：

- `as_of` 支持 `YYYY-MM-DD` / `YYYYMMDD`，不传时使用 `price_daily` 最新交易日；
- 行情取 `as_of` 及之前最近一个交易日收盘价；动量需要该股票最近 61 条有效收盘价；
- 财报取 `period <= as_of - report_lag_days` 的最新一期（`report_lag_days` 默认 0，用于回测近似披露滞后）；
- TTM 归母净利润口径与 `calc_metrics` 的 PE 保持一致：年报期取当期 `net_profit`，非年报期取 `本期 + 上年年报 - 上年同期`；
- 总市值 = `as_of` 收盘价 × 最新报告期 `total_shares`；
- 缺失数据（行情不足、缺财报、`income_missing`/`balance_missing`、总股本/权益非正、TTM 净利润非正等）返回 `value=None` 并在 `reason` 说明原因，不补 0、不丢弃股票条目；
- 只读 DuckDB，不落物理因子表；返回结构包含 `code / company_name / industry / as_of / trade_date / report_period / report_lag_days / factors`，每个因子包含 `value / formula / inputs / reason`。

接口：

```python
calc_factors(code, as_of=None, factors=None, *, report_lag_days=0, db_path=None) -> dict
calc_factor_panel(as_of=None, factors=None, codes=None, *, report_lag_days=0, db_path=None) -> dict
```

`calc_factor_panel` 不传 `codes` 时取 `stock` 表全部代码按 `code` 升序；传入时去重保序，不存在的代码保留空因子条目；返回 `{"as_of", "trade_date", "factors", "report_lag_days", "items"}`，所有股票共用同一基准日。

边界：当前数据没有公告披露日期，`report_lag_days` 只是近似；因子与回测工具已接入 Agent planner/act，支持聊天中的因子查询与回测问答，回测口径与绩效指标见 3.7。

### 3.7 `run_factor_backtest`（简单向量化因子回测与绩效指标）

`app/tools/backtest.py` 基于 `stock`、`price_daily`、`index_daily` 与 `calc_factor_panel` 按月度调仓做多因子回测，输出净值曲线、调仓记录、策略绩效指标以及沪深300基准对比。

接口：

```python
run_factor_backtest(
    factor="momentum",
    top_n=3,
    start_date=None,
    end_date=None,
    *,
    codes=None,
    transaction_cost=0.001,
    report_lag_days=90,
    benchmark_index="000300",
    risk_free_rate=0.0,
    db_path=None,
) -> dict
```

回测口径与假设：

| 项目 | 规则 |
|---|---|
| 因子与方向 | `factor` 取 `momentum / value / quality`，均按数值越大越优先入选 |
| 持仓数量 | 最多持有前 `top_n` 只有效候选，等权分配（权重 `1 / k`）；候选不足时按实际数量等权 |
| 调仓频率 | 月度：区间内每个自然月的第一个交易日调仓；起点在月中时区间首日作为首次调仓日 |
| 成交时点 | 调仓日收盘价成交；因子使用调仓日及之前的数据计算（简单回测理想化假设） |
| 交易成本 | `换手率 = Σ\|目标权重 - 当前权重\|`；`成本 = 换手率 × transaction_cost`；初始建仓换手 1.0，全部换仓换手 2.0 |
| 持仓收益 | 调仓后至下一调仓日按买入持有计算，权重随涨跌自然漂移（不是每日等权再平衡） |
| 停牌/缺失 | 收盘价按交易日向前填充；停牌日收益为 0；调仓日没有有效正收盘价的候选跳过 |
| 空仓处理 | 没有有效候选的调仓日当期空仓（现金收益按 0），记录到 `warnings` |
| 财报滞后 | `report_lag_days` 默认 90 天，透传给 `calc_factor_panel`，近似模拟财报披露滞后 |
| 初始净值 | 初始资金 `1.0`；有持仓时首日净值先扣除初始建仓成本（`1 - 初始换手率 × 成本率`） |
| 基准指数 | `benchmark_index` 默认 `"000300"`（沪深300），传 `None` 关闭基准对比 |
| 无风险利率 | `risk_free_rate` 默认 `0.0`（年化），按 `risk_free_rate / 252` 折算到每日 |

绩效指标公式（策略与基准使用同一套函数、同一个 `risk_free_rate`）：

设交易日数 `N = len(nav_curve)`，日收益率序列为：

```text
r_1 = nav_1 / initial_nav - 1
r_t = nav_t / nav_{t-1} - 1
```

| 指标 | 字段 | 公式 | 说明 |
|---|---|---|---|
| 总收益率 | `total_return` | `final_nav / initial_nav - 1` | 期末相对初始资金的涨幅 |
| 年化收益率 | `annualized_return` | `(final_nav / initial_nav) ** (252 / N) - 1` | 按 252 个交易日复利年化；增长率非正时为 `None` |
| 年化波动率 | `annualized_volatility` | `std(r, ddof=1) * sqrt(252)` | 日收益率样本标准差年化 |
| 最大回撤 | `max_drawdown` | `max((peak - nav) / peak)` | 正数幅度；峰值从 `initial_nav` 开始，首日建仓成本也计入回撤 |
| Sharpe 比率 | `sharpe_ratio` | `(mean(r) - risk_free_rate / 252) / std(r) * sqrt(252)` | 日波动率为 0 时返回 `None`，不产生 Inf/NaN |

基准对比口径：

- 从 `index_daily` 读取 `benchmark_index` 收盘价，按回测交易日历对齐；
- 基准净值以回测首日指数收盘价为基准归一化：`benchmark_nav_t = close_t / close_first_day`，首日为 `1.0`；
- 区间内缺失的指数交易日按前值填充并在 `warnings` 中提示；回测起始日及之前没有可用指数行情 → `RuntimeError`；
- 基准同样输出 `nav_curve` 与 `metrics`，不扣交易成本；
- `excess_return = 策略 metrics.total_return - 基准 metrics.total_return`。

日期与股票池：

- `start_date` / `end_date` 支持 `YYYY-MM-DD` 与 `YYYYMMDD`，不传时覆盖 `price_daily` 全部交易日；非交易日自动回退到区间内首尾交易日；
- `codes` 不传时取 `stock` 表全部代码按 `code` 升序；显式传入时校验 6 位代码并去重保序；
- `benchmark_index` 为 6 位指数代码或 `None`；`risk_free_rate` 为非负有限数值；
- 区间内没有交易日或只有 1 个交易日、股票池为空 → `ValueError`；参数非法 → `ValueError`；数据库/查询失败、基准指数缺少可用行情 → `RuntimeError`。

返回结构（全部可 JSON 序列化）：

```json
{
  "factor": "momentum",
  "top_n": 3,
  "rebalance_frequency": "monthly",
  "transaction_cost": 0.001,
  "report_lag_days": 90,
  "start_date": "2023-01-03",
  "end_date": "2026-12-11",
  "initial_nav": 1.0,
  "final_nav": 1.253,
  "codes": ["000858", "..."],
  "nav_curve": [
    {"date": "2023-01-03", "nav": 1.0, "daily_return": 0.0}
  ],
  "rebalances": [
    {
      "date": "2023-05-04",
      "selected": [
        {"code": "688981", "company_name": "中芯国际", "factor_value": 0.12, "weight": 0.3333}
      ],
      "turnover": 1.0,
      "cost": 0.001,
      "nav": 0.999
    }
  ],
  "warnings": ["2023-01-03 无有效 momentum 因子候选，当期空仓"],
  "risk_free_rate": 0.0,
  "metrics": {
    "trading_days": 955,
    "total_return": 0.253,
    "annualized_return": 0.0613,
    "annualized_volatility": 0.254,
    "max_drawdown": 0.2757,
    "sharpe_ratio": 0.3596
  },
  "benchmark": {
    "index_code": "000300",
    "index_name": "沪深300",
    "initial_nav": 1.0,
    "final_nav": 1.0262,
    "nav_curve": [
      {"date": "2023-01-03", "nav": 1.0, "daily_return": 0.0}
    ],
    "metrics": {
      "trading_days": 955,
      "total_return": 0.0262,
      "annualized_return": 0.0068,
      "annualized_volatility": 0.1742,
      "max_drawdown": 0.248,
      "sharpe_ratio": 0.126
    }
  },
  "excess_return": 0.2268
}
```

实现要点：

- 一次性读取区间内 `price_daily` 构建 `交易日 × 股票` 收盘价矩阵，前向填充后计算日收益率矩阵；
- 预先按调仓日调用 `calc_factor_panel` 得到选股结果，再按交易日推进：先按持仓权重计算组合收益并漂移权重，遇调仓日按换手率扣成本并切换目标权重；
- 策略与基准共用 `_calc_performance_metrics`；基准净值从 `index_daily` 读取并按首日归一化到 `1.0`；
- 全流程只读 DuckDB，不落物理回测结果表；
- 当前绩效指标计算与基准对比均为基础口径，不包含分红再投资、无风险利率曲线或信息比率、Alpha/Beta 等扩展指标。

## 4. 测试与验证

工具层测试全部不联网、不读取真实 DuckDB：

| 测试文件 | 覆盖范围 |
|---|---|
| `tests/tools/test_tool_financials.py` | 财务查询结构、期数、缺失值、非法参数、数据库异常 |
| `tests/tools/test_metrics.py` | 六项指标公式、TTM、缺失/分母异常、输入追溯 |
| `tests/tools/test_screener.py` | SQL 口径、白名单、筛选边界、历史报告期、参数校验 |
| `tests/tools/test_factors.py` | 动量/价值/质量口径、TTM、report_lag_days、缺失处理、面板、只读与异常 |
| `tests/tools/test_backtest.py` | 月度调仓、因子排序选股、买入持有漂移、停牌填充、换手与成本、空仓告警、绩效指标公式、沪深300基准对比、日期范围、参数校验与只读 |
| `tests/tools/test_search_disclosures.py` | 结果格式化、过滤参数透传、空结果、异常传播 |
| `tests/tools/test_guard.py` | 参数绑定、超时、异常归一、审计脱敏与容错 |
| `tests/tools/test_tools.py` | 四工具统一契约、跨工具口径一致、JSON 序列化、审计 |
| `tests/tools/test_export.py` | 三种导出结构、Excel 格式、文件名/数据校验、原子写入 |

测试约定：

- 数据库测试使用 `tmp_path` 临时 DuckDB，并用 `init_schema` 建表；
- `search_disclosures` 测试通过 monkeypatch 替换 `_rerank_retrieve`，不访问
  DashScope/Qdrant；
- `export_excel` 测试使用 `tmp_path` 和内存构造结果，通过 `openpyxl` 重新打开
  验证文件。

常用命令：

```bash
python -m pytest tests/tools -q
python -m pytest -q
```

测试目录按模块分组：`tests/common`、`tests/data`、`tests/rag`、`tests/tools`、
`tests/agent`、`tests/eval`、`tests/adapters`；跨节点离线端到端与多轮对话测试位于
`tests/test_graph_e2e.py`、`tests/test_demo_chat.py`，冒烟测试位于 `tests/test_smoke.py`。

## 5. 与 MCP、LangGraph 的关系

- **LangGraph 节点 / 脚本**：直接导入 `app/tools/*.py` 中的函数在进程内调用，
  不需要启动 MCP Server；
- **MCP 适配层**：可选适配层，当前只注册了 `get_financials` 和 `calc_metrics`；
  `screen_stocks`、`search_disclosures`、`export_excel` 已在工具层实现但尚未注册，
  注册方式与注意事项见 [mcp.md](mcp.md)；
- **因子回测**：因子计算工具 `calc_factors` / `calc_factor_panel` 与回测工具 `run_factor_backtest`（含收益/回撤/Sharpe 与沪深300基准对比）均已实现，并已接入 Agent planner/act（回测问题跳过公告检索，compose 读取精简摘要）；MCP 适配层暂未注册新工具；
- 工具层的 `ValueError` / `RuntimeError` 在 MCP 适配层会转换为 `ToolError`，
  让客户端/模型看到可读错误信息。
