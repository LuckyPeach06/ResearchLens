# 架构

```text
UI / FastAPI docs
      │
      ▼
FastAPI（SSE 流式）+ 缓存 / 限流 / 超时重试
      │
      ▼
LangGraph
  router → planner → retrieve → act → verify → compose
                 ↑          │
                 └─ retry ──┘（最多 2 次）
      │
      ├── 工具层：财务指标 / 筛选 / 公告检索 / 因子回测 / Excel 导出
      │
      └── 数据层：
          DuckDB（行情、财务三表、指标）
          Qdrant（财报/公告 chunks）
          BM25（稀疏检索）
      │
      ▼
评测与可观测：金标集 / LLM Judge / Trace / Token / P95
```

## 节点职责

| 节点 | 职责 | 失败处理 |
|---|---|---|
| router | 意图分类：事实 / 对比 / 分析 / 筛选 / 回测 | 默认 analyze |
| planner | 拆解任务，选择工具 | 只用检索 |
| retrieve | BM25 + 向量 + RRF + Rerank | 返回空则提示 |
| act | 执行工具，参数校验、超时、审计 | 记录错误并降级 |
| verify | 数字回查、引用校验 | 不通过则 retry |
| compose | 生成带引用的答案，流式输出 | —— |

## 数据模型（DuckDB）

- `stock(code, name, industry, list_date, total_shares)`
- `price_daily(code, trade_date, open, high, low, close, volume, amount)`
- `financial_report(code, period, revenue, net_profit, total_assets, total_liabilities, equity, minority_interest, operating_cash_flow, gross_profit, total_shares, income_missing, balance_missing)`
- `metric(code, period, pe, pb, roe, gross_margin, revenue_yoy, profit_yoy)`
- `logs.data_load_log(...)` — 数据加载运行日志；字段、状态、重试机制见 [data-load-log.md](data-load-log.md)

## 工具接口

```python
get_financials(code: str, periods: int = 4) -> dict
calc_metrics(code: str, metrics: list[str], period: str) -> dict
screen_stocks(filters: list[dict], limit: int = 20) -> list[dict]
search_disclosures(query: str, code: str | None, year: int | None, top_k: int = 5) -> list[dict]
run_factor_backtest(factor: str, start: str, end: str, top_n: int = 10) -> dict
export_excel(data: dict, filename: str) -> str
```
