# 数据源备忘

## AkShare

当前版本：`1.20.70`（Windows venv）。

### 行情

函数已改名：

```python
# 旧名：ak.stock_zh_a_hist(...) 会报错
df = ak.stock_zh_a_hist_em(
    symbol="600519",
    period="daily",
    start_date="20260101",
    end_date="20261129",
    adjust="qfq",
)
```

返回列：

```text
日期、股票代码、开盘、收盘、最高、最低、成交量、成交额、振幅、涨跌幅、涨跌额、换手率
```

已验证：600519 返回 218 行（2026 年）。

### 财务数据

W1 待验证。候选接口：

- `ak.stock_financial_abstract(symbol="600519")`
- `ak.stock_financial_report_sina(stock="sh600519", symbol="资产负债表")`
- `ak.stock_financial_analysis_indicator(symbol="600519")`

## Qdrant

已用项目 `.env` 验证连通：5 个集合。

项目 collection 计划使用 `research_lens_docs`，1024 维（DashScope `text-embedding-v4`）。

## 巨潮资讯

公告/年报 PDF 下载待接入。原则：

- 只用公开公告/年报
- 记录 `doc_id / code / title / publish_date / file_path / page`
- 不把 PDF 原文提交到 git（`data/` 已忽略）
