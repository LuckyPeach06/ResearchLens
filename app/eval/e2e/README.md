# 端到端评测金标集

`gold_set.json` 是 ResearchLens 端到端问答评测的 20 题金标集，供后续评测 runner、
LLM Judge、指标汇总与评测报告统一消费。

## 1. 覆盖矩阵

共 20 题，四类各 5 题：

| 类别 | 题数 | 数据范围 | 说明 |
|---|---:|---|---|
| 诊股 | 5 | 中国神华、隆基绿能、宁德时代、长江电力、中芯国际 | 基于 2025-12-31 财务指标做盈利能力、成长性与估值分析；隆基绿能覆盖亏损公司边界 |
| 选股 | 5 | 本地 DuckDB 9 家公司 | 显式 2025 年口径，覆盖 ROE、毛利率、营收同比、净利润同比、PE、PB 单/双条件筛选 |
| 公告 | 5 | 5 家 2025 年年报语料公司 | 中国神华、贵州茅台、宁德时代、长江电力、中芯国际各 1 个年报事实题，要求引用页码可定位 |
| 对比 | 5 | 单公司指标对比 3 + 跨公司对比 2 | 前 3 题当前链路可作答；后 2 题标注 `known_gap=true`，用于暴露多公司对比尚未实现 |

本地 DuckDB 当前覆盖的 9 家公司：
`000858 五粮液`、`300750 宁德时代`、`600519 贵州茅台`、`600887 伊利股份`、
`600900 长江电力`、`601012 隆基绿能`、`601088 中国神华`、`601899 紫金矿业`、
`688981 中芯国际`。

年报 chunk 语料覆盖 5 家公司 2025 年报：中国神华（doc_id `1225064293`）、
贵州茅台（`1225114741`）、宁德时代（`1225002214`）、长江电力（`1225262036`）、
中芯国际（`1225037057`）。

## 2. 字段说明

`gold_set.json` 为 JSON 列表，每条字段：

| 字段 | 类型 | 说明 |
|---|---|---|
| `id` | str | `e01` ~ `e20`，唯一 |
| `category` | str | `诊股` / `选股` / `公告` / `对比` |
| `subcategory` | str | 细分主题 |
| `difficulty` | str | `easy` / `medium` / `hard` |
| `question` | str | 直接传给工作流的自然语言问题 |
| `expected_intent` | str | 期望路由意图：`fact` / `analyze` / `screen` / `compare` |
| `expected_codes` | list[str] | 目标公司代码；选股题为期望入选的完整代码集合 |
| `expected_periods` | list[str] | 期望数据口径 `YYYY-MM-DD` |
| `reference_answer` | str | 标准答案（含关键数值、结论或名单） |
| `key_points` | list[str] | 要点清单，供 LLM Judge 判断正确性与完整性 |
| `expected_numbers` | list[dict] | 确定性核对用的关键数值：`label`、`value`、`unit`、`tolerance_relative` |
| `reference_citations` | list[dict] | 可接受的引用定位：`doc_id`、正整数 `page` |
| `citation_required` | bool | 答案是否必须包含有效引用 |
| `known_gap` | bool | 当前链路已知短板题（目前为 2 道跨公司对比） |
| `expected_behavior` | str | `answer` 或 `degrade`；本标准答案均按 `answer` 编写 |
| `notes` | str | 口径、数据来源与已知限制说明 |

约定：

- `expected_numbers[].value` 使用对应 `unit` 的展示口径：比率类使用百分数（如 ROE 10.32
  对应 `unit="%"`、`value=10.32`），金额使用 `元`，估值使用 `倍`，公告事实使用
  `亿吨` / `亿千瓦时` / `件` 等；`tolerance_relative=0.01` 表示允许 1% 相对误差。
- 公告题 `citation_required=true`，`reference_citations` 列出可接受引用页；后续校验可
  要求答案引用至少命中其中一个 `(doc_id, page)`。
- 选股题以 `expected_codes` 为确定性核对主字段，`expected_numbers` 记录命中公司对应
  指标值；不要求引用。
- 跨公司对比题 `e19`、`e20` 的 `known_gap=true`：当前 `parse_params` 对多公司问题只写
  `codes`、不填充单公司 `code`，`get_financials` / `calc_metrics` 缺少 `code` 参数会失败，
  因此当前链路预期无法正确完成跨公司对比；标准答案仍按 DuckDB 指标结果编写，评测时
  如实记录失败与原因。

## 3. 标准答案口径与维护

- 财务指标由 `app/tools/metrics.py` 的 `calc_metrics` 按报告期 `2025-12-31` 计算；
- 选股命中集合由 `app/tools/screener.py` 的 `screen_stocks` 按
  `period="2025-12-31"` 计算；
- 公告事实、数值与页码来自 `data/chunks/*.jsonl` 中对应公司 2025 年年报原文；
- 隆基绿能当前仅有 DuckDB 结构化数据、没有 2025 年报 chunk，因此其诊股题
  `citation_required=false`；其 2025 年归母净利润为负，`profit_yoy` 按
  `calc_metrics` 的负基期公式为 `-25.29%`，标准答案同时说明亏损事实与工具口径；
- 若本地 DuckDB 数据、年报 chunk 或工具口径更新，需要同步重算 `reference_answer`、
  `expected_numbers`、`expected_codes` 与 `reference_citations`。

## 4. 校验

```bash
python -m pytest tests/eval/test_gold_set.py -q
```

结构校验测试检查：20 条、四类各 5 条、ID/字段类型与枚举、公司代码属于股票池、
数值有限、`citation_required` 与引用一致、`known_gap` 数量与类别；本地
`data/chunks` 存在时还会校验所有 `reference_citations` 的 `(doc_id, page)` 能在
chunk 元数据中定位。
