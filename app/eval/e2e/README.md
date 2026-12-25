# 端到端评测金标集

`gold_set.json` 是 ResearchLens 端到端问答评测的 20 题金标集；`runner.py` 负责批量
执行金标集并记录答案、引用、耗时与 token，结果供后续 LLM Judge、指标汇总与评测报告
统一消费。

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

## 4. 评测 runner

`app/eval/e2e/runner.py` 提供批量执行入口，默认跑完整 20 题并写入新的版本化结果文件：

```bash
python -m app.eval.e2e.runner
```

可选参数：

| 参数 | 说明 |
|---|---|
| `--gold-set PATH` | 自定义金标集 JSON 路径，默认 `app/eval/e2e/gold_set.json` |
| `--ids e01,e03` | 只运行指定题目编号子集（按金标集顺序），用于调试 |
| `--output PATH` | 自定义结果文件路径；默认生成下一个版本文件，显式路径已存在时拒绝运行 |

执行方式与边界：

- 每道题都创建独立的图实例，并使用独立 `thread_id = e2e-{id}` 执行单轮问答，
  避免跨题会话历史污染与 `usage` 累加；
- 单题执行异常（例如 LLM 调用失败）不会中断后续题目，记录为 `status="error"`
  并写入 `error` 字段；`verify_passed=false` 仍算执行成功，单独记录校验结果；
- 每题完成后实时打印一行进度；全部结束后打印成功/失败数、总耗时、总 token 与
  结果文件路径；
- 命令行返回码：全部题目执行成功（`status="ok"`）返回 0，存在 `status="error"`
  的题目返回 1。

结果文件位于 `app/eval/e2e/results/e2e_results_v{N}.json`，版本号递增且不覆盖历史。
顶层字段：

| 字段 | 说明 |
|---|---|
| `gold_set` | 本次使用的金标集路径 |
| `created_at` | 运行时间（UTC，ISO 秒级） |
| `summary` | 汇总统计：`total`、`succeeded`、`failed`、`prompt_tokens`、`completion_tokens`、`total_tokens`、`total_elapsed_ms` |
| `results` | 单题结果列表，保持执行顺序 |

单题结果字段：

| 字段 | 说明 |
|---|---|
| `id` / `category` / `question` | 题目编号、类别与问题文本 |
| `status` / `error` | 图执行状态（`ok` / `error`）与错误文本（成功为 `null`） |
| `intent` / `answer` | 实际路由意图与最终答案正文 |
| `citations` | 最终状态中的引用定位列表（`doc_id`、`page` 等） |
| `verify_passed` / `verify_errors` / `retry_count` | 校验结果、校验错误与重试次数 |
| `notices` | 面向用户的提示信息列表 |
| `usage` | 本轮 LLM token 用量（`prompt_tokens`、`completion_tokens`、`total_tokens`） |
| `elapsed_ms` | 单题图执行墙钟耗时（毫秒），包含检索、工具、LLM、verify 与重试 |

口径说明：

- `usage` 取自本轮最终状态的 `state.usage`，由各节点累加，包含 router LLM 兜底、
  compose 与重试产生的 token；
- `summary` 的 token 统计优先使用每题 `usage.total_tokens`，缺失或为 0 时用
  `prompt_tokens + completion_tokens` 兜底；
- 结果文件只保存上述轻量字段，不保存完整 `docs` / `tool_results`，也不包含
  `.env` 或 API Key 等敏感配置。

离线测试（假图工厂，不调用真实模型/检索）：

```bash
python -m pytest tests/eval/test_e2e_runner.py -q
```

## 5. 校验

```bash
python -m pytest tests/eval/test_gold_set.py -q
python -m pytest tests/eval/test_e2e_runner.py -q
```

结构校验测试检查：20 条、四类各 5 条、ID/字段类型与枚举、公司代码属于股票池、
数值有限、`citation_required` 与引用一致、`known_gap` 数量与类别；本地
`data/chunks` 存在时还会校验所有 `reference_citations` 的 `(doc_id, page)` 能在
chunk 元数据中定位。runner 测试覆盖金标集读取校验、子集过滤、单题字段提取与异常
捕获、批量隔离执行、版本化结果写入与命令行入口。
