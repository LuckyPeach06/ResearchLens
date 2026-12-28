# 端到端评测金标集

`gold_set.json` 是 ResearchLens 端到端问答评测的 **40 题金标集**（原有 23 题 + 新增 17 题，覆盖诊股、选股、公告、对比、回测、多年度趋势、时间口径、20 家公司池与多轮追问）；`runner.py` 负责批量执行金标集（支持多轮同 thread）并记录答案、引用、耗时与 token；`judge.py` 负责按正确性/完整性/引用三维对答案打分（Prompt 包含 `expected_periods` 与多轮 `turns_context`）；`metrics.py` 负责汇总质量/延迟/Token/幻觉率四项核心指标、按类别辅助统计并支持基线对比。最终结论见 [../final_report.md](../final_report.md)，结果目录版本说明见 [results/README.md](results/README.md)。

## 1. 覆盖矩阵

共 40 题，五类分布为 14 / 8 / 7 / 8 / 3：

| 类别 | 题数 | 数据范围 | 说明 |
|---|---:|---|---|
| 诊股 | 14 | 20 家股票池公司（2020~2025 数据） | 原有 5 题单期盈利/成长/估值分析 + 多年度趋势 e24~e27 + 时间口径 e32~e35 + 多轮追问 e39 |
| 选股 | 8 | 本地 DuckDB 20 家公司（2025 口径） | 原有 5 题 + 20 家公司池/中国铝业覆盖 e36~e38；2025-12-31 条件筛选 |
| 公告 | 7 | 20 家公司 2020~2025 年报（120 份） | 原有 5 题 2025 单年事实题 + e30/e31 逐年公告引用（2020~2025 每年引用对应年报） |
| 对比 | 8 | 单公司指标对比 + 跨公司对比 + 多年度趋势对比 + 多轮对比 | 原有 5 题 + e28/e29 多年度趋势对比 + e40 多轮跨公司指标切换 |
| 回测 | 3 | 20 家公司行情/财务（2020 至今）+ 沪深300 | 动量/价值因子回测 + 贵州茅台单公司多因子查询；跳过公告检索，不要求引用 |

股票池 20 家（见 `app/data/pool.py`）：贵州茅台、五粮液、伊利股份、宁德时代、隆基绿能、比亚迪、恒瑞医药、美的集团、格力电器、长江电力、中国铝业、中国石化、中国石油、海康威视、中国联通、中国神华、万华化学、立讯精密、中芯国际、京东方A。

本地 DuckDB 覆盖 20 家公司 2020 年至今行情/财务（各 27 期，2020Q1~2026Q3）；年报 chunk 语料覆盖 20 家公司 × 2020~2025 共 120 份年报、41,546 个 chunks（`data/chunks/*.jsonl`）。

新增 17 题结构：
- 多年度趋势 8 题：e24~e29 指标趋势/跨公司趋势；e30/e31 逐年公告引用（`citation_required=true`，要求 2020~2025 六年引用）；
- 时间口径边界 4 题：e32 显式区间、e33 近 5 年、e34 默认近 3 年、e35 上市以来；
- 20 家公司池/新公司覆盖 3 题：e36~e38（结果均包含中国铝业 601600）；
- 多轮追问 2 题：e39 趋势延续、e40 跨公司指标切换（`follow_up_questions`，同一 thread 两轮）。

## 2. 字段说明

`gold_set.json` 为 JSON 列表，每条字段：

| 字段 | 类型 | 说明 |
|---|---|---|
| `id` | str | `e01` ~ `e40`，唯一（`e21`~`e23` 为回测/因子题，`e24`~`e40` 为新增题） |
| `category` | str | `诊股` / `选股` / `公告` / `对比` / `回测` |
| `subcategory` | str | 细分主题 |
| `difficulty` | str | `easy` / `medium` / `hard` |
| `question` | str | 直接传给工作流的自然语言问题 |
| `expected_intent` | str | 期望路由意图：`fact` / `analyze` / `screen` / `compare` / `backtest` |
| `expected_codes` | list[str] | 目标公司代码；选股题为期望入选的完整代码集合，回测题为回测股票池（全市场 20 家）或单公司代码 |
| `expected_periods` | list[str] | 期望数据口径 `YYYY-MM-DD` |
| `reference_answer` | str | 标准答案（含关键数值、结论或名单） |
| `key_points` | list[str] | 要点清单，供 LLM Judge 判断正确性与完整性 |
| `expected_numbers` | list[dict] | 确定性核对用的关键数值：`label`、`value`、`unit`、`tolerance_relative` |
| `reference_citations` | list[dict] | 可接受的引用定位：`doc_id`、正整数 `page` |
| `citation_required` | bool | 答案是否必须包含有效引用 |
| `known_gap` | bool | 当前链路已知短板题（当前无；字段保留用于后续标记能力边界题） |
| `expected_behavior` | str | `answer` 或 `degrade`；本标准答案均按 `answer` 编写 |
| `notes` | str | 口径、数据来源与已知限制说明 |
| `follow_up_questions` | list[str]（可选） | 多轮追问列表；当前 e39/e40 使用，runner 在同一图/同一 thread 顺序执行 |

约定：

- `expected_numbers[].value` 使用对应 `unit` 的展示口径：比率类使用百分数（如 ROE 10.32
  对应 `unit="%"`、`value=10.32`），金额使用 `元`，估值使用 `倍`，公告事实使用
  `亿吨` / `亿千瓦时` / `件` 等；`tolerance_relative=0.01` 表示允许 1% 相对误差。
- 公告题 `citation_required=true`，`reference_citations` 列出可接受引用页；后续校验可
  要求答案引用至少命中其中一个 `(doc_id, page)`。
- 选股题以 `expected_codes` 为确定性核对主字段，`expected_numbers` 记录命中公司对应
  指标值；不要求引用。
- 跨公司对比题 `e19`（中国神华 vs 长江电力 ROE）、`e20`（隆基绿能 vs 五粮液毛利率）
  已支持多公司对比：`parse_params` 将 `get_financials` / `calc_metrics` 按公司展开并
  各自填充 `code`，`retrieve` 按公司循环检索合并，`compose` 要求列出双方数值并给出
  差值；标准答案由 DuckDB 2025-12-31 指标计算，当前两道题的 `known_gap` 均为 `false`。
- 回测/因子题 `e21`~`e23` 的 `expected_intent` 为 `backtest`，`citation_required=false`：
  - `e21`：动量因子每月前 3 只等权回测 2023~2026 年 + 沪深300基准对比；
  - `e22`：价值因子每月前 3 只等权回测（默认全区间）+ 沪深300基准对比；
  - `e23`：贵州茅台 2025-12-31 动量/价值/质量因子查询。
  这三题的计划不含 `retrieve` 步骤，执行时跳过公告检索，期望工具分别为
  `run_factor_backtest` / `run_factor_backtest` / `calc_factors`。

## 3. 标准答案口径与维护

- 财务指标由 `app/tools/metrics.py` 的 `calc_metrics` 按报告期 `2025-12-31` 计算；
- 选股命中集合由 `app/tools/screener.py` 的 `screen_stocks` 按
  `period="2025-12-31"` 计算；
- 公告事实、数值与页码来自 `data/chunks/*.jsonl` 中对应公司 2025 年年报原文；
- 隆基绿能当前仅有 DuckDB 结构化数据、没有 2025 年报 chunk，因此其诊股题
  `citation_required=false`；其 2025 年归母净利润为负，`profit_yoy` 按
  `calc_metrics` 的负基期公式为 `-25.29%`，标准答案同时说明亏损事实与工具口径；
- 回测/因子题的标准答案数值来自本地 DuckDB 与 `index_daily` 真实计算结果：
  `run_factor_backtest`（默认单边成本 0.1%、财报滞后 90 天、基准沪深300、无风险利率 0）
  与 `calc_factors`（`as_of=2025-12-31`）；本地数据或工具口径更新时需同步重算；
- 若本地 DuckDB 数据、年报 chunk 或工具口径更新，需要同步重算 `reference_answer`、
  `expected_numbers`、`expected_codes` 与 `reference_citations`。

## 4. 评测 runner

`app/eval/e2e/runner.py` 提供批量执行入口，默认跑完整 40 题并写入新的版本化结果文件：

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

- 每道题都创建独立的图实例，并使用独立 `thread_id = e2e-{id}` 执行；单轮题一次 invoke，带 `follow_up_questions` / `turns` 的多轮题在同一图实例与同一 thread 上顺序 invoke，保留会话上下文，并额外记录 `turn_count` 与每轮 `turns` 记录；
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

## 5. LLM Judge

`app/eval/e2e/judge.py` 读取一次端到端结果文件与金标集，对每道题按正确性/完整性/引用
三个维度打 0-5 整数分并生成评分理由，输出可复现、可审计的版本化结果：

```bash
python -m app.eval.e2e.judge --results app/eval/e2e/results/e2e_results_v6.json
```

可选参数：

| 参数 | 说明 |
|---|---|
| `--gold-set PATH` | 自定义金标集 JSON 路径，默认 `app/eval/e2e/gold_set.json` |
| `--results PATH` | 待打分的端到端结果路径；默认取 `results/` 下版本号最大的 `e2e_results_v{N}.json` |
| `--ids e01,e03` | 只评分指定题目编号子集（按金标集顺序） |
| `--output PATH` | 自定义 Judge 结果路径；默认生成下一个 `judge_results_v{N}.json`，显式路径已存在时在调用 LLM 前拒绝 |

评分量规（各维度 0-5 整数分，必须提供评分理由）：

| 维度 | 权重 | 评分关注点 |
|---|---:|---|
| 正确性 `correctness` | 50% | 结论、关键数字、代码/名单、事实与标准答案/要点/期望数字/期望代码是否一致 |
| 完整性 `completeness` | 30% | 是否覆盖 `key_points` 主要要点、口径与限制说明 |
| 引用 `citation` | 20% | `citation_required=true` 时有效 `[n]` 标记与金标参考页覆盖；`false` 时无引用不扣分、不得编造引用 |

- 加权总分：`round((correctness*0.5 + completeness*0.3 + citation*0.2) / 5 * 100, 2)`；
- **引用硬门槛**：`citation_required=true` 且（答案没有范围有效的 `[n]` 标记，或结果
  `citations` 与金标 `reference_citations` 无交集）时，代码强制引用分为 `0`，理由前追加
  `[代码硬门槛]`；LLM 原始引用分保留在 `citation_check.llm_citation_score`；
- `known_gap` 题仍按标准答案正常评分，不因答案说明“无法判断/能力限制”自动给高分；
- 端到端 `status != "ok"` 或答案为空时不调用 LLM，记录 `judge_status="skipped"`；
  LLM 异常或响应非法记录 `judge_status="error"`，不中断后续题目。

可复现与偏差控制：

- 固定 Prompt `JUDGE_V1`（`name=judge`、`version=v1`，位于 `app/eval/e2e/judge_prompt.py`）；
- Judge 只读取题目、金标参考、待评答案、结果引用列表与自动引用检查，不读取
  `verify_passed`、`intent`、`retry_count`、`usage`、`known_gap`、`notes` 等链路内部字段；
- 默认使用 `.env` 中的 flash 模型（温度 0），结果记录实际模型、prompt 版本、usage 与
  原始响应文本。

结果文件位于 `app/eval/e2e/results/judge_results_v{N}.json`，顶层字段：

| 字段 | 说明 |
|---|---|
| `gold_set` / `results_file` / `created_at` | 金标集、待评分结果文件和运行时间 |
| `judge` | `prompt_name`、`prompt_version`、`temperature`、`rubric`（维度/权重/满分/总分刻度） |
| `summary` | `total / judged / skipped / failed`、`average_scores`（三维与加权总分均值）、`total_tokens`、`total_elapsed_ms` |
| `records` | 单题 Judge 记录列表 |

单题记录字段：

| 字段 | 说明 |
|---|---|
| `id` / `category` / `question` | 题目编号、类别与问题 |
| `judge_status` / `error` | `ok` / `skipped` / `error` 与失败/跳过原因 |
| `scores` | 三维分数与 `weighted_total`（0-100）；跳过/失败时为 `null` |
| `reasons` | 三维评分理由；跳过/失败时为 `null` |
| `citation_check` | 确定性引用检查：`citation_required`、标记列表、越界标记、金标引用交集、`hard_zero`、`hard_zero_reason` 等 |
| `model` / `usage` / `elapsed_ms` / `raw_response` | Judge 实际模型、token 用量、耗时与原始响应文本 |

离线测试（假 LLM 调用，不访问真实模型）：

```bash
python -m pytest tests/eval/test_e2e_judge.py -q
```

## 6. 指标汇总

`app/eval/e2e/metrics.py` 读取一次端到端结果与对应 Judge 结果，汇总四项核心指标并
版本化写入 `app/eval/e2e/results/metrics_v{N}.json`：

```bash
python -m app.eval.e2e.metrics \
  --results app/eval/e2e/results/e2e_results_v6.json \
  --judge app/eval/e2e/results/judge_results_v3.json
```

可选参数：

| 参数 | 说明 |
|---|---|
| `--results PATH` | 端到端结果路径；默认取 `results/` 下版本号最大的 `e2e_results_v{N}.json` |
| `--judge PATH` | Judge 结果路径；默认取 `results/` 下版本号最大的 `judge_results_v{N}.json` |
| `--baseline PATH` | 显式指定基线指标文件；默认自动取上一版 `metrics_v{N}.json` |
| `--output PATH` | 自定义指标结果路径；默认生成下一个 `metrics_v{N}.json`，已存在拒绝覆盖 |

结果与 Judge 的题目 `id` 集合必须一致，否则拒绝计算，避免错配；未显式传入 `--judge`
时默认按 Judge 元数据 `results_file` 选择与本次 results 匹配的最新 Judge 版本，存在
显式 `results_file` 但指向其他结果文件时拒绝计算（缺失该字段的旧版/手写 Judge 文件仅按
ID 校验兜底）。

四项核心指标口径：

| 指标 | 口径 |
|---|---|
| 质量 `quality` | LLM Judge `judge_status="ok"` 记录的 `weighted_total` 均值（0-100）；合格率 = 单题 `weighted_total >= 80` 且 `correctness >= 4` 的题数 / 总题数（skip/error 计不合格）；同时输出三维均值 |
| 延迟 `latency` | 端到端结果 `elapsed_ms` 的平均值、P50、P95（线性插值：`rank=(n-1)*p/100`） |
| Token `token` | 端到端结果 `usage` 的 `total_tokens`（缺失或为 0 时用 prompt+completion 兜底）总量、每题均值、P95，以及 prompt/completion 拆分 |
| 幻觉率 `hallucination` | 有效答案（`status=="ok"` 且答案非空）中 `verify_passed` 非 True 或 `verify_errors` 非空的题目占比 |

辅助指标（不混入幻觉率）：`execution_success_rate`、`judge_coverage`、
`citation_hard_zero_count/rate`、`low_correctness_count/rate`（Judge 正确性 ≤ 2）；
顶层另列 `quality_passed_ids`、`quality_failed_ids`、`verify_failed_ids`。

基线规则：

- 首次生成（无历史 `metrics_v*.json` 且未指定 `--baseline`）：本次即基线
  （`baseline.is_baseline=true`、`source="self"`、`comparison_to_baseline=null`）；
- 后续生成：`baseline.is_baseline=false`，`baseline.metrics` 为基线扁平核心指标，
  `comparison_to_baseline.deltas` 为当前减基线的差值（质量均分、合格率、延迟均值/P50/P95、
  Token 总量/均值/P95、幻觉率）。

输出文件顶层字段：`created_at`、`results_file`、`judge_results_file`、`definitions`、
`metrics`（四项核心指标）、`auxiliary`、`quality_passed_ids`、`quality_failed_ids`、
`verify_failed_ids`、`baseline`、`comparison_to_baseline`。

离线测试：

```bash
python -m pytest tests/eval/test_e2e_metrics.py -q
```

## 7. 评测报告

最终评测报告：`app/eval/final_report.md`（对应 `e2e_results_v12.json` + `judge_results_v9.json` + `metrics_v9.json`）；
最终轮 40/40 合格、平均加权总分 96.90、幻觉率 0%。

历史报告：`app/eval/e2e/reports/report.md` 与 `iteration_report.md` 是基于 20 题阶段
（`e2e_results_v5.json` + `judge_results_v2.json` + `metrics_v2.json`）产出的历史快照，
保留用于版本追溯；结果目录完整版本说明见 [results/README.md](results/README.md)。

**结果版本配对（部分）**：

| 评测阶段 | 端到端结果 | Judge 结果 | 指标结果 | 说明 |
|---|---|---|---|---|
| 20 题历史基线 | `e2e_results_v4/v5.json` | `judge_results_v1/v2.json` | `metrics_v1/v2.json` | 早期 20 题阶段：verify 修复、多公司对比支持 |
| 23 题基线 | `e2e_results_v6.json` | `judge_results_v3.json` | `metrics_v3.json` | 合并回测 3 题与 Agent 因子/回测接入 |
| 40 题初版 | `e2e_results_v7.json` | `judge_results_v4.json` | `metrics_v4.json` | 40 题首轮运行（暴露多轮/年份校验/引用页问题） |
| 40 题修复迭代 | `e2e_results_v8/v9/v10.json` | `judge_results_v5/v6/v7.json` | `metrics_v5/v6/v7.json` | 修复多轮上下文、verify 误报、金标口径、Judge 口径与 Compose v11 精确数值约束 |
| 40 题收尾中间轮 | `e2e_results_v11.json` | `judge_results_v8.json` | `metrics_v8.json` | 收尾重跑暴露 e12 产品收入问法被答案页提示误改写；平均 94.60、39/40 合格 |
| **40 题最终版** | **`e2e_results_v12.json`** | **`judge_results_v9.json`** | **`metrics_v9.json`** | 收窄 `answer_hint_financial_summary` 后重跑；40/40 合格、平均 96.90、幻觉率 0% |

## 8. 校验

```bash
python -m pytest tests/eval/test_gold_set.py -q
python -m pytest tests/eval/test_retrieval_runner.py -q
python -m pytest tests/eval/test_e2e_runner.py -q
python -m pytest tests/eval/test_e2e_judge.py -q
python -m pytest tests/eval/test_e2e_metrics.py -q
```

结构校验测试检查：40 条、五类题数为 14/8/7/8/3、ID/字段类型与枚举、公司代码属于股票池、
数值有限、`citation_required` 与引用一致、`known_gap` 约束（当前 0 条）、多轮 `follow_up_questions` 结构、非回测题 `expected_periods` 在本地财务表存在；本地
`data/chunks` 存在时还会校验所有 `reference_citations` 的 `(doc_id, page)` 能在
chunk 元数据中定位；另校验回测/因子题经 planner + parse_params 得到预期工具与参数。
runner 测试覆盖金标集读取校验、子集过滤、单题字段提取与异常捕获、批量隔离执行、
版本化结果写入与命令行入口；Judge 测试覆盖引用硬门槛、加权分、JSON 解析、单题/批量
执行、失败隔离、版本化写出与命令行入口；metrics 测试覆盖分位数、Token 拆分、四项指标
与辅助指标、ID 配对校验、基线比较与命令行入口。
