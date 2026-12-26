# 端到端评测结果目录说明

本目录保存端到端评测的版本化结果文件，由 `app/eval/e2e/` 下的三个脚本分别写入：

| 文件前缀 | 生成脚本 | 作用 |
|---|---|---|
| `e2e_results_v{N}.json` | `runner.py` | 实际运行工作流，记录每题答案、引用、校验结果、耗时与 token |
| `judge_results_v{N}.json` | `judge.py` | 调用 LLM Judge 按正确性/完整性/引用三维打分（0~100 加权总分） |
| `metrics_v{N}.json` | `metrics.py` | 确定性汇总质量、延迟、Token、幻觉率四项核心指标及基线对比 |

三类文件的版本号 `{N}` **各自独立递增**，不是同一个 N 一一对应。判断它们是否属于同一轮评测，以文件内部的 `results_file` / `judge_results_file` 与 `gold_set` 字段为准。

## 当前文件与配对关系

### 23 题合并后基线（当前，最新）

| 端到端结果 | Judge 结果 | 指标结果 | 说明 |
|---|---|---|---|
| `e2e_results_v6.json` | `judge_results_v3.json` | `metrics_v3.json` | **当前 23 题金标集基线**：原 20 题 + 回测/因子 3 题（`e21`~`e23`）；Prompt compose:v7、因子/回测 Agent 接入、verify 修复完成 |

23 题评测结果摘要（2026-12-26）：

- 执行：23/23 成功，23 题 `verify_passed=True`，0 次重试，总耗时 297.75s，总 token 118,528；
- Judge：23/23 成功，平均总分 **92.17 / 100**；正确性均分 4.78、完整性均分 4.70、引用均分 4.04；
- 指标：质量 92.17，合格率 **91.3%（21/23）**；延迟平均 12,945.67ms、P50 9,656.59ms、P95 30,318.52ms；Token 总计 118,528、每题平均 5,153.39；幻觉率 **0.0%（0/23）**；
- 质量未达合格线（加权总分 ≥ 80 且正确性 ≥ 4）的题为 `e03`、`e05`（均为 76 分：正确性 4、完整性 4、引用 3）；
- 注意：`metrics_v3.json` 的 `baseline` 字段指向 `metrics_v2.json`（旧 20 题基线），因为 metrics 默认取上一版指标文件；因此该次 `comparison_to_baseline.deltas` 属于“23 题 vs 20 题”的跨样本对比，不宜直接视为同口径变化。从下一次 23 题评测开始，`metrics_v3.json` 会自动成为基线。

### 20 题历史阶段（合并回测题之前）

| 端到端结果 | Judge 结果 | 指标结果 | 说明 |
|---|---|---|---|
| `e2e_results_v4.json` | `judge_results_v1.json` | `metrics_v1.json` | 20 题阶段历史基线：verify 修复完成、compose:v3；2 道多公司 `known_gap` |
| `e2e_results_v5.json` | `judge_results_v2.json` | `metrics_v2.json` | 20 题阶段最终基线：多公司对比支持、compose:v4；质量 92.70、合格 19/20 |
| `e2e_results_v1.json` ~ `e2e_results_v3.json` | — | — | 20 题阶段早期迭代结果，无配套 Judge/metrics 基线，仅作历史保留 |

说明：

- `e2e_results_v1.json` ~ `e2e_results_v5.json`、`judge_results_v1.json`/`v2.json`、`metrics_v1.json`/`v2.json` 是 20 题阶段的历史结果，不要修改或删除；
- `app/eval/e2e/reports/report.md` 与 `iteration_report.md` 是基于 20 题最终基线（`v5 + judge v2 + metrics v2`）写的历史报告，保留原样；合并回测题后的 23 题结论以本目录 `v6 + judge v3 + metrics v3` 为准；
- 回测/因子能力接入过程中曾临时生成 3 题样例结果（`e2e_results_v6~v9`、`judge_results_v3`、`metrics_v3`），合并进主金标集前已清理，不作为当前文件保留。

## 命名与使用规则

1. **每次运行自动递增版本，不覆盖历史文件**：
   ```bash
   # 1) 端到端执行（默认 23 题；可用 --ids 只跑子集）
   python -m app.eval.e2e.runner

   # 2) LLM Judge（显式指定要评分的端到端结果）
   python -m app.eval.e2e.judge --results app/eval/e2e/results/e2e_results_v6.json

   # 3) 指标汇总（显式配对 results 与 judge）
   python -m app.eval.e2e.metrics \
     --results app/eval/e2e/results/e2e_results_v6.json \
     --judge app/eval/e2e/results/judge_results_v3.json
   ```
2. **不要混用不同版本或不同题目集合**：`runner` 可用 `--ids` 只跑部分题目，此时生成的结果文件不完整，不应直接与完整 Judge/metrics 结果配对；需要完整指标时请重跑完整金标集。
3. **新版本会自动成为后续基线**：`metrics.py` 默认取目录下版本号最大的 `metrics_v{N}.json` 作为 `--baseline`；如需指定历史基线，显式传 `--baseline PATH`。
4. **旧文件只增不改**：历史结果文件保留供报告与复盘引用；若需要重新评测，直接运行脚本生成新版本号文件。
5. **敏感信息**：结果文件只保存答案、引用、耗时、token 等轻量字段，不保存 `.env`、API Key、完整 docs 或完整 tool_results。
