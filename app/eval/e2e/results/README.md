# 端到端评测结果目录说明

本目录保存端到端评测的版本化结果文件，由 `app/eval/e2e/` 下的三个脚本分别写入：

| 文件前缀 | 生成脚本 | 作用 |
|---|---|---|
| `e2e_results_v{N}.json` | `runner.py` | 实际运行工作流，记录每题答案、引用、校验结果、耗时与 token（多轮题含 `turns`） |
| `judge_results_v{N}.json` | `judge.py` | 调用 LLM Judge 按正确性/完整性/引用三维打分（0~100 加权总分） |
| `metrics_v{N}.json` | `metrics.py` | 确定性汇总质量、延迟、Token、幻觉率四项核心指标、按类别辅助统计及基线对比 |

三类文件的版本号 `{N}` **各自独立递增**，不是同一个 N 一一对应。判断它们是否属于同一轮评测，以文件内部的 `results_file` / `judge_results_file` 与 `gold_set` 字段为准。

## 当前最终版本（40 题）

| 端到端结果 | Judge 结果 | 指标结果 | 说明 |
|---|---|---|---|
| **`e2e_results_v12.json`** | **`judge_results_v9.json`** | **`metrics_v9.json`** | **当前 40 题最终 benchmark**：Compose v11；40/40 合格、平均加权总分 96.90、正确性 4.90 / 完整性 4.80 / 引用 4.78、幻觉率 0%；详见 `app/eval/final_report.md` |

最终结果摘要（2026-12-27）：

- 执行：40/40 成功，40 题 `verify_passed=True`（唯一重试为 e40 重试 1 次后通过），总耗时 941.25s，总 token 312,505；
- Judge：40/40 成功，平均加权总分 **96.90 / 100**，合格 **40/40（100%）**；
- 指标：平均延迟 23,531.25ms、P50 17,056.75ms、P95 66,920.21ms；Token 平均 7,812.62/题；幻觉率 **0.0%（0/40）**；引用硬门槛 0 次；
- 原有 23 题平均 95.65、新增 17 题平均 98.59，均全部合格。

## 40 题迭代过程

| 端到端结果 | Judge 结果 | 指标结果 | 主要变化 |
|---|---|---|---|
| `e2e_results_v7.json` | `judge_results_v4.json` | `metrics_v4.json` | 40 题首轮：平均 90.05、合格 36/40；暴露多轮 e40 上下文、verify 年份区间 e34、e30/e31 金标口径问题 |
| `e2e_results_v8.json` | `judge_results_v5.json` | `metrics_v5.json` | 修复多轮 `state.codes` 继承、年份区间屏蔽、e30/e31 金标；平均 92.65、合格 37/40 |
| `e2e_results_v9.json` | `judge_results_v6.json` | `metrics_v6.json` | 修复 Judge 引用/补充项口径与选股计划去掉 retrieve；平均 97.90、合格 40/40；e03 近似阈值表达触发 1 次 verify 失败 |
| `e2e_results_v10.json` | `judge_results_v7.json` | `metrics_v7.json` | Compose v11 精确数值约束；平均 97.15、合格 40/40、幻觉率 0% |
| `e2e_results_v11.json` | `judge_results_v8.json` | `metrics_v8.json` | 收尾重跑暴露 e12 产品限定营业收入问法被误改写；平均 94.60、合格 39/40 |
| **`e2e_results_v12.json`** | **`judge_results_v9.json`** | **`metrics_v9.json`** | **收窄 `answer_hint_financial_summary` 后重跑；平均 96.90、合格 40/40、幻觉率 0%** |

## 历史版本（20 题 / 23 题阶段）

| 端到端结果 | Judge 结果 | 指标结果 | 说明 |
|---|---|---|---|
| `e2e_results_v4.json` | `judge_results_v1.json` | `metrics_v1.json` | 20 题阶段历史基线：verify 修复完成、compose:v3；2 道多公司 `known_gap` |
| `e2e_results_v5.json` | `judge_results_v2.json` | `metrics_v2.json` | 20 题阶段最终基线：多公司对比支持、compose:v4；质量 92.70、合格 19/20 |
| `e2e_results_v6.json` | `judge_results_v3.json` | `metrics_v3.json` | 23 题合并后基线：原 20 题 + 回测/因子 3 题，compose:v7；质量 92.17、合格 21/23 |
| `e2e_results_v1.json` ~ `v3.json` | — | — | 20 题阶段早期迭代结果，仅作历史保留 |

说明：
- 上述历史结果文件只增不改，保留用于报告与复盘；`app/eval/e2e/reports/report.md` 与 `iteration_report.md` 基于 20 题阶段历史快照；
- 当前最终结论以 `v12 + judge_v9 + metrics_v9` 与 `app/eval/final_report.md` 为准。

## 命名与使用规则

1. **每次运行自动递增版本，不覆盖历史文件**：
   ```bash
   # 1) 端到端执行（默认 40 题；可用 --ids 只跑子集）
   python -m app.eval.e2e.runner

   # 2) LLM Judge（默认取最新端到端结果）
   python -m app.eval.e2e.judge

   # 3) 指标汇总（默认自动匹配最新结果与 Judge）
   python -m app.eval.e2e.metrics
   ```
2. **不要混用不同版本或不同题目集合**：`runner` 可用 `--ids` 只跑部分题目，此时生成的结果文件不完整，不应直接与完整 Judge/metrics 结果配对；需要完整指标时请重跑完整金标集。
3. **新版本会自动成为后续基线**：`metrics.py` 默认取目录下版本号最大的 `metrics_v{N}.json` 作为 `--baseline`；如需指定历史基线，显式传 `--baseline PATH`。
4. **旧文件只增不改**：历史结果文件保留供报告与复盘引用；若需要重新评测，直接运行脚本生成新版本号文件。
5. **敏感信息**：结果文件只保存答案、引用、耗时、token 等轻量字段，不保存 `.env`、API Key、完整 docs 或完整 tool_results。
