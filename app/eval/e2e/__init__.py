"""端到端问答评测子包。

当前包含 20 题金标集（``gold_set.json``）、批量执行 runner（``runner.py``）、
LLM Judge（``judge.py`` / ``judge_prompt.py``）、指标汇总（``metrics.py``）与
评测报告（``report.md`` / ``iteration_report.md``）：runner 逐题运行工作流并记录
答案、引用、耗时与 token；Judge 按正确性/完整性/引用三维打分；metrics 汇总质量/
延迟/Token/幻觉率四项核心指标并支持基线对比；报告沉淀结论、失败案例与改进项。
"""
