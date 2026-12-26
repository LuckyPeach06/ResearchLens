"""端到端问答评测子包。

当前包含 23 题金标集（``gold_set.json``：诊股/选股/公告/对比各 5 题 + 回测/因子 3 题）、
批量执行 runner（``runner.py``）、LLM Judge（``judge.py`` / ``judge_prompt.py``）、
指标汇总（``metrics.py``）、公共 IO（``storage.py``）与评测报告（``reports/report.md`` /
``reports/iteration_report.md``）：runner 逐题运行工作流并记录答案、引用、耗时与
token；Judge 按正确性/完整性/引用三维打分；metrics 汇总质量/延迟/Token/幻觉率
四项核心指标并支持基线对比；报告沉淀结论、失败案例与改进项。
"""
