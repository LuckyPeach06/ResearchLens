"""端到端问答评测子包。

当前包含 20 题金标集（``gold_set.json``）、批量执行 runner（``runner.py``）、
LLM Judge（``judge.py`` / ``judge_prompt.py``）与指标汇总（``metrics.py``）：
runner 逐题运行工作流并记录答案、引用、耗时与 token；Judge 按正确性/完整性/引用
三维打分；metrics 汇总质量/延迟/Token/幻觉率四项核心指标并支持基线对比；评测报告
在后续阶段实现。
"""
