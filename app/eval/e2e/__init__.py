"""端到端问答评测子包。

当前包含 20 题金标集（``gold_set.json``）、批量执行 runner（``runner.py``）与
LLM Judge（``judge.py`` / ``judge_prompt.py``）：runner 逐题运行工作流并记录答案、
引用、耗时与 token；Judge 按正确性/完整性/引用三维对答案打分；指标汇总与评测报告
在后续评测阶段实现。
"""
