"""端到端问答评测子包。

当前包含 20 题金标集（``gold_set.json``）与批量执行 runner（``runner.py``）：
runner 逐题运行工作流，记录答案、引用、耗时与 token，写入版本化结果文件；
LLM Judge、指标汇总与评测报告在后续评测阶段实现。
"""
