"""评测子包。

按评测对象分为两个子包：

- ``app.eval.retrieval``：检索评测（dense / BM25 / hybrid / rerank 与父子回填），
  包含评测集、runner 与版本化历史报告；
- ``app.eval.e2e``：端到端问答评测，当前包含金标集、批量执行 runner、LLM Judge 与
  四项核心指标汇总，评测报告在后续阶段实现。
"""
