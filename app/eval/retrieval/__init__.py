"""检索评测子包。

包含两类评测：

1. 全库开放检索压力测试：``runner.py``、``retrieval_set.json`` 与历史版本化
   报告 ``reports/retrieval_report_v{N}.md``，运行入口：

       python -m app.eval.retrieval.runner

2. 运行口径检索评测：``runtime_runner.py``、``runtime_set.json`` 与版本化报告
   ``reports/retrieval_report_runtime_v{N}.md``，走真实
   ``parse_params`` → ``retrieve`` 链路，运行入口：

       python -m app.eval.retrieval.runtime_runner

另有查询改写对比评测 ``query_transform_eval.py`` 与 ``fuzzy_set.json``。
"""
