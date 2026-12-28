# 检索评测说明

本目录包含 ResearchLens 的三类检索评测：全库开放检索压力测试、运行口径评测和查询改写对比评测。三组口径目标不同，报告分别命名，不能直接跨口径比较。

## 1. 全库开放检索压力测试

- 评测集：`retrieval_set.json`（10 条清晰问法，查询涉及 5 家公司 2025 年报）；
- 执行器：`runner.py`；
- 检索范围：`code=None`、`year=None`，在当前 20 家公司、2020~2025 年、120 份年报、41,546 个 chunk 的全库中测试 dense / BM25 / hybrid / rerank 的 Top1 / Top3 / MRR 与父子回填覆盖；
- 定位：检索算法压力测试，不代表 Agent 实际运行口径；
- 报告：`reports/retrieval_report_v{N}.md`，当前最新为 `retrieval_report_v5.md`。

```bash
python -m app.eval.retrieval.runner
```

## 2. 运行口径检索评测

- 评测集：`runtime_set.json`（28 条自然问法，覆盖 20 家公司、2020~2025 年、单公司显式年份/默认最新年报、多年度趋势、模糊问法和多公司对比）；
- 执行器：`runtime_runner.py`；
- 链路：真实 `parse_params` 解析公司与年份 → `retrieve` 按公司/年份过滤、查询改写、多年度/多公司分支、Rerank；不向检索注入金标代码或年份；
- 指标：解析正确率、单公司单年 Top1/Top3/MRR@5、多年度逐年覆盖率、多公司覆盖率、总体通过率；
- 报告：`reports/retrieval_report_runtime_v{N}.md`，当前最新为 `retrieval_report_runtime_v4.md`；`v1` 为旧 10 条检索集快速对照，`v2`/`v3` 为金标核对历史版本。

```bash
python -m app.eval.retrieval.runtime_runner
# 旧 10 条检索集运行口径快速对照
python -m app.eval.retrieval.runtime_runner --set app/eval/retrieval/retrieval_set.json
```

当前最终结果（`retrieval_report_runtime_v4.md`）：解析正确率公司/年份均 100%；单公司单年题 Top1 86.4% / Top3 100% / MRR 92.4%；多年度逐年平均命中率 91.7% / 全部年份通过率 75%；多公司逐公司/全部通过率 100%；总体检索通过率和完整通过率均为 96.4%（27/28）。唯一未通过题为 r23「长江电力上市以来营业收入是多少？」（2022、2023 年漏检），原因与处理决策见 `docs/project-docs/issues/014-multi-year-retrieval-changjiang-power-miss.md`。

## 3. 查询改写对比评测

- 评测集：`fuzzy_set.json`（12 条模糊问法）；
- 执行器：`query_transform_eval.py`；
- 对比：baseline（原问题）、rewritten（主改写查询）、merged（多查询合并）；
- 报告：`reports/retrieval_report_query_transform_v{N}.md`，当前最新为 `retrieval_report_query_transform_v3.md`（最新结果 baseline Top1 16.7% / Top3 25.0% / MRR 21.5%；rewritten Top1 66.7% / Top3 91.7% / MRR 79.9%）。

```bash
python -m app.eval.retrieval.query_transform_eval
# 可选：对比启用 LLM 改写
python -m app.eval.retrieval.query_transform_eval --use-llm
```

## 4. 相关文档与测试

- 检索优化过程、指标解释与口径说明：`docs/rag-optimization.md`；
- 操作步骤与命令速查：`docs/data-rag-operations.md`；
- 系统架构与评测概览：`docs/architecture.md`；
- 最终汇总报告：`app/eval/final_report.md`；
- 离线单元测试：`tests/eval/test_retrieval_runner.py`、`tests/eval/test_runtime_retrieval_runner.py`、`tests/eval/test_query_transform_eval.py`。

运行真实评测需要 `.env` 中的 DashScope Embedding/Rerank 配置和可用的 Qdrant 服务；单元测试通过注入假检索函数离线运行。
