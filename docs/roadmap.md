# 12 周路线图

起始：2026-11-29

| 周 | 目标 | 交付物 |
|---|---|---|
| W1 | 数据可行性 | 20 家公司清单；AkShare 行情/财务下载；DuckDB 建表 |
| W2 | 数据管道 | 清洗、增量更新；财报 PDF 解析与切块 |
| W3 | 向量检索 | Qdrant 索引；dense 检索；页码引用 |
| W4 | 混合检索 | BM25 + RRF + Rerank；检索评测 |
| W5 | 工具层 | 财务指标、筛选、公告检索 |
| W6 | 工作流 | router/planner/retrieve/act |
| W7 | 校验与生成 | verify（数字回查/引用校验）+ compose |
| W8 | 评测 | 40 题金标；LLM Judge；指标报告 |
| W9 | 可观测 | Trace、Token、P95、成本看板 |
| W10 | 服务化 | FastAPI + SSE + UI |
| W11 | 回测与安全 | 因子回测；注入测试；限流/超时 |
| W12 | 打磨 | benchmark、README、demo 视频、简历 |

## 裁剪顺序（时间不够时）

1. 砍回测工具
2. 砍 Java 网关
3. 股票池 20 → 15
4. 评测 40 → 30 题
5. 砍 Trace 看板，只保留日志
6. 砍 UI，只留 FastAPI + curl

**不能砍**：混合检索 + 重排、数字工具校验、引用、评测。
