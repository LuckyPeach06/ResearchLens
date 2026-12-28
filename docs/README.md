# ResearchLens 文档导航

先看本页，再按角色或问题找对应文档。

| 中文标题 | 文件 | 一句话摘要 | 适合谁看 |
|---|---|---|---|
| 系统架构 | [architecture.md](architecture.md) | 总体分层、当前工作流、节点职责、数据模型、工具接口与当前边界 | 研发 |
| 编排层说明 | [agent-orchestration.md](agent-orchestration.md) | LangGraph 状态流、节点职责、重试闭环、Prompt 版本化、会话内记忆、跨会话长期记忆与多轮 demo | 研发 |
| 跨会话长期记忆 | [memory.md](memory.md) | 用户偏好与历史分析摘要存储、记住/忘记指令、自动分析记忆、compose:v11 注入、安全边界与 `/memory` 管理接口 | 研发 |
| 工具层 | [tools.md](tools.md) | 工具清单、口径、统一守卫、审计与 Excel 导出 | 研发 |
| RAG 方案选型 | [rag-selection.md](rag-selection.md) | 当前 RAG 组合、17 种方案取舍、落地顺序与评测口径 | 研发 |
| RAG 优化记录 | [rag-optimization.md](rag-optimization.md) | 评测驱动的 RAG 优化过程、前后指标对比与结论 | 研发 |
| 数据层到 RAG 操作手册 | [data-rag-operations.md](data-rag-operations.md) | 从 DuckDB 数据加载到年报切块、向量索引、检索与评测的完整操作步骤 | 研发、运维 |
| 数据源与口径 | [data-notes.md](data-notes.md) | AkShare 接口、财务字段、缺失值、东财限流与补数 | 数据开发、排查数据问题 |
| 数据加载日志与重试 | [data-load-log.md](data-load-log.md) | `logs.data_load_log`、状态、失败查询与重跑 | 运行数据任务的人 |
| 可观测性说明 | [observability.md](observability.md) | Trace 表结构、显式开启方式、工具审计持久化、Token/成本与延迟统计（P50/P95）查询命令 | 研发、运维 |
| 端到端评测说明 | [e2e/README.md](../app/eval/e2e/README.md) | 40 题金标集（含多年度趋势/时间口径/多轮）、runner、LLM Judge、指标口径与报告索引 | 研发、交付 |
| 检索评测说明 | [retrieval/README.md](../app/eval/retrieval/README.md) | 全库压测、运行口径评测与查询改写评测的评测集、执行器、报告版本与命令 | 研发、交付 |
| 最终评测报告 | [../app/eval/final_report.md](../app/eval/final_report.md) | 40 题最终指标、旧 23/新 17 对比、检索与查询改写评测、复现命令 | 研发、交付 |
| 历史评测报告 | [e2e/reports/report.md](../app/eval/e2e/reports/report.md) | 20 题阶段历史结论、四项指标与复盘 | 研发、交付 |
| 评测迭代记录 | [e2e/reports/iteration_report.md](../app/eval/e2e/reports/iteration_report.md) | 20 题阶段 v1~v5 版本演进、verify 与多公司对比修复复盘 | 研发 |
| MCP 适配层 | [mcp.md](mcp.md) | 可选 MCP 工具暴露、客户端配置与追加工具方式 | 研发 |
| API 服务说明 | [api.md](api.md) | FastAPI 骨架、启动方式、配置加载、`/health`、`/chat` SSE、请求守卫（校验/限流/超时/重试）、会话管理（`/sessions` 生命周期与 checkpointer 清理）与 `/ui` 聊天页面（流式草稿、Markdown 渲染、引用角标、原文弹窗与 PDF 下载） | 研发、运维 |
| 脚本说明 | [scripts/README.md](../scripts/README.md) | 生产入口、调试脚本、一次性探测脚本索引 | 研发、运维 |
| 项目文档索引 | [project-docs/README.md](project-docs/README.md) | ERD、PRD、企业交付文档入口 | 产品、交付 |
| 问题记录 | [project-docs/issues/README.md](project-docs/issues/README.md) | 开发中踩过的坑与解决方案 | 所有人 |

## 阅读路径

- **新手**：`architecture.md` → `data-notes.md` → `data-load-log.md`
- **编排层开发**：`architecture.md` → `agent-orchestration.md` → `tools.md`
- **工具层开发**：`architecture.md` → `tools.md` → `mcp.md`
- **评测**：`app/eval/e2e/README.md` → `app/eval/e2e/reports/report.md`
- **全流程操作**：`data-rag-operations.md`
- **数据问题**：`data-notes.md` → `data-load-log.md`
- **可观测/排查**：`observability.md` → `tools.md` → `agent-orchestration.md`
- **服务化/API**：`api.md` → `architecture.md` → `agent-orchestration.md`
- **交付**：`project-docs/README.md`
- **查历史坑**：`project-docs/issues/README.md`

## 维护规则

- 新增项目文档必须在本页加一行：中文标题、文件、一句话摘要、适合谁看。
- 文档职责尽量单一，避免同一份操作说明在多处重复维护。
- 企业交付用的 DOCX/PDF 体积大，不进入仓库，统一在 `project-docs/README.md` 登记外部路径。
