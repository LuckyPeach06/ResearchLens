# ResearchLens 交接文档

> 给新会话/新协作者：先读这份文档，再开始写代码。不要参考 HelloAgents 教程项目的代码结构。

## 1. 项目定位

**研镜 ResearchLens**：面向 A 股的投研分析 Agent。

目标用户：需要快速理解财报、公告、行业变化和投资机会的分析师。

核心场景：

- 诊股：某公司盈利质量、风险点、财报原文依据
- 选股：按财务条件筛选（ROE、PE、营收增速等）
- 市场洞察：行业/板块趋势与公告归纳
- 投资机会：因子筛选 + 简单回测

## 2. 目标岗位

蚂蚁集团 **Agent 研发工程师（金融智能方向）-财富**（上海/杭州）。

JD 核心要求：

- 投研类 Agent 架构
- Prompt Engineering / RAG（切块、混合检索、Re-ranking）
- Context Engineering（长短期记忆、上下文窗口）
- Tool-using / Function Calling
- Evaluation（质量、延迟、Token 成本、幻觉率）
- 后端微服务（高并发、稳定性、安全）
- 传统投研系统经验（因子、回测、风控）

## 3. 已确认的技术决策

| 决策 | 结论 | 原因 |
|---|---|---|
| 编排框架 | **LangGraph 1.x** | 需要状态图、checkpoint、HITL、流式 |
| 模型接入 | `langchain-openai` + DeepSeek 兼容端点 | 复用现有 `.env` |
| RAG | BM25 + Qdrant 向量 + RRF + Rerank | 对标 JD 的混合检索要求 |
| 结构化数据 | DuckDB | 轻量、单文件、适合 20–30 家公司 |
| 服务 | FastAPI | 流式 SSE、并发、易部署 |
| 评测 | 自建金标集 + LLM Judge + 指标 | JD 明确要求 |
| HelloAgents | 仅作学习参考，不进运行时 | 教学框架，缺少生产级编排 |
| LangGraph 学习方式 | **在项目中练手**，不单独系统学 | 用户决定 |

## 4. 目标架构

```text
UI (Gradio/FastAPI docs)
  → FastAPI (SSE)
  → LangGraph (router → planner → retrieve → act → verify → compose)
  → 工具层 (financials / metrics / screen / backtest / disclosure / export)
  → 数据层 (DuckDB 结构化 + Qdrant 向量 + BM25 稀疏)
  → 评测与可观测 (金标集 / Judge / Trace / Token / P95)
```

## 5. 范围与里程碑

MVP：

- 20 家 A 股公司，3 年数据
- 财报/公告 RAG（混合检索 + 重排 + 页码引用）
- 5 个工具：财务指标、筛选、公告检索、因子回测、Excel 导出
- 40 题评测
- FastAPI + 简单 UI

12 周计划（2026-11-29 起）：

| 周 | 任务 |
|---|---|
| W1 | 数据可行性：AkShare 行情/财务、巨潮公告、DuckDB 建表 |
| W2 | 数据管道 + 财报 PDF 解析/切块 |
| W3 | Qdrant 索引 + dense 检索 + 引用 |
| W4 | BM25 + RRF + Rerank |
| W5 | 工具层：财务指标、筛选、公告检索 |
| W6 | LangGraph 工作流：router/planner/retrieve/act |
| W7 | verify（数字回查/引用校验）+ compose |
| W8 | 评测集 40 题 + Judge + 指标 |
| W9 | Trace / Token / P95 看板 |
| W10 | FastAPI + SSE + UI |
| W11 | 回测工具 + 安全/注入测试 |
| W12 | benchmark、README、demo 视频、简历 |

## 6. 环境

- 项目目录：`D:\Work\ResearchLens`
- 推荐解释器：Windows `.venv`（Python 3.12.4）
- 依赖：`requirements.txt`
- 环境变量：`.env`（从 `.env.example` 复制，绝不提交）

## 7. 第一周任务

1. 跑通 `scripts/smoke_graph.py`（LangGraph 三节点）✅ 已完成
2. 跑通 `scripts/smoke_llm.py`（DeepSeek 调用）✅ 已完成
3. 用 AkShare 下载 5 家公司 3 年行情 + 财务数据（注意：`stock_zh_a_hist` 已改名 `stock_zh_a_hist_em`，见 `docs/data-notes.md`）
4. 建 DuckDB 表：`stock` / `price_daily` / `financial_report` / `metric`
5. 写第一个工具 `calc_metrics`，并用 pytest 测 3 个案例

## 8. 约束

- 不提交 `.env`、`.venv`、`data/`、评测输出
- 不复制 HelloAgents 教程代码
- 所有金融数字必须可追溯：工具结果或引用原文
- 评测指标如实记录，不造假
