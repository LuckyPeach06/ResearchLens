# 研镜 ResearchLens

A 股投研分析 Agent：财报与公告 RAG、结构化财务指标、多年度趋势分析、因子回测与可评测的 LangGraph 工作流。

> 把财报、公告、行情和投研工具装进一个可评测的工作流，让分析师用自然语言完成诊股、选股、公告检索、多年度趋势与机会发现。

## 项目定位

ResearchLens 面向 A 股投研分析场景，当前数据覆盖 **20 家股票池公司**、**2020 年至今行情/财务**与 **2020~2025 年年报（120 份，41,546 个 chunks）**。系统强调三条原则：

1. **数字来自工具**：财务指标、趋势统计与回测结果由结构化工具从 DuckDB 实时计算，不依赖模型记忆；
2. **结论可追溯**：公告/年报事实来自混合检索，引用可回溯到 `doc_id + page`，回答经过数字与引用确定性校验；
3. **能力可评测**：检索、查询改写、端到端问答均有版本化评测集与可复现报告。

## 核心能力

- **数据层**
  - DuckDB：`stock`（20 家）、`price_daily`（2020 至今，33,705 行）、`index_daily`（沪深300，2020 至今，1,693 行）、`financial_report`（2020Q1~2026Q3，27 期/家，540 行）、`logs`（数据加载日志、Trace、工具 span、LLM 用量）
  - SQLite `data/app_state.db`：用户、登录令牌、会话元数据与多轮上下文快照、跨会话长期记忆
  - 文件语料：`data/pdfs`（120 份年报 PDF + sidecar，约 613MB）、`data/chunks`（120 个 JSONL，41,546 chunks）
- **检索与 RAG**
  - 年报 PDF 按页抽取、结构感知切块、Chunk Header 增强、局部父块回填
  - Dense（DashScope `text-embedding-v4`，1024 维，Qdrant）+ BM25（jieba 金融词典/停用词，进程级索引缓存）+ RRF 融合 + DashScope Rerank
  - 查询改写：规则补全/口语术语扩展/多子查询拆解、可选 LLM 改写防漂移、LRU+TTL 缓存
  - 多年度检索（按年升序、每年 Top3、每年保底 1 条后剩余名额按 rerank 分数全局选择、总量与调用预算控制）与多公司检索合并
- **工具层**
  - `get_financials`、`calc_metrics`、`calc_metrics_series`（多年度序列/变化/方向/均值/高低点/CAGR）
  - `screen_stocks`、`search_disclosures`、`calc_factors`、`calc_factor_panel`、`run_factor_backtest`、`export_excel`
  - 统一 `tool_guard`：参数绑定校验、超时、异常归一、审计日志、Trace 工具 span
- **Agent 编排（LangGraph）**
  - `prepare_turn → route_after_prepare_turn → router → plan → parse_params → retrieve → act → compose → verify`
  - 长期记忆指令与范围/合规问题走 `direct_reply` 固定回复；选股/回测/因子等无检索计划自动跳过 `retrieve`；verify 失败可回退 `retrieve`/`act` 重试（最多 2 次）
  - 多公司对比按公司展开工具步骤与检索；多年度趋势问题使用 `calc_metrics_series`；多轮追问继承上下文实体
  - 会话内滚动摘要压缩 + checkpointer；跨会话长期记忆（用户偏好/分析摘要，SQLite 按用户隔离）
  - Prompt 注册表与版本管理：当前默认 `compose:v11`（保留 v1~v10）、`router:v2`、`memory_summary:v1`
- **服务与界面**
  - FastAPI：`/chat` SSE（`start/progress/reset/delta/answer/done/error`，逐字正文草稿 + 最终答案）、`/auth`、`/admin`、`/sessions`、`/memory`、`/reports`、`/ui`、`/health`
  - 本地账号密码注册/登录（PBKDF2 哈希、Cookie + SHA-256 令牌）、管理员用户管理、首个注册用户为管理员
  - `/ui` 聊天页面：首页/工作台、会话分组列表与搜索、研究过程、逐字流式展示、Markdown 渲染、正文引用角标、参考文献卡片、年报原文页图片/文本悬浮查看与 PDF 预览/下载
- **可观测与评测**
  - Trace（`logs.trace_run` / `logs.trace_span`）、工具审计、LLM Token/成本（`logs.llm_usage`）、端到端与节点级 P50/P95 延迟统计
  - 端到端评测 40 题（runner 支持多轮同 thread → LLM Judge → quality/latency/token/hallucination 指标与按类别统计）
  - 检索评测（全库压测：dense/bm25/hybrid/rerank + 父子回填）、运行口径检索评测（parse_params → retrieve，28 题）、查询改写对比评测（baseline/rewritten/merged）

## 架构概览

```text
用户 / API 客户端（/ui、REST、可选 MCP）
        │
        ▼
FastAPI 服务层（/chat SSE、/auth、/sessions、/memory、/reports、/ui、请求守卫）
        │
        ▼
LangGraph Agent 编排层
  prepare_turn → router → plan → parse_params
        → retrieve（按计划可选：查询改写 + 多年度/多公司混合检索）
        → act（tool_guard 执行工具）
        → compose（compose:v11 + LLM/stream_llm）
        → verify（数字回查 + 引用校验，失败重试 ≤2 次）
        │
        ├── 工具层：财务/指标/趋势/筛选/因子/回测/导出
        ├── 检索层：BM25 + Qdrant Dense + RRF + Rerank
        └── 数据层：DuckDB（业务/日志）+ SQLite（用户/会话/长期记忆）+ PDF/chunks + Qdrant
```

详细分层、数据模型、节点职责与工具接口见 [docs/architecture.md](docs/architecture.md)、[docs/agent-orchestration.md](docs/agent-orchestration.md)、[docs/tools.md](docs/tools.md)。

## 文档导航

- 项目文档入口：[docs/README.md](docs/README.md)
- 系统架构：[docs/architecture.md](docs/architecture.md)
- Agent 编排与 Prompt：[docs/agent-orchestration.md](docs/agent-orchestration.md)
- 工具接口与口径：[docs/tools.md](docs/tools.md)
- 数据与 RAG 操作：[docs/data-rag-operations.md](docs/data-rag-operations.md)
- 跨会话长期记忆：[docs/memory.md](docs/memory.md)
- 可观测性：[docs/observability.md](docs/observability.md)
- API 服务：[docs/api.md](docs/api.md)
- 端到端评测说明：[app/eval/e2e/README.md](app/eval/e2e/README.md)
- 检索评测说明：[app/eval/retrieval/README.md](app/eval/retrieval/README.md)
- 最终评测报告：[app/eval/final_report.md](app/eval/final_report.md)
- 脚本说明：[scripts/README.md](scripts/README.md)

## 技术栈

- 编排：LangGraph / langchain-core / langchain-openai
- 模型：DeepSeek（OpenAI 兼容接口，默认 `deepseek-v4-flash`）
- Embedding / Rerank：阿里云 DashScope `text-embedding-v4` / text-rerank
- 向量库：Qdrant Cloud（1024 维 Cosine）
- 结构化数据：DuckDB + pandas
- 应用状态：SQLite（标准库 `sqlite3`）
- 服务：FastAPI + Uvicorn
- 导出：openpyxl
- 评测：pytest + 版本化金标集 + LLM Judge + 指标汇总

## 目录

```text
ResearchLens/
├── app/
│   ├── agent/          # LangGraph 状态、图、节点、Prompt、流式与记忆
│   │   ├── nodes/      # router / planner / params / retrieve / act / compose / verify / direct_reply
│   │   ├── prompts/    # 版本化 Prompt 模板与命令行
│   │   ├── graph.py    # 工作流编排、checkpointer、重试路由
│   │   ├── memory.py   # 会话内滚动摘要与混合上下文压缩
│   │   ├── memory_context.py # token 预算、截断与历史格式化
│   │   ├── long_term_memory.py # 偏好/分析摘要长期记忆
│   │   ├── streaming.py # 答案流上下文（reset / delta）
│   │   └── state.py    # ResearchState 与 reducer
│   ├── tools/          # 财务/指标/趋势/筛选/因子/回测/导出工具与 tool_guard
│   ├── rag/            # 切块、embedding、向量库、BM25、混合检索、重排、查询改写、索引
│   ├── data/           # 行情/财务/指数/年报数据接入与 DuckDB
│   ├── storage/        # SQLite 应用状态库与长期记忆存储
│   ├── eval/           # retrieval/ 检索评测；e2e/ 端到端金标、runner、Judge、指标与结果；final_report.md 最终评测报告
│   ├── observe/        # Trace、Token/成本、P95 延迟统计
│   ├── api/            # FastAPI 路由、请求守卫与静态聊天页面
│   ├── common/         # 公共参数校验、错误文案与网络工具
│   ├── llm.py          # LLM 统一调用（invoke_llm / stream_llm）
│   ├── mcp_server.py   # 可选 MCP stdio 适配层
│   ├── config.py       # 环境配置
│   └── main.py         # FastAPI 应用入口
├── scripts/            # 数据下载/质检/切块/索引/演示/冒烟/压测脚本
├── tests/              # pytest（离线测试，不访问真实外部服务）
├── data/               # 本地数据（gitignore）
└── docs/               # 架构、编排、工具、数据、记忆、API、可观测性与问题记录
```

## 快速开始

运行本项目需要 **Python ≥ 3.12**。依赖统一维护在 `requirements.txt`；`pyproject.toml` 不重复声明依赖。

### 1. 安装依赖

推荐使用启动脚本（Git Bash / WSL / Linux / macOS）：

```bash
bash scripts/run.sh --setup
```

Windows PowerShell / CMD 也可手动执行：

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

可选 MCP 适配层依赖单独维护在 `requirements-mcp.txt`，不安装也不影响主项目启动。

### 2. 配置 `.env`

`.env` 是唯一密钥位置（不提交 git）。首次运行可直接从示例复制：

```bash
cp .env.example .env
```

主要环境变量（完整字段与默认值见 `.env.example` 和 [docs/api.md](docs/api.md#2-配置加载)）：

| 分类 | 变量 | 说明 |
|---|---|---|
| LLM | `LLM_API_KEY`、`LLM_BASE_URL`、`LLM_MODEL_ID` | DeepSeek OpenAI 兼容端点与模型 |
| Embedding | `EMBED_API_KEY`、`EMBED_BASE_URL`、`EMBED_MODEL` | 阿里云 DashScope Embedding |
| 向量库 | `QDRANT_URL`、`QDRANT_API_KEY`、`QDRANT_COLLECTION` | Qdrant Cloud 集合配置 |
| Rerank | `RERANK_API_KEY`、`RERANK_BASE_URL`、`RERANK_MODEL` | Rerank 重排；Key 为空回退 `EMBED_API_KEY` |
| 服务 | `APP_HOST`、`APP_PORT`、`APP_DB_PATH` | 监听地址/端口（默认 `127.0.0.1:8000`）、SQLite 状态库（默认 `data/app_state.db`） |
| 可选 | `NETWORK_PREFER_IPV4` | 本机 IPv6 不通导致外部调用很慢时设为 `true` |
| 可选 | `LLM_INPUT_PRICE_PER_1M`、`LLM_OUTPUT_PRICE_PER_1M` | Token 成本统计单价（元/百万 token） |

> `.env` 全部留空也可以启动服务：应用创建不访问 LLM / Qdrant / DuckDB，`/health` 与 `/ui` 离线可用；只有调用 `/chat`、查看年报原文/下载时才需要对应的外部服务与本地数据。

### 3. 准备本地数据（首次运行）

完整操作说明见 [docs/data-rag-operations.md](docs/data-rag-operations.md)。下面是 20 家公司 2020 年至今数据的完整生成流程，可在项目根目录按顺序执行：

```bash
# 1) 下载 20 家股票基础信息、2020 至今行情与财务到 DuckDB
.venv/Scripts/python.exe scripts/download_data.py \
  --limit 0 --price-start 20200101 --price-full --financial-start 20200101 \
  --skip-eastmoney --sleep 0.2

# 2) 补录沪深300基准指数（2020 至今）
.venv/Scripts/python.exe scripts/download_index.py --index-code 000300 --start 20200101 --full

# 3) 财务数据质检
.venv/Scripts/python.exe scripts/check_data.py

# 4) 可选：补齐 stock 缺失的上市日期等字段
.venv/Scripts/python.exe scripts/backfill_stock_info.py --all

# 5) 下载 20 家 2020~2025 年报并切块（PDF + chunks JSONL）
CODES="600519 000858 600887 300750 601012 002594 600276 000333 000651 600900 601600 600028 601857 002415 600050 601088 600309 002475 688981 000725"
for year in 2020 2021 2022 2023 2024 2025; do
  .venv/Scripts/python.exe scripts/build_chunks.py --codes $CODES --year $year
done

# 6) 重建 Qdrant 向量索引（会调用 Embedding；已有集合可先 recreate）
.venv/Scripts/python.exe -c "from app.rag.vector_store import ensure_collection; from app.rag.indexer import index_jsonl_files; print(ensure_collection(recreate=True)); print(index_jsonl_files())"
```

预期结果：DuckDB 覆盖 20 家公司（每家财务 27 期、行情自 2020-01-02 起），年报 PDF 120 份、chunks 约 41,546 个，Qdrant 点数 41,546。

> 数据下载与 Embedding 需要外部网络/API；若只想先启动服务看页面，可跳过本步骤，直接运行 `/health`、`/ui` 与离线测试。

### 4. 启动服务

```bash
# 仅检查环境（Python 版本、依赖、.env、data 目录），不启动服务
bash scripts/run.sh --check

# 启动服务（默认读取 .env 的 APP_HOST / APP_PORT，未配置为 127.0.0.1:8000）
bash scripts/run.sh

# 开发热重载 / 指定端口
bash scripts/run.sh --reload
bash scripts/run.sh --host 127.0.0.1 --port 8080
```

Windows PowerShell 等价命令：

```powershell
.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

启动后：

- 聊天页面：<http://127.0.0.1:8000/ui>（首次打开显示登录页，点「立即注册」；第一个注册的账号自动成为管理员）
- 接口文档：<http://127.0.0.1:8000/docs>
- 健康检查：<http://127.0.0.1:8000/health>
- 应用状态库：默认 `data/app_state.db`（用户、令牌、会话与上下文、长期记忆；重启不丢）

### 5. 离线测试、演示与评测

```bash
# 全量离线测试（不访问真实 LLM/Qdrant/外部网络）
.venv/Scripts/python.exe -m pytest -q

# 离线并发限流压测（进程内假图 + 临时 SQLite）
.venv/Scripts/python.exe scripts/load_test.py

# 端到端 40 题评测（真实检索/LLM，依次执行）
.venv/Scripts/python.exe -m app.eval.e2e.runner
.venv/Scripts/python.exe -m app.eval.e2e.judge
.venv/Scripts/python.exe -m app.eval.e2e.metrics

# 检索与查询改写评测（真实 Embedding/Rerank/Qdrant）
.venv/Scripts/python.exe -m app.eval.retrieval.runner
.venv/Scripts/python.exe -m app.eval.retrieval.runtime_runner
.venv/Scripts/python.exe -m app.eval.retrieval.query_transform_eval

# 演示 / 冒烟（需要 .env 与本地数据）
.venv/Scripts/python.exe scripts/demo/demo_chat.py --verbose
.venv/Scripts/python.exe scripts/demo/demo_chat.py --interactive
```

### 常见问题

- **提示未找到 `.venv` 或缺少依赖**：运行 `bash scripts/run.sh --setup`，或按第 1 步手动创建虚拟环境并安装依赖。
- **首次启动没有 `.env`**：`run.sh` 会自动复制 `.env.example`；`/health` 与 `/ui` 可离线使用，`/chat` 需填好 LLM / Embedding / Qdrant。
- **`/chat` 报未检索到数据/无引用**：确认已完成第 3 步数据准备，且 Qdrant 集合已建立并写入向量。
- **首次检索较慢**：BM25 首次构建 41,546 chunks 索引约需数十秒，之后进程内缓存命中会恢复到正常速度。
- **外部调用超时**：若本机 IPv6 出口不通，在 `.env` 设置 `NETWORK_PREFER_IPV4=true`。
- **端口被占用**：用 `bash scripts/run.sh --port 8080` 或设置 `APP_PORT=8080`。

## 评测结果

最终评测报告见 [app/eval/final_report.md](app/eval/final_report.md)。当前代码实现（Compose v11 / Router v2 / Judge v1）的最终端到端 40 题结果（`e2e_results_v12.json` / `judge_results_v9.json` / `metrics_v9.json`）：

| 指标 | 结果 |
|---|---:|
| 执行成功率 | 40 / 40（100%） |
| 平均加权总分（0-100） | **96.90** |
| 合格率（加权 ≥ 80 且正确性 ≥ 4） | **40 / 40（100%）** |
| 正确性 / 完整性 / 引用均分（0-5） | 4.90 / 4.80 / 4.78 |
| 延迟：平均 / P50 / P95 | 23.5s / 17.1s / 66.9s |
| Token 总量 / 每题平均 | 312,505 / 7,813 |
| 幻觉率（verify 未通过） | **0.0%（0 / 40）** |

- 原有 23 题平均 95.65、新增 17 题平均 98.59，均全部合格；
- 按类别：选股 100.00、对比 97.25、公告 97.14、诊股 96.43、回测 89.33；
- 检索评测（全库开放检索压力测试，10 条清晰问法）：rerank Top1 60% / Top3 100% / MRR 78.3%；查询改写（12 条模糊问法）：Top1 16.7%→66.7%、Top3 25.0%→91.7%、MRR 21.5%→79.9%；
- 运行口径检索评测（28 条，parse_params → retrieve）：解析正确率公司 100% / 年份 100%，单公司单年 Top1 86.4% / Top3 100% / MRR 92.4%，多年度逐年覆盖率 91.7%，多公司覆盖率 100%，总体检索通过率与完整通过率均为 96.4%（27/28，仅 r23 多年度题未通过）；
- 详细版本说明、复现命令与局限见 [app/eval/e2e/README.md](app/eval/e2e/README.md) 与 [app/eval/final_report.md](app/eval/final_report.md)。

## 已知边界

- 当前为单机本地部署：SQLite + 本地 DuckDB + Qdrant Cloud；限流、会话、长期记忆为单进程实现，多 worker/分布式共享尚未实现。
- 可观测性看板/前端可视化页面尚未实现（当前通过 Trace/Usage/Latency CLI 与评测报告查看）。
- MCP 适配层当前只注册 `get_financials`、`calc_metrics` 两个只读工具，其余工具仅进程内可用。
- 工具步骤之间按相互独立调用处理，暂不做依赖级联跳过。
- 检索评测：全库压测集仍为 10 条清晰问法；运行口径评测集已扩充到 28 条（覆盖 20 家公司、2020~2025 年、多年度、多公司与模糊问法），简称解析已补齐；剩余已知短板是 r23 长江电力多年度题的 2022、2023 年漏检。

## 设计原则

1. 数字必须来自工具，不能来自模型记忆。
2. 公告事实必须有引用：PDF 页码或结构化数据查询结果。
3. 工具调用必须经过确定性护栏：参数校验、范围限制、超时、审计。
4. 节点可单独测试：检索、工具、编排、校验职责分离。
5. 密钥只放在 `.env`，代码/文档/日志/测试不写入真实密钥。
