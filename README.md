# 研镜 ResearchLens

A 股投研分析 Agent：财报与公告 RAG、财务指标、因子回测、可评测的 LangGraph 工作流。

> 把财报、公告、行情和因子工具装进一个可评测的投研工作流，让分析师用自然语言完成诊股、选股、市场洞察和机会发现。

## 当前状态

- [x] 项目骨架与配置
- [x] 数据管道（AkShare 行情/财务、DuckDB、增量、质检）
- [x] 公告/年报 PDF 接入（巨潮）与结构感知切块
- [x] 混合检索 RAG（Embedding + Qdrant + BM25 + RRF + Rerank + 局部父块回填）
- [x] 查询改写（规则补全/口语术语扩展/复合问题拆子查询、可选 LLM 改写防漂移校验、进程内缓存；模糊问法对比评测 Top3 75.0% → 100.0%）
- [x] 检索评测（10 条清晰问法 + 12 条模糊问法评测集、对比报告、父子回填对比）
- [x] 工具层（财务查询 / 指标计算 / 条件筛选 / 公告检索 / 统一守卫 / Excel 导出）
- [x] LangGraph 编排层（checkpointer 短期记忆、router/planner/parse_params/retrieve/act/compose/verify、范围/合规前置判定与固定回复、重试闭环、Prompt 模板版本化、会话内记忆压缩）
- [x] 多轮对话演示脚本（`scripts/demo/demo_chat.py`）
- [x] 因子与回测（动量/价值/质量因子计算、月度调仓向量化回测、收益/回撤/Sharpe 与沪深300基准对比；Agent 支持回测与因子问答）
- [x] 端到端评测（23 题金标集：诊股/选股/公告/对比各 5 题 + 回测 3 题；LLM Judge、质量/延迟/Token/幻觉率指标与报告）
- [x] Trace 记录与工具审计持久化（W9；支持 invoke / stream / astream / ainvoke 入口、并发安全、FastAPI `/chat` 默认开启与 `cleanup` 保留清理；demo/smoke 入口已接入）
- [x] LLM Token/成本统计（W9，按请求/节点；单价由环境变量配置）
- [x] P95 延迟统计（W9，端到端与节点级 P50/P95）
- [ ] 看板（W9，延后到 W10 页面阶段）
- [x] FastAPI 服务骨架（应用工厂、配置加载、`/health`、uvicorn 启动入口）
- [x] `/chat` SSE 流式接口（progress / reset / delta / answer / done / error、逐字正文草稿与最终校验答案、心跳与超时）
- [x] 请求守卫（Content-Type/请求体大小校验、按 IP 滑动窗口限流、首次进度前重试、超时预算）
- [x] 范围/合规前置判定与固定回复（寒暄 / 非投研 / 买卖建议拦截；拼音/低信号输入拦截与低相关检索分数过滤）
- [x] 用户管理与持久化（账号密码注册/登录/退出，首个注册用户为管理员，管理员用户增删改查，用户间会话隔离；SQLite `data/app_state.db` 保存用户、令牌、会话与多轮上下文，重启后恢复）
- [x] 会话管理（`/sessions` 创建/列表/详情/删除，默认 30 天空闲过期、每用户最多 1000 个；删除/淘汰联动清理 checkpointer；历史消息保存引用元信息）
- [x] 简单 UI（`/ui`：首页态 + 工作台态、右侧用户气泡、安全 Markdown 渲染、侧栏会话日期、会话列表/搜索、研究过程、引用与校验展示）
- [x] 跨会话长期记忆（用户偏好 + 历史分析摘要，按用户隔离存 SQLite；显式“记住/忘记/清空”指令、成功回答自动保存分析摘要、compose:v9 注入且仅作上下文不作数字证据；`/memory` 查看/新增/删除/清空 API）
- [x] 参考文献与原文（按公司分组的引用卡片、正文 `[n]` 角标、原页图片 / 提取文本悬浮弹窗、PDF 预览与下载）
- [x] 安全与输入校验（Prompt 注入 / 越权 / 引用伪造离线测试；问题不可见字符与未知字段白名单；错误文本密钥脱敏；`scripts/check_secrets.py` 密钥扫描；`scripts/load_test.py` 离线并发限流压测）

## 文档导航

- 项目文档入口：[docs/README.md](docs/README.md)
- 编排层说明：[docs/agent-orchestration.md](docs/agent-orchestration.md)
- 跨会话长期记忆：[docs/memory.md](docs/memory.md)
- 可观测性说明：[docs/observability.md](docs/observability.md)
- API 服务说明：[docs/api.md](docs/api.md)
- 脚本说明：[scripts/README.md](scripts/README.md)

## 技术栈

- 编排：LangGraph 1.x
- 模型：DeepSeek（OpenAI 兼容接口）/ `langchain-openai`
- 向量：Qdrant Cloud
- Embedding：阿里云 DashScope `text-embedding-v4`
- 结构化数据：DuckDB + pandas
- 导出：openpyxl（Excel 导出）
- 服务：FastAPI + Uvicorn
- 评测：pytest + 自建金标集 + LLM Judge

## 目录

```text
ResearchLens/
├── app/
│   ├── agent/          # LangGraph 状态、图、节点、Prompt 与会话/长期记忆
│   │   ├── nodes/      # router / planner / params / retrieve / act / compose / verify
│   │   ├── prompts/    # 版本化 Prompt 模板与命令行
│   │   ├── graph.py    # 工作流编排、checkpointer、重试路由
│   │   ├── memory.py   # 会话内滚动摘要与混合上下文压缩
│   │   ├── memory_context.py # token 预算、确定性截断与历史上下文格式化
│   │   └── state.py    # ResearchState 与 reducer
│   ├── tools/          # 金融工具、统一守卫与 Excel 导出
│   ├── rag/            # 切块、embedding、混合检索、重排、查询改写
│   ├── data/           # AkShare/巨潮数据接入与 DuckDB
│   ├── eval/           # 评测：retrieval/ 检索评测与 reports/；e2e/ 端到端金标、runner、Judge、指标与报告
│   ├── observe/        # 可观测性：Trace、工具审计、Token/成本与 P95 延迟统计（W9）
│   ├── api/            # FastAPI 路由与守卫：/chat SSE、/sessions 会话、/auth 登录、/admin 用户管理、/memory 长期记忆、/reports 原文与下载、/ui 聊天页面、请求守卫（guard）
│   ├── storage/        # SQLite 应用状态库（用户 / 登录令牌 / 会话元数据与多轮上下文 / 长期记忆）
│   ├── common/         # 公共参数校验与错误文案
│   ├── llm.py          # LLM 统一调用封装
│   ├── mcp_server.py   # 可选 MCP 适配层
│   ├── config.py       # 环境配置
│   └── main.py         # FastAPI 应用入口（应用工厂、配置加载、/health、uvicorn 启动）
├── scripts/            # 生产脚本（顶层）及 demo/、smoke/、debug/、probes/ 子目录
├── tests/              # pytest
├── data/               # 本地数据（gitignore）
└── docs/               # 架构、编排层、数据与项目文档（project-docs/）
```

## 快速开始

依赖统一维护在 `requirements.txt`；`pyproject.toml` 不重复声明依赖。运行本项目需要 **Python ≥ 3.12**。

### 1. 安装依赖

推荐用启动脚本一键创建虚拟环境并安装依赖（Git Bash / WSL / Linux / macOS）：

```bash
bash scripts/run.sh --setup
```

Windows PowerShell / CMD 也可手动执行：

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

依赖包括 FastAPI / Uvicorn、LangGraph / langchain-openai、DuckDB / pandas、pdfplumber、Qdrant 客户端、pytest 等；MCP 适配层是可选扩展，不需要安装 `requirements-mcp.txt` 也不影响主项目启动（见 [docs/mcp.md](docs/mcp.md)）。

### 2. 配置 `.env`

`.env` 是唯一的密钥位置（不提交 git）。首次运行可直接从示例复制：

```bash
cp .env.example .env
```

必须了解的环境变量（其余字段及默认值见 `.env.example` 与 [docs/api.md](docs/api.md#2-配置加载)）：

| 分类 | 变量 | 说明 |
|---|---|---|
| 必填（使用 `/chat`） | `LLM_API_KEY`、`LLM_BASE_URL`、`LLM_MODEL_ID` | DeepSeek OpenAI 兼容端点与模型 |
| 必填（使用 `/chat`） | `EMBED_API_KEY`、`EMBED_BASE_URL`、`EMBED_MODEL` | 阿里云 DashScope Embedding |
| 必填（使用 `/chat`） | `QDRANT_URL`、`QDRANT_API_KEY`、`QDRANT_COLLECTION` | Qdrant 向量库 |
| 可选 | `RERANK_API_KEY`、`RERANK_BASE_URL`、`RERANK_MODEL` | Rerank 重排，Key 为空时回退 `EMBED_API_KEY` |
| 服务 | `APP_HOST`、`APP_PORT`、`APP_DB_PATH` | 监听地址/端口（默认 `127.0.0.1:8000`）、SQLite 状态库（默认 `data/app_state.db`） |
| 可选 | `NETWORK_PREFER_IPV4` | 本机 IPv6 出口不通导致外部调用很慢时设为 `true`，只让本项目 HTTP 客户端优先走 IPv4 |
| 可选 | `LLM_INPUT_PRICE_PER_1M`、`LLM_OUTPUT_PRICE_PER_1M` | Token 成本统计单价（元/百万 token） |

> `.env` 全部留空也可以启动服务：应用创建不访问 LLM / Qdrant / DuckDB，`/health`、`/ui` 离线可用；只有调用 `/chat`、查看年报原文/下载时才需要对应的外部服务与本地数据（`data/`）。

### 3. 检查环境并启动服务

```bash
# 仅检查环境（Python 版本、依赖、.env、data 目录），不启动服务
bash scripts/run.sh --check

# 启动服务（默认读取 .env 的 APP_HOST / APP_PORT，未配置为 127.0.0.1:8000）
bash scripts/run.sh

# 开发热重载 / 指定端口
bash scripts/run.sh --reload
bash scripts/run.sh --host 127.0.0.1 --port 8080
```

Windows PowerShell 等价命令（不经过 `run.sh`）：

```powershell
.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000
# 健康检查：Invoke-RestMethod http://127.0.0.1:8000/health
```

启动成功后：

- 聊天页面：<http://127.0.0.1:8000/ui>（首次打开显示登录页，点「立即注册」创建账号；**第一个注册的账号自动成为管理员**，可在 `/docs` 调用 `/admin/users` 增删改查用户）
- 接口文档：<http://127.0.0.1:8000/docs>
- 健康检查：<http://127.0.0.1:8000/health>
- 本地状态库：默认 `data/app_state.db`（保存用户、登录令牌、会话与消息历史，重启不丢）

### 4. 离线测试与演示脚本

```bash
# 离线测试（不访问真实 LLM/Qdrant/外部网络）
python -m pytest -q
python -m pytest tests/test_graph_e2e.py -q

# 冒烟脚本（需要对应外部服务与 .env）
python scripts/smoke/smoke_llm.py     # LLM 连通性
python scripts/smoke/smoke_graph.py   # 真实图流程

# 多轮对话演示（需要 .env、DuckDB、Qdrant/Embedding 与 LLM）
python scripts/demo/demo_chat.py --verbose
python scripts/demo/demo_chat.py --interactive
```

### 常见问题

- **提示未找到 `.venv` 或缺少依赖**：运行 `bash scripts/run.sh --setup`；Windows PowerShell 按第 1 步手动创建虚拟环境并 `pip install -r requirements.txt`。
- **首次启动没有 `.env`**：`run.sh` 会自动从 `.env.example` 复制一份并提示；`/health` 与 `/ui` 可离线使用，`/chat` 需填好 LLM / Embedding / Qdrant。
- **端口被占用**：用 `bash scripts/run.sh --port 8080` 换端口，或用 `APP_PORT=8080`。
- **`/chat` 很慢或外部调用超时**：若本机 IPv6 出口不通，在 `.env` 设置 `NETWORK_PREFER_IPV4=true`。
- **想看诊断信息**：运行 `bash scripts/run.sh --check`。

## 设计原则

1. 数字必须来自工具，不能来自 LLM 记忆。
2. 结论必须有引用：PDF 页码或结构化数据查询结果。
3. 工具调用必须过确定性护栏：参数校验、范围限制、超时、审计。
4. 每个节点可单独测试：检索、工具、编排分离。
