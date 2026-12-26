# 研镜 ResearchLens

A 股投研分析 Agent：财报与公告 RAG、财务指标、因子回测、可评测的 LangGraph 工作流。

> 把财报、公告、行情和因子工具装进一个可评测的投研工作流，让分析师用自然语言完成诊股、选股、市场洞察和机会发现。

## 当前状态

- [x] 项目骨架与配置
- [x] 数据管道（AkShare 行情/财务、DuckDB、增量、质检）
- [x] 公告/年报 PDF 接入（巨潮）与结构感知切块
- [x] 混合检索 RAG（Embedding + Qdrant + BM25 + RRF + Rerank + 局部父块回填）
- [x] 检索评测（10 条评测集、对比报告、父子回填对比）
- [x] 工具层（财务查询 / 指标计算 / 条件筛选 / 公告检索 / 统一守卫 / Excel 导出）
- [x] LangGraph 编排层（checkpointer 短期记忆、router/planner/parse_params/retrieve/act/compose/verify、范围/合规前置判定与固定回复、重试闭环、Prompt 模板版本化、会话内记忆压缩）
- [x] 多轮对话演示脚本（`scripts/demo/demo_chat.py`）
- [ ] 因子回测工具（后续阶段）
- [x] 端到端评测（20 题金标集、LLM Judge、质量/延迟/Token/幻觉率指标与报告）
- [x] Trace 记录与工具审计持久化（W9，显式开启；demo/smoke 入口已接入）
- [x] LLM Token/成本统计（W9，按请求/节点；单价由环境变量配置）
- [x] P95 延迟统计（W9，端到端与节点级 P50/P95）
- [ ] 看板（W9，延后到 W10 页面阶段）
- [x] FastAPI 服务骨架（应用工厂、配置加载、`/health`、uvicorn 启动入口）
- [x] `/chat` SSE 流式接口（progress / answer / done / error、心跳与超时）
- [x] 请求守卫（Content-Type/请求体大小校验、按 IP 滑动窗口限流、首次进度前重试、超时预算）
- [x] 会话管理（`/sessions` 创建/列表/详情/删除、24h 闲置过期与 1000 上限淘汰、删除联动清理 checkpointer）
- [x] 简单 UI（`/ui` 纯文本聊天页：首页态 + 工作台态、会话列表、研究过程、引用与校验展示）

## 文档导航

- 项目文档入口：[docs/README.md](docs/README.md)
- 编排层说明：[docs/agent-orchestration.md](docs/agent-orchestration.md)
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
│   ├── agent/          # LangGraph 状态、图、节点、Prompt 与会话记忆
│   │   ├── nodes/      # router / planner / params / retrieve / act / compose / verify
│   │   ├── prompts/    # 版本化 Prompt 模板与命令行
│   │   ├── graph.py    # 工作流编排、checkpointer、重试路由
│   │   ├── memory.py   # 会话内滚动摘要与混合上下文压缩
│   │   ├── memory_context.py # token 预算、确定性截断与历史上下文格式化
│   │   └── state.py    # ResearchState 与 reducer
│   ├── tools/          # 金融工具、统一守卫与 Excel 导出
│   ├── rag/            # 切块、embedding、混合检索、重排
│   ├── data/           # AkShare/巨潮数据接入与 DuckDB
│   ├── eval/           # 评测：retrieval/ 检索评测与 reports/；e2e/ 端到端金标、runner、Judge、指标与报告
│   ├── observe/        # 可观测性：Trace、工具审计、Token/成本与 P95 延迟统计（W9）
│   ├── api/            # FastAPI 路由与守卫：/chat SSE、/sessions 会话管理、/ui 聊天页面、请求守卫（guard）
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

依赖统一维护在 `requirements.txt`；`pyproject.toml` 不重复声明依赖。

```bash
# 1. 创建虚拟环境（Windows）
python -m venv .venv
.venv\Scripts\activate

# 2. 安装依赖
pip install -r requirements.txt

# 3. 配置环境变量
copy .env.example .env
# 填写 LLM_API_KEY / QDRANT_* / EMBED_* 等

# 4. 离线测试（不访问真实 LLM/Qdrant/外部网络）
python -m pytest -q
python -m pytest tests/test_graph_e2e.py -q

# 5. 多轮对话演示（需要 .env、DuckDB、Qdrant/Embedding 与 LLM 可用）
python scripts/demo/demo_chat.py --verbose
python scripts/demo/demo_chat.py --interactive

# 6. 冒烟脚本
python scripts/smoke/smoke_graph.py   # 真实图流程：检索与 LLM 由 .env 决定，需要对应外部服务
python scripts/smoke/smoke_llm.py     # LLM 连通性测试，需要 LLM Key

# 7. 启动 FastAPI 服务骨架（离线可启动，不依赖外部服务）
uvicorn app.main:app --host 127.0.0.1 --port 8000
# 或：python -m app.main（读取 APP_HOST / APP_PORT）
# 健康检查：curl http://127.0.0.1:8000/health

# 8. /chat SSE 流式问答（真实调用 LLM / 检索 / DuckDB，需要外部服务可用）
curl -N -X POST http://127.0.0.1:8000/chat \
  -H "Content-Type: application/json" \
  -d '{"question": "贵州茅台 2024 年 ROE 是多少？"}'

# 9. 会话管理（会话 ID 即 /chat 的 thread_id；/chat 自动注册的会话同样可查）
curl -X POST http://127.0.0.1:8000/sessions \
  -H "Content-Type: application/json" \
  -d '{"title": "贵州茅台跟踪"}'
curl http://127.0.0.1:8000/sessions

# 10. 浏览器打开聊天页面（纯文本聊天：首页态 + 工作台态）
#   http://127.0.0.1:8000/ui
```

> MCP 是可选扩展点：普通运行不需要启动 MCP，也不需要安装 `requirements-mcp.txt`；需要让外部 MCP 客户端调用工具时再安装，见 [docs/mcp.md](docs/mcp.md)。

## 设计原则

1. 数字必须来自工具，不能来自 LLM 记忆。
2. 结论必须有引用：PDF 页码或结构化数据查询结果。
3. 工具调用必须过确定性护栏：参数校验、范围限制、超时、审计。
4. 每个节点可单独测试：检索、工具、编排分离。
