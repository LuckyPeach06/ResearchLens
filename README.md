# 研镜 ResearchLens

A 股投研分析 Agent：财报与公告 RAG、财务指标、因子回测、可评测的 LangGraph 工作流。

> 把财报、公告、行情和因子工具装进一个可评测的投研工作流，让分析师用自然语言完成诊股、选股、市场洞察和机会发现。

## 当前状态

- [x] 项目骨架与配置
- [x] LangGraph 最小工作流（plan → retrieve → answer，mock 数据）
- [x] 数据管道（AkShare 行情/财务、DuckDB、增量、质检）
- [x] 公告/年报 PDF 接入（巨潮）与结构感知切块
- [x] 混合检索 RAG（Embedding + Qdrant + BM25 + RRF + Rerank + 局部父块回填）
- [x] 检索评测（10 条评测集、对比报告、父子回填对比）
- [x] 工具层（财务查询 / 指标计算 / 条件筛选 / 公告检索 / 统一守卫 / Excel 导出）
- [ ] 因子回测工具（后续阶段）
- [ ] 端到端评测与 LLM Judge（评测看板待做）
- [ ] FastAPI 服务 + UI

## 文档导航

- 项目文档入口：[docs/README.md](docs/README.md)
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
│   ├── agent/          # LangGraph 状态与工作流
│   ├── tools/          # 金融工具、统一守卫与 Excel 导出
│   ├── rag/            # 切块、embedding、混合检索、重排
│   ├── data/           # AkShare/巨潮数据接入与 DuckDB
│   ├── eval/           # 金标集、评测 runner、指标
│   ├── observe/        # Trace、Token/延迟统计
│   ├── config.py       # 环境配置
│   └── main.py         # FastAPI 入口
├── scripts/            # 冒烟测试与数据脚本
├── tests/              # pytest
├── data/               # 本地数据（gitignore）
└── docs/               # 架构、数据与项目文档（project-docs/）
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

# 4. 冒烟测试（不需要网络）
python scripts/smoke_graph.py

# 5. 冒烟测试（需要 LLM Key）
python scripts/smoke_llm.py
```

> MCP 是可选扩展点：普通运行不需要启动 MCP，也不需要安装 `requirements-mcp.txt`；需要让外部 MCP 客户端调用工具时再安装，见 [docs/mcp.md](docs/mcp.md)。

## 设计原则

1. 数字必须来自工具，不能来自 LLM 记忆。
2. 结论必须有引用：PDF 页码或结构化数据查询结果。
3. 工具调用必须过确定性护栏：参数校验、范围限制、超时、审计。
4. 每个节点可单独测试：检索、工具、编排分离。
