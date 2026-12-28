# 脚本说明

## 生产入口

| 脚本 | 用途 |
|---|---|
| `run.sh` | 一键启动脚本（Git Bash / Linux / macOS）：`--setup` 创建 `.venv` 并安装依赖、`--check` 检查环境、`--reload` 热重载、`--host/--port` 指定监听地址；默认启动 FastAPI 服务并自动从 `.env.example` 复制缺失的 `.env` |
| `download_data.py` | 批量下载行情与财务，写 `stock` / `price_daily` / `financial_report`，并写 `logs.data_load_log` |
| `download_index.py` | 补录/增量下载基准指数（默认沪深300 `000300`）日线，写 `index_daily` |
| `check_data.py` | 数据质检：会计恒等式、毛利率硬区间、负毛利提示 |
| `check_secrets.py` | 密钥扫描：检查代码/文档/测试中疑似 API Key、私钥、JWT，以及 `.env` 是否被 Git 误跟踪 |
| `load_test.py` | 离线 API 并发压测与限流验证：进程内假图 + ASGI 并发请求，输出 QPS、延迟分位、状态码分布与 429/Retry-After 检查 |
| `backfill_stock_info.py` | 补齐 `stock` 缺失字段：交易所上市日期、财报总股本、股票池名称/行业 |
| `download_disclosure.py` | 下载单份公告 PDF，校验文件并写同名 JSON 元数据；支持补充公司简称、年报年度 |
| `build_chunks.py` | 批量查询巨潮年报、下载 PDF、结构感知切块，输出 `data/chunks/*.jsonl`；失败隔离写入 `failures.json` |
| `export_chunks.py` | 从单份 PDF 和 sidecar 元数据重新导出 chunk JSONL |
| `backfill_qdrant_payload.py` | 为已有 Qdrant point 回填 `company_name` / `report_year` payload（不重算向量）；支持 `--dry-run` |
| `run_mcp_server.py` | 可选 MCP 适配层 stdio 启动入口；普通项目运行不需要启动 MCP，需先安装 `requirements-mcp.txt` |

常用命令：

```bash
python scripts/download_data.py --skip-eastmoney
python scripts/download_index.py --index-code 000300 --end 20261211
python scripts/check_data.py
python scripts/check_secrets.py
python scripts/load_test.py
python scripts/backfill_stock_info.py --all
python scripts/build_chunks.py
```

## API 服务

```bash
# 推荐：一键启动脚本（首次先 --setup 安装依赖；--check 可只检查环境）
bash scripts/run.sh --setup
bash scripts/run.sh --check
bash scripts/run.sh
bash scripts/run.sh --reload --port 8080

# 也可以直接启动 FastAPI 服务（/health、/chat SSE、/sessions 会话管理、/ui 聊天页面、请求守卫）；配置见 docs/api.md
uvicorn app.main:app --host 127.0.0.1 --port 8000
python -m app.main
# 浏览器打开 http://127.0.0.1:8000/ui（首次先注册/登录，首个注册用户为管理员）

# SSE 流式问答（需要真实 LLM / 检索 / DuckDB 可用，且需要登录 Cookie）
curl -N -c cookies.txt -X POST http://127.0.0.1:8000/auth/login \
  -H "Content-Type: application/json" -d '{"username": "admin", "password": "你的密码"}'
curl -N -b cookies.txt -X POST http://127.0.0.1:8000/chat \
  -H "Content-Type: application/json" \
  -d '{"question": "贵州茅台 2024 年 ROE 是多少？"}'

# 会话管理：创建 / 列表 / 详情 / 删除（需登录 Cookie；会话 ID 即 /chat 的 thread_id）
curl -b cookies.txt -X POST http://127.0.0.1:8000/sessions \
  -H "Content-Type: application/json" \
  -d '{"title": "贵州茅台跟踪"}'
curl -b cookies.txt http://127.0.0.1:8000/sessions
curl -b cookies.txt http://127.0.0.1:8000/sessions/chat-ab12cd34ef56
curl -b cookies.txt -X DELETE http://127.0.0.1:8000/sessions/chat-ab12cd34ef56

# 请求守卫：默认按客户端 IP 30 次/60 秒限流；超限返回 429 + Retry-After
# 可通过 API_RATE_LIMIT_REQUESTS / API_RATE_LIMIT_WINDOW_SECONDS 等环境变量调整
# 会话生命周期：默认空闲 2592000 秒（30 天）过期、每用户最多 1000 个（SESSION_TTL_SECONDS / SESSION_MAX_SESSIONS）
```

## 演示脚本

| 脚本 | 用途 |
|---|---|
| `demo/demo_retrieval.py` | 5 家公司年报 dense 检索 demo，按期望页码校验 Top-K，只读不修改索引 |
| `demo/demo_chat.py` | 多轮对话 demo：默认 3 轮连续追问剧本、`--interactive` 交互模式或 `--question` 自定义序列；依赖 `.env`、DuckDB、Qdrant/Embedding 与 LLM；显式开启 Trace，每轮写入主库 `logs.trace_run` / `logs.trace_span` 与 `logs.llm_usage` |

常用演示命令：

```bash
python scripts/demo/demo_retrieval.py --top-k 5
python scripts/demo/demo_chat.py --verbose
```

Trace / Token / 成本 / 延迟查询（demo / smoke 运行后可回看链路、费用与 P50/P95）：

```bash
python -m app.observe.trace list
python -m app.observe.trace show <trace_id>
python -m app.observe.usage summary
python -m app.observe.usage show <trace_id>
python -m app.observe.latency summary
```

## 冒烟脚本

| 脚本 | 用途 |
|---|---|
| `smoke/smoke_graph.py` | LangGraph 真实图流程冒烟（检索与 compose LLM 由 `.env` 决定，需要对应外部服务）；显式开启 Trace、记录 Token/成本并打印 `trace_id`；离线验证请用 `pytest tests/test_graph_e2e.py -q` |
| `smoke/smoke_llm.py` | LLM 连通性冒烟测试，需要 `.env` 中的 Key |

## 主要参数

### download_data.py

| 参数 | 说明 |
|---|---|
| `--codes` | 逗号分隔的股票代码，如 `601088,600519` |
| `--limit` | 未指定 `--codes` 时取股票池前 N 家；`<=0` 表示全部 |
| `--price-start` / `--financial-start` / `--end` | 行情/财务起始日期和结束日期（默认起点 20200101） |
| `--price-full` | 忽略本地已有行情，从 `--price-start` 全量重抓（用于回补更早历史） |
| `--db` | DuckDB 路径，默认 `data/research_lens.duckdb` |
| `--sleep` | 每只股票请求间隔秒数 |
| `--skip-eastmoney` | 跳过东财股票信息接口 |

### download_index.py

| 参数 | 说明 |
|---|---|
| `--index-code` | 6 位指数代码，默认 `000300`（沪深300）；支持 `000` 开头上交所指数与 `399` 开头深交所指数 |
| `--start` | 无本地数据或 `--full` 时的起始日期 `YYYYMMDD`，默认 `20200101` |
| `--end` | 截止日期 `YYYYMMDD`，不传则使用今天 |
| `--db` | DuckDB 路径，默认 `data/research_lens.duckdb` |
| `--full` | 忽略本地已有数据，从 `--start` 全量重抓（幂等 upsert） |

增量口径：本地已有该指数数据时，自动从最后交易日的下一天开始抓取；已最新时跳过请求。
退出码：`0` 成功或无需抓取，`1` 抓取/写入失败，`2` 参数或数据库初始化失败。

### check_data.py

- `--db`：DuckDB 路径，默认 `data/research_lens.duckdb`。

### load_test.py

| 参数 | 说明 |
|---|---|
| `--requests` | 总请求数，默认 30 |
| `--concurrency` | 最大并发请求数，默认 5 |
| `--rate-limit` | `/chat` 单个限流窗口内允许的请求数，默认 10 |
| `--rate-limit-window` | 限流窗口秒数，默认 60 |
| `--delay-ms` | 假图单次模拟耗时毫秒数，默认 10 |
| `--timeout` | 单个请求超时秒数，默认 10 |
| `--json-output` | 可选：把结构化压测结果写入 JSON 文件 |

行为：在进程内用 `create_app` + 假图与临时 SQLite 启动测试应用，通过
`httpx.ASGITransport` 并发请求 `/chat`，不调用真实 LLM/Qdrant，不消耗 token。
报告包含状态码分布、总耗时、QPS、延迟平均值/P50/P95/P99、429 与 `Retry-After`
检查；退出码 `0` 全部检查通过，`1` 压测失败，`2` 参数不合法。

### check_secrets.py

- `--root`：扫描根目录，默认项目根目录；
- 跳过 `.git`、虚拟环境、`data`、`result`、缓存目录、二进制/大文件以及 `.env` / `.env.local`（本地密钥存放位置）；若 Git 仓库中发现 `.env` 被跟踪会单独报出；
- 检出 `sk-...`、PEM 私钥、AWS/GitHub token、JWT、`api_key=...` 等高置信度形态；终端只输出脱敏预览，不回显完整密钥；
- 退出码：`0` 未发现疑似密钥，`1` 发现疑似密钥，`2` 目录或读取错误。

### backfill_stock_info.py

- `--all` 或 `--codes`：指定补齐全部或部分股票；
- `--dry-run`：只打印补数计划，不写库；
- `--db`：DuckDB 路径。

### download_disclosure.py

- 必填：`--url`、`--code`、`--title`、`--publish-date`、`--doc-id`；
- 可选：`--output-dir`、`--force`、`--company-name`、`--report-year`。

### build_chunks.py

- `--codes`：空格分隔的股票代码，默认 5 家公司；
- `--year`：年报年度，默认 2025；
- `--max-chars`：单块最大字符数，默认 1000；
- `--pdf-dir`：PDF 输出目录，默认 `data/pdfs`；
- `--output-dir`：chunk 输出目录，默认 `data/chunks`；
- `--force`：已有 PDF 也重新下载。

### export_chunks.py

- 必填：`--pdf`；
- 可选：`--metadata`（默认 PDF 同 stem 的 sidecar）、`--output-dir`、`--max-chars`。

### demo/demo_retrieval.py

- `--top-k`：返回条数，默认 5。

### demo/demo_chat.py

- 默认：执行内置 3 轮连续追问剧本（中国神华 2025 年营业收入 → 净利润 → 毛利率和 ROE），全部校验通过返回退出码 0；
- `--interactive`：交互模式，支持 `/exit`、`/quit`、`/new`（切换新 `thread_id`）、`/state`（上一轮调试信息）、`/help`；
- `--question TEXT`：可重复指定自定义问题序列，按顺序执行后退出；与 `--interactive` 互斥；
- `--thread-id`：会话 ID，默认 `demo-chat`；同一 ID 共享上下文与消息历史；
- `--verbose`：输出每轮调试信息（意图、计划工具、检索/工具统计、校验错误、历史摘要、消息数、usage）。

完整的端到端操作步骤见 [docs/data-rag-operations.md](../docs/data-rag-operations.md)，编排层细节见 [docs/agent-orchestration.md](../docs/agent-orchestration.md)。

## 调试脚本

| 脚本 | 用途 |
|---|---|
| `debug/load_financials.py` | 只加载单公司财务，便于排查财务字段问题；生产批量下载请用 `download_data.py` |

## 一次性探测脚本

| 脚本 | 用途 |
|---|---|
| `probes/probe_price.py` | 探测腾讯行情接口字段与成交量单位 |
| `probes/probe_financial.py` | 探测 abstract / 利润表 / 资产负债表字段 |
| `probes/probe_cninfo.py` | 探测巨潮公告查询参数、返回字段与年报 PDF 链接规则 |

探测脚本只用于确认数据源结构，可能随接口变化而过期，不作为生产入口。

## 维护约定

- 新增生产脚本放在 `scripts/` 顶层，并在本页登记。
- 演示脚本放 `scripts/demo/`。
- 冒烟脚本放 `scripts/smoke/`。
- 单公司调试脚本放 `scripts/debug/`。
- 一次性数据源探测脚本放 `scripts/probes/`。
