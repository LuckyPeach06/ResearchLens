# API 服务说明

本文说明 W10 服务化阶段落地的 FastAPI 骨架：如何启动服务、配置从哪里读取、
健康检查与根路由返回什么，以及当前边界。`/chat` SSE 流式接口、请求校验 /
超时 / 限流、会话管理与简单 UI 属于后续服务化任务，不在本文范围内。

相关代码与文档：

- 服务入口：[`app/main.py`](../app/main.py)
- 配置定义：[`app/config.py`](../app/config.py)
- 环境变量示例：[`.env.example`](../.env.example)
- 测试：[`tests/test_main.py`](../tests/test_main.py)

## 1. 启动方式

依赖与配置准备完成后（见根目录 `README.md` 的「快速开始」），有两种启动方式：

```bash
# 方式一：uvicorn 直接加载模块级 app（推荐）
uvicorn app.main:app --host 127.0.0.1 --port 8000

# 开发时可加 --reload
uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload

# 方式二：python 模块入口，监听 APP_HOST / APP_PORT 配置
python -m app.main
```

- `uvicorn app.main:app` 直接使用模块级 `app = create_app()`；
- `python -m app.main` 调用 `main()`，从 `settings.app_host` / `settings.app_port`
  读取监听地址与端口（默认 `127.0.0.1:8000`）；
- 应用创建过程**不访问** LLM、Qdrant、Embedding 或 DuckDB，因此无密钥 / 离线
  环境也能启动并响应健康检查。

## 2. 配置加载

配置统一由 `app/config.py` 的 `Settings`（pydantic-settings）从 `.env` 与环境
变量读取，字段名大小写不敏感。与服务启动相关的字段：

| 字段 | 环境变量 | 默认值 | 说明 |
|---|---|---|---|
| `app_name` | `APP_NAME` | `ResearchLens` | 应用名；用于 FastAPI 标题、`/health`、`/` |
| `app_version` | `APP_VERSION` | `0.1.0` | 应用版本；用于 FastAPI 版本与 `/health` |
| `app_host` | `APP_HOST` | `127.0.0.1` | `python -m app.main` 监听地址 |
| `app_port` | `APP_PORT` | `8000` | `python -m app.main` 监听端口，范围 1-65535 |

配置约定：

- `.env` 是唯一密钥位置，代码、日志与接口响应不输出 API Key 等敏感配置；
- `APP_PORT` 超出 1-65535 时在创建 `Settings` 阶段由 Pydantic 校验拒绝；
- `.env.example` 已补充 `APP_*` 示例值，可按需复制到 `.env` 修改。

## 3. 应用工厂

`app/main.py` 提供应用工厂：

```python
from app.config import Settings
from app.main import create_app

application = create_app()                       # 使用全局 settings
custom = create_app(Settings(app_name="Demo"))   # 注入自定义配置（测试常用）
```

- 工厂根据配置设置 `title` / `version`，并注册 `/health` 与 `/` 路由；
- 当前生效配置保存在 `application.state.settings`，供后续路由与依赖读取；
- 模块级 `app = create_app()` 供 `uvicorn app.main:app` 使用。

## 4. 接口说明

### 4.1 `GET /health`

健康检查（liveness），返回 200 与固定 JSON 结构：

```json
{
  "status": "ok",
  "app": "ResearchLens",
  "version": "0.1.0"
}
```

说明：

- 只检查进程已启动，不检查 LLM / Qdrant / DuckDB 等外部依赖可达性；
- 依赖就绪检查（readiness）与监控上报可在后续运维阶段扩展；
- 字段 `app` / `version` 来自当前生效配置，可通过注入 `Settings` 改变。

### 4.2 `GET /`

根路由，返回服务名与入口提示：

```json
{
  "name": "ResearchLens",
  "docs": "/docs",
  "health": "/health"
}
```

### 4.3 `/docs` 与 `/openapi.json`

FastAPI 自动提供 Swagger UI（`/docs`）与 OpenAPI 描述（`/openapi.json`），
标题与版本来自配置中的 `app_name` / `app_version`。后续 `/chat` 等接口加入后
会自动出现在文档中。

## 5. 启动流程

```text
uvicorn app.main:app / python -m app.main
        │
        ▼
加载 app.config.settings（.env + 环境变量）
        │
        ▼
create_app()：设置 title/version，挂载 /health、/
        │
        ▼
监听 APP_HOST:APP_PORT（或 uvicorn 命令行参数）
        │
        ├── GET /health → {"status": "ok", "app": ..., "version": ...}
        ├── GET /       → {"name": ..., "docs": "/docs", "health": "/health"}
        └── GET /docs   → Swagger UI
```

## 6. 测试与验证

```bash
pytest tests/test_main.py -q
pytest -q
```

`tests/test_main.py` 覆盖：模块级 `app` 的 `/health` 与 `/`、`create_app()`
默认配置与自定义配置注入、OpenAPI 标题/版本、`APP_*` 环境变量映射、非法端口
校验、`main()` 按配置调用 `uvicorn.run`。

手工验证 uvicorn 启动（示例）：

```bash
uvicorn app.main:app --host 127.0.0.1 --port 8000
# 另开终端
curl http://127.0.0.1:8000/health
```

## 7. 当前边界与后续计划

- 已实现：应用工厂、配置加载、`/health`、`/`、`uvicorn` / `python -m` 启动；
- 后续服务化任务：`app/api/chat.py`（`/chat` SSE 流式）、`app/api/guard.py`
  （请求校验、超时、限流与重试）、`app/api/sessions.py`（会话与 thread 管理）、
  简单 UI（可选）以及网页版可观测看板（延后到页面阶段）。
