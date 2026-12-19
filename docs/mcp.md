# MCP 适配层

## 定位

MCP 适配层是项目的**可选扩展点**，不是主链路依赖：

```text
LangGraph / 脚本 / 主项目
        └── 直接调用 app/tools/*.py（进程内函数，不需要 MCP）

外部 MCP 客户端（Claude Desktop / Claude Code / Cursor / VS Code）
        └── stdio -> app/mcp_server.py -> app/tools/*.py
```

- 不启动 MCP Server，项目、LangGraph 工作流和现有工具仍然正常使用；
- 不安装 `mcp` 包，核心代码和核心测试仍然可以运行；`requirements-mcp.txt` 单独维护 MCP 可选依赖；
- MCP 适配层只负责工具注册、schema 声明和异常转换，不复制财务/指标业务逻辑；
- 当前 MCP 中仅注册了 `get_financials` 和 `calc_metrics` 两个只读本地数据库工具；`screen_stocks`、`search_disclosures`、`export_excel` 已在进程内工具层实现，但尚未注册到 MCP，需要时再按“追加新工具”步骤补充。

## 安装可选依赖

```bash
python -m pip install -r requirements-mcp.txt
```

核心依赖仍在 `requirements.txt`，不需要 MCP 时无需安装这一可选文件。

## 当前暴露的工具

| 工具 | 参数 | 返回 |
|---|---|---|
| `get_financials` | `code: str`，`periods: int = 4` | 结构化财务原始科目 dict（`code / company_name / periods`） |
| `calc_metrics` | `code: str`，`metrics: list[str]`，`period: str` | 结构化指标 dict（含 `value / formula / inputs / reason`） |

约束：

- 不暴露 `db_path`，外部客户端只能读取项目默认 DuckDB 数据库；
- 当前注册的两个工具都标记为只读、不访问外部网络；
- 数据口径与 `app/tools/financials.py`、`app/tools/metrics.py` 完全一致；
- 工具层的 `ValueError` / `RuntimeError` 转换为 MCP `ToolError`，客户端/模型能看到可读错误信息；其他未预期异常由 SDK 记录 traceback，不泄漏内部细节。

### 工具层已实现但尚未注册到 MCP 的工具

| 工具 | 说明 | 注册时注意事项 |
|---|---|---|
| `screen_stocks` | 按财务条件筛选股票 | 可复用只读注解；底层返回 `list[dict]`，包装层返回结构和类型注解需与 MCP 结构化输出要求匹配 |
| `search_disclosures` | 公告/年报片段检索 | 只读，但依赖 DashScope Embedding/Rerank 和 Qdrant 外部服务，`open_world_hint` 应设为 `True` |
| `export_excel` | 导出 Excel 文件 | 会写本地文件，不要标记为只读，也不应暴露 `output_dir` 等本地路径参数；返回文件路径字符串 |

工具层完整说明见 [tools.md](tools.md)。

## 启动方式

在项目根目录直接启动 stdio MCP Server（会阻塞等待宿主连接，不打印内容）：

```bash
python -m app.mcp_server
```

或使用跨工作目录的启动脚本：

```bash
python scripts/run_mcp_server.py
```

stdio 是 MCP 宿主的默认通信方式：宿主启动子进程，通过 stdin/stdout 收发协议消息。普通项目运行不需要执行以上命令。

## 客户端配置示例

以下配置使用本机 Windows 绝对路径，按实际环境调整：

```text
command: D:\Work\ResearchLens\.venv\Scripts\python.exe
args:    ["D:\Work\ResearchLens\scripts\run_mcp_server.py"]
```

Claude Desktop（`%APPDATA%\Claude\claude_desktop_config.json`）或 Cursor（项目根目录 `.cursor/mcp.json`）：

```json
{
  "mcpServers": {
    "research-lens": {
      "command": "D:\\Work\\ResearchLens\\.venv\\Scripts\\python.exe",
      "args": ["D:\\Work\\ResearchLens\\scripts\\run_mcp_server.py"]
    }
  }
}
```

VS Code（项目根目录 `.vscode/mcp.json`）：

```json
{
  "servers": {
    "research-lens": {
      "type": "stdio",
      "command": "D:\\Work\\ResearchLens\\.venv\\Scripts\\python.exe",
      "args": ["D:\\Work\\ResearchLens\\scripts\\run_mcp_server.py"]
    }
  }
}
```

Claude Code 可使用 `claude mcp add` 注册同样的启动命令；配置完成后用 `/mcp` 查看连接状态和工具列表。修改配置后按各宿主要求重启或重新加载。

## 追加新工具

在 `app/mcp_server.py` 中导入已有工具函数，新增一个薄包装即可。包装函数的返回类型注解要与实际返回结构一致；当前 SDK 下返回 `dict[str, Any]` 能生成结构化输出，若底层工具返回列表，可在包装层包成对象后再返回。例如：

```python
@mcp.tool(annotations=_READ_ONLY_ANNOTATIONS)
def screen_stocks(
    filters: list[dict],
    limit: int = 20,
    period: str | None = None,
) -> dict[str, Any]:
    """按财务条件筛选股票。"""
    items = _call_tool(
        _screen_stocks,
        filters=filters,
        limit=limit,
        period=period,
    )
    return {"items": items}
```

添加写文件类工具（如 `export_excel`）或访问外部服务的工具时，不要直接复用 `_READ_ONLY_ANNOTATIONS`：前者应设置 `read_only_hint=False`，后者应设置 `open_world_hint=True`，并且不要暴露 `db_path` / `output_dir` 等本地路径参数。

同时补 `tests/adapters/test_mcp_server.py` 的转发与异常测试。核心工具层保持独立，不导入 `mcp`。

## 测试与冒烟

```bash
python -m pytest tests/adapters/test_mcp_server.py -q
python -m pytest -q
```

测试使用 `mcp.Client(mcp)` 内存连接，不启动子进程、不访问网络、不读真实数据库；未安装 `mcp` 时该测试文件自动跳过。另有一个隔离测试确认屏蔽 `mcp` 模块后核心工具仍可导入。
