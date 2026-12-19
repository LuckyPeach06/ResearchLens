"""ResearchLens MCP stdio 服务启动入口（可选）。

用途
----
供 Claude Desktop、Claude Code、Cursor、VS Code 等 MCP 宿主以绝对路径
启动研镜 MCP 适配层：

    D:\\Work\\ResearchLens\\.venv\\Scripts\\python.exe ^
        D:\\Work\\ResearchLens\\scripts\\run_mcp_server.py

普通项目运行、LangGraph 编排和核心工具不依赖本脚本，也不需要启动
MCP Server。

说明
----
- MCP 宿主启动子进程时的工作目录通常不是项目根目录，因此这里把项目
  根目录加入 sys.path，保证 ``import app`` 正常；
- stdio 传输下 stdout 是协议通道，脚本本身不打印任何内容；
- 未安装可选依赖 ``mcp`` 时，运行本脚本才会报导入错误，核心代码不受影响。
"""

import sys
from pathlib import Path

# 允许 MCP 宿主从任意工作目录启动本脚本时导入 app 包。
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.mcp_server import mcp


if __name__ == "__main__":
    mcp.run()
