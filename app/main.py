"""FastAPI 服务入口：应用工厂、健康检查与 Uvicorn 启动。

本模块是服务化层的最小骨架，负责：

1. **配置加载**：从 ``app.config.settings`` 读取应用名、版本、监听地址与端口；
   配置来自 ``.env`` / 环境变量，不在代码中写死密钥；
2. **应用工厂**：``create_app(config=None)`` 根据给定配置创建 FastAPI 实例，
   默认使用全局 ``settings``；测试或后续入口可以注入自定义 ``Settings``，
   并通过 ``app.state.settings`` 访问当前生效配置；
3. **基础路由**：
   - ``GET /health``：健康检查，返回服务状态、应用名与版本；
   - ``GET /``：服务信息与 ``/docs``、``/health`` 入口提示；
4. **启动入口**：
   - 命令行：``uvicorn app.main:app --host 127.0.0.1 --port 8000``；
   - 模块方式：``python -m app.main``，监听 ``APP_HOST`` / ``APP_PORT``。

后续的 ``/chat`` SSE 流式接口、请求校验 / 超时 / 限流与会话管理
（``app/api/chat.py``、``app/api/guard.py``、``app/api/sessions.py``）
在后续服务化任务中扩展；本模块当前只提供骨架与健康检查。
"""

from __future__ import annotations

import uvicorn
from fastapi import FastAPI

from app.config import Settings, settings

__all__ = ["app", "create_app", "main"]


def create_app(config: Settings | None = None) -> FastAPI:
    """创建并配置 FastAPI 应用实例。

    参数
    ----
    config:
        可选的配置对象；传 None 时使用 ``app.config.settings``。测试可通过
        传入自定义 ``Settings`` 验证应用名、版本与路由返回，而不依赖本机
        ``.env`` 内容。

    返回
    ----
    FastAPI
        已注册 ``/health`` 与 ``/`` 路由的应用实例；当前生效的配置挂在
        ``application.state.settings``，供后续路由与服务层读取。

    说明
    ----
    - 不在导入或创建应用时访问 LLM / Qdrant / DuckDB 等外部依赖，保证
      ``uvicorn app.main:app`` 在离线环境也能正常启动并响应 ``/health``；
    - 健康检查当前是进程存活检查（liveness），不检查外部依赖可达性；
      依赖就绪检查可在后续运维阶段扩展。
    """
    current_settings = config if config is not None else settings

    application = FastAPI(
        title=current_settings.app_name,
        version=current_settings.app_version,
    )
    # 保存当前生效配置，后续路由 / 依赖注入可直接从 app.state.settings 读取。
    application.state.settings = current_settings

    @application.get("/health")
    def health() -> dict[str, str]:
        """健康检查：返回服务状态、应用名与版本。"""
        return {
            "status": "ok",
            "app": current_settings.app_name,
            "version": current_settings.app_version,
        }

    @application.get("/")
    def root() -> dict[str, str]:
        """根路由：返回服务名与文档 / 健康检查入口。"""
        return {
            "name": current_settings.app_name,
            "docs": "/docs",
            "health": "/health",
        }

    return application


# 模块级应用实例：供 ``uvicorn app.main:app`` 直接引用。
app = create_app()


def main() -> None:
    """使用 Uvicorn 启动 API 服务。

    读取当前 ``settings.app_host`` / ``settings.app_port`` 作为监听地址与端口，
    适合本地开发与演示使用：``python -m app.main``。

    说明
    ----
    生产部署（多 worker、反向代理、Docker）由后续部署脚本 / 文档负责；
    直接调用 ``uvicorn app.main:app --host ... --port ...`` 也会读取同一份
    应用实例与配置。
    """
    uvicorn.run(
        app,
        host=settings.app_host,
        port=settings.app_port,
        log_level="info",
    )


if __name__ == "__main__":
    main()
