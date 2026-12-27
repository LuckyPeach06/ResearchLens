"""FastAPI 服务入口：应用工厂、健康检查、/chat SSE、会话管理、/ui 与启动。

本模块是服务化层的入口，负责：

1. **配置加载**：从 ``app.config.settings`` 读取应用名、版本、监听地址与端口、
   SSE 心跳/超时等配置；配置来自 ``.env`` / 环境变量，不在代码中写死密钥；
2. **应用工厂**：``create_app(config=None, graph_factory=None)`` 根据给定配置
   创建 FastAPI 实例，默认使用全局 ``settings`` 与 ``build_graph()``；测试或
   后续入口可以注入自定义 ``Settings`` / 假图，当前生效配置挂在
   ``app.state.settings``，图实例挂在 ``app.state.graph``；
3. **路由**：
   - ``GET /health``：健康检查，返回服务状态、应用名与版本；
   - ``GET /``：服务信息与 ``/docs``、``/health``、``/sessions``、``/ui`` 入口提示；
   - ``POST /auth/register``、``POST /auth/login``、``POST /auth/logout``、
     ``GET /auth/me``：来自 ``app.api.auth`` 的简单账号认证接口；
   - ``POST /chat``：来自 ``app.api.chat`` 的 SSE 流式问答接口；
   - ``POST /sessions``、``GET /sessions``、``GET /sessions/{id}``、
     ``DELETE /sessions/{id}``：来自 ``app.api.sessions`` 的会话管理接口；
   - ``GET/POST /admin/users``、``PATCH/DELETE /admin/users/{id}``：来自
     ``app.api.admin`` 的管理员用户管理接口（首个注册用户为管理员）；
   - ``GET /reports/{doc_id}/pages/{page}``、``/reports/{doc_id}/pages/{page}/image``、
     ``/reports/{doc_id}/file``、``/reports/{doc_id}/download``：来自
     ``app.api.reports`` 的年报原文、原页图片与下载接口；
   - ``GET /ui`` 与 ``/ui/static/*``：来自 ``app.api.ui`` 的聊天页面与静态资源；
4. **请求守卫与会话存储**：``app.api.guard`` 提供传输层校验、限流、超时与
   重试策略；``app.api.auth`` 提供账号密码注册/登录与 Cookie 鉴权；
   ``app.api.sessions`` 通过 SQLite 应用状态库持久化用户会话与多轮上下文，
   并在会话删除 / 过期 / 淘汰时清理 checkpointer 中对应 thread 的状态；
5. **启动入口**：
   - 命令行：``uvicorn app.main:app --host 127.0.0.1 --port 8000``；
   - 模块方式：``python -m app.main``，监听 ``APP_HOST`` / ``APP_PORT``。

部署/启动脚本属于后续服务化任务。
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import uvicorn
from fastapi import FastAPI

from app.agent.graph import build_graph
from app.storage.memory_store import SqliteMemoryStore
from app.api.admin import router as admin_router
from app.api.auth import install_auth
from app.api.chat import router as chat_router
from app.api.guard import install_guard
from app.api.reports import install_reports
from app.api.sessions import install_sessions, router as sessions_router
from app.api.ui import install_ui
from app.config import Settings, settings

__all__ = ["app", "create_app", "main"]


def create_app(
    config: Settings | None = None,
    *,
    graph_factory: Callable[[], Any] | None = None,
) -> FastAPI:
    """创建并配置 FastAPI 应用实例。

    参数
    ----
    config:
        可选的配置对象；传 None 时使用 ``app.config.settings``。测试可通过
        传入自定义 ``Settings`` 验证应用名、版本、路由返回与 SSE 配置，
        而不依赖本机 ``.env`` 内容。
    graph_factory:
        可选的无参图工厂，返回带 ``stream`` / ``get_state`` 的图对象；传 None
        时使用 ``app.agent.graph.build_graph()``。测试可注入假图，避免真实
        LLM / 检索 / 工具调用。

    返回
    ----
    FastAPI
        已注册 ``/health``、``/``、``/chat``、会话管理路由与 ``/ui`` 聊天页面
        的应用实例；当前生效配置挂在 ``application.state.settings``，图实例
        挂在 ``application.state.graph``，会话存储挂在
        ``application.state.session_store``。

    说明
    ----
    - 不在导入或创建应用时访问 LLM / Qdrant / DuckDB 等外部依赖，保证
      ``uvicorn app.main:app`` 在离线环境也能正常启动并响应 ``/health``；
      默认使用 ``build_graph(trace_enabled=config.trace_enabled,
      trace_db_path=config.trace_db_path or None)`` 构建图：Trace 开启时返回
      ``TracedGraph``，真实 ``/chat`` 的流式调用也会记录 Trace（显式传入
      ``graph_factory`` 时按原样使用，不受影响）；
    - 图实例先于会话存储创建：会话存储的移除回调需要访问图实例的
      checkpointer，用于在会话删除 / 过期 / 淘汰时清理对应 thread 状态；
      认证安装先于会话存储，负责创建 SQLite 状态库表并设置应用状态库路径；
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
    # 图实例按应用生命周期复用（checkpointer 在进程内跨请求保留）。
    # 未注入 graph_factory 时按配置构建图：trace_enabled 为 True 时返回
    # TracedGraph 代理，让 /chat 的 graph.stream 调用也能记录 Trace。
    if graph_factory is not None:
        application.state.graph = graph_factory()
    else:
        application.state.graph = build_graph(
            trace_enabled=current_settings.trace_enabled,
            trace_db_path=current_settings.trace_db_path or None,
        )
    # 安装认证：初始化 SQLite 应用状态库（用户/令牌/会话）并挂载 /auth 路由。
    install_auth(application, current_settings)
    # 安装会话存储：SQLite 会话注册表，并绑定 checkpointer thread 清理回调。
    install_sessions(application, current_settings)
    # 长期记忆存储：与用户/会话共用应用状态 SQLite，按当前配置设置条数上限与 TTL。
    application.state.memory_store = SqliteMemoryStore(
        current_settings.app_db_path,
        max_preferences=current_settings.memory_max_preferences,
        max_analysis=current_settings.memory_max_analysis,
        ttl_seconds=current_settings.memory_ttl_seconds,
    )
    # 安装请求守卫：/chat 的 Content-Type/请求体大小校验、按 IP 限流与异常处理。
    install_guard(application, current_settings)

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
        """根路由：返回服务名与文档 / 健康检查 / 会话 / 聊天页面入口。"""
        return {
            "name": current_settings.app_name,
            "docs": "/docs",
            "health": "/health",
            "sessions": "/sessions",
            "ui": "/ui",
        }

    # 挂载 /chat SSE 流式路由（app/api/chat.py）与会话管理路由（app/api/sessions.py）。
    application.include_router(chat_router)
    application.include_router(sessions_router)
    # 挂载管理员用户管理路由（app/api/admin.py，仅管理员可调用）。
    application.include_router(admin_router)
    # 挂载年报原文查看与 PDF 下载路由（app/api/reports.py，需登录）。
    install_reports(application)
    # 挂载 /ui 聊天页面与 /ui/static 静态资源（app/api/ui.py）。
    install_ui(application)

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
