"""简单聊天页面路由与静态资源装配。

本模块只负责把 ``app/api/static`` 下的纯前端页面暴露给浏览器，不包含业务
逻辑，也不新增任何后端数据接口：

1. ``GET /ui``：返回聊天页面 ``ui.html``（``text/html; charset=utf-8``）；
2. ``/ui/static/*``：通过 Starlette ``StaticFiles`` 提供页面所需的 CSS、JS、
   logo 与 favicon 静态文件，全部为本地资源，不依赖外部 CDN。

页面本身是聊天式投研工作台，通过现有接口完成交互：

- ``GET /auth/me``、``POST /auth/login|register|logout``：登录/注册与当前用户；
- ``GET /sessions`` / ``GET /sessions/{id}`` / ``DELETE /sessions/{id}``：会话列表、
  历史消息与删除；
- ``POST /chat``：SSE 流式问答（``start / progress / reset / delta / answer / done / error``），
  最终正文使用安全 Markdown 渲染；
- ``GET /reports/{doc_id}/pages/{page}``、``.../image``、``.../file``、``.../download``：
  参考文献原文悬浮弹窗、原页图片/文本切换与 PDF 预览/下载；
- ``GET /health``：侧栏底部服务状态展示。

边界
----
- 页面不包含附件上传、语音、模型切换等能力；
- 静态目录只读，不做文件写入；路由不经过请求守卫中间件（守卫只拦截
  ``POST /chat``）。
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from fastapi import APIRouter
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

# 静态资源目录与页面入口文件：均相对于当前模块定位，避免依赖启动目录。
STATIC_DIR: Path = Path(__file__).resolve().parent / "static"
UI_INDEX_PATH: Path = STATIC_DIR / "ui.html"

# 静态资源挂载前缀：与 GET /ui 页面路由区分，便于反向代理单独缓存。
UI_STATIC_MOUNT_PATH = "/ui/static"

__all__ = [
    "STATIC_DIR",
    "UI_INDEX_PATH",
    "UI_STATIC_MOUNT_PATH",
    "install_ui",
    "router",
    "ui_page",
]

router = APIRouter(tags=["ui"])


@router.get("/ui", response_class=FileResponse, include_in_schema=False)
def ui_page() -> FileResponse:
    """返回聊天页面 HTML 文件。

    返回
    ----
    FileResponse
        ``app/api/static/ui.html``，媒体类型固定为 ``text/html; charset=utf-8``。

    说明
    ----
    - 页面引用的 CSS / JS / 图标全部位于 ``/ui/static/`` 下，由
      ``StaticFiles`` 直接提供；
    - 不读取任何密钥或环境变量，也不访问 LLM / Qdrant / DuckDB，离线即可
      打开页面（会话列表与健康检查依赖本服务已启动）。
    """
    return FileResponse(
        UI_INDEX_PATH,
        media_type="text/html; charset=utf-8",
    )


def install_ui(application: Any) -> None:
    """将聊天页面路由与静态资源目录挂载到 FastAPI 应用。

    参数
    ----
    application:
        FastAPI 应用实例（``create_app()`` 创建的应用）。

    说明
    ----
    - 先注册 ``GET /ui`` 路由，再把 ``STATIC_DIR`` 挂载到 ``/ui/static``；
    - 重复调用会重复注册挂载点，应由应用工厂调用一次；
    - 不修改全局配置，也不引入新的第三方依赖。
    """
    application.include_router(router)
    application.mount(
        UI_STATIC_MOUNT_PATH,
        StaticFiles(directory=STATIC_DIR),
        name="ui-static",
    )
