"""FastAPI 服务骨架测试。

测试目标：
1. ``app.main:app`` 可导入，``/health`` 与 ``/`` 返回预期结构；
2. ``create_app()`` 支持默认配置与自定义配置注入，路由使用注入配置；
3. 配置可从环境变量读取 ``APP_NAME`` / ``APP_VERSION`` / ``APP_HOST`` /
   ``APP_PORT``，非法端口被拒绝；
4. ``main()`` 按配置的 host / port 调用 ``uvicorn.run``，提供启动入口。

全部使用 FastAPI ``TestClient`` 与假 ``uvicorn.run``，不真正监听端口、不访问
外部服务。
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from pydantic import ValidationError

import app.main as main_module
from app.config import Settings, settings
from app.main import app, create_app, main


def test_module_app_health_and_root():
    """模块级 app 可被 uvicorn 加载，/health 与 / 返回服务信息。"""
    assert isinstance(app, FastAPI)
    assert app.title == settings.app_name
    assert app.version == settings.app_version

    client = TestClient(app)

    health = client.get("/health")
    assert health.status_code == 200
    assert health.json() == {
        "status": "ok",
        "app": settings.app_name,
        "version": settings.app_version,
    }

    root = client.get("/")
    assert root.status_code == 200
    assert root.json() == {
        "name": settings.app_name,
        "docs": "/docs",
        "health": "/health",
        "sessions": "/sessions",
        "ui": "/ui",
    }


def test_create_app_uses_default_settings():
    """不传 config 时使用全局 settings 创建应用。"""
    application = create_app()

    assert application.title == settings.app_name
    assert application.version == settings.app_version
    assert application.state.settings is settings

    client = TestClient(application)
    assert client.get("/health").json()["app"] == settings.app_name


def test_create_app_accepts_injected_settings():
    """传入自定义 Settings 时，应用标题、版本与路由返回值都使用该配置。"""
    custom = Settings(
        _env_file=None,
        app_name="ResearchLens-Test",
        app_version="9.9.9",
    )
    application = create_app(custom)

    assert application.title == "ResearchLens-Test"
    assert application.version == "9.9.9"
    assert application.state.settings is custom

    client = TestClient(application)
    assert client.get("/health").json() == {
        "status": "ok",
        "app": "ResearchLens-Test",
        "version": "9.9.9",
    }
    assert client.get("/").json()["name"] == "ResearchLens-Test"
    openapi = client.get("/openapi.json").json()
    assert openapi["info"]["title"] == "ResearchLens-Test"
    assert openapi["info"]["version"] == "9.9.9"


def test_settings_reads_app_config_from_env(monkeypatch):
    """APP_NAME / APP_VERSION / APP_HOST / APP_PORT 环境变量映射到 Settings。"""
    monkeypatch.setenv("APP_NAME", "EnvApp")
    monkeypatch.setenv("APP_VERSION", "1.2.3")
    monkeypatch.setenv("APP_HOST", "0.0.0.0")
    monkeypatch.setenv("APP_PORT", "9100")

    parsed = Settings(_env_file=None)

    assert parsed.app_name == "EnvApp"
    assert parsed.app_version == "1.2.3"
    assert parsed.app_host == "0.0.0.0"
    assert parsed.app_port == 9100


@pytest.mark.parametrize("bad_port", [0, -1, 65536])
def test_settings_rejects_invalid_app_port(bad_port):
    """APP_PORT 超出 1-65535 时抛 Pydantic ValidationError。"""
    with pytest.raises(ValidationError):
        Settings(_env_file=None, app_port=bad_port)


def test_main_runs_uvicorn_with_configured_host_and_port(monkeypatch):
    """main() 读取 settings 的 host / port 并调用 uvicorn.run。"""
    captured: dict[str, object] = {}

    def fake_run(application, **kwargs):
        captured["application"] = application
        captured["kwargs"] = kwargs

    monkeypatch.setattr(main_module.uvicorn, "run", fake_run)
    monkeypatch.setattr(
        main_module,
        "settings",
        SimpleNamespace(app_host="0.0.0.0", app_port=9001),
    )

    main()

    assert captured["application"] is main_module.app
    assert captured["kwargs"] == {
        "host": "0.0.0.0",
        "port": 9001,
        "log_level": "info",
    }
