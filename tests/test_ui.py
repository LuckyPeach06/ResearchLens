"""`/ui` 聊天页面与静态资源测试。

测试目标：
1. ``GET /ui`` 返回完整 HTML，包含首页态与工作台态所需结构、文案与模板；
2. 页面只引用本地静态资源，不依赖外部 CDN 或远程字体/脚本；
3. ``/ui/static/*`` 下的 CSS、JS、logo、favicon 可访问且类型正确，
   路径穿越与未知文件被拒绝；
4. 前端脚本包含会话 / 流式 / 健康检查接口契约、节点与意图中文映射、
   错误码与安全渲染约定（textContent、无动态 HTML 拼接、无动态脚本）；
5. ``ui.html`` 中被 ``ui.js`` 通过 byId 引用的元素 id 全部真实存在；
6. 根路由 ``/`` 包含 ``ui`` 入口，OpenAPI 与 ``/health`` 不受影响。

全部使用 ``TestClient`` 与假图，不启动浏览器，也不访问真实 LLM / Qdrant /
DuckDB。
"""

from __future__ import annotations

import re

import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.main import create_app

# 页面关键元素 id：同时覆盖首页态、工作台态与模板。
EXPECTED_IDS = {
    "app",
    "home-view",
    "home-sidebar-btn",
    "home-search-btn",
    "home-new-chat-btn",
    "home-form",
    "home-input",
    "home-char-count",
    "home-send-btn",
    "home-scope-hint",
    "home-categories",
    "category-analyze",
    "category-screen",
    "category-compare",
    "category-announcement",
    "workspace-view",
    "sidebar-overlay",
    "sidebar",
    "sidebar-search-btn",
    "sidebar-toggle",
    "new-chat-btn",
    "session-list",
    "session-empty",
    "sidebar-health",
    "sidebar-health-text",
    "sidebar-open-btn",
    "workspace-brand",
    "workspace-search-btn",
    "workspace-new-chat-btn",
    "chat-title",
    "empty-workspace",
    "messages",
    "composer-form",
    "question-input",
    "char-count",
    "stop-btn",
    "send-btn",
    "composer-disclaimer",
    "toast",
    "search-modal",
    "search-modal-backdrop",
    "search-modal-input",
    "search-modal-close",
    "search-modal-results",
    "source-modal",
    "source-modal-backdrop",
    "source-modal-card",
    "source-resize-handle",
    "source-modal-title",
    "source-modal-meta",
    "source-modal-close",
    "source-modal-body",
    "source-modal-status",
    "source-modal-chunks",
    "source-tab-image",
    "source-tab-text",
    "source-zoom-controls",
    "source-zoom-out",
    "source-zoom-in",
    "source-zoom-value",
    "source-modal-image-wrap",
    "source-modal-image",
    "source-prev-btn",
    "source-page-indicator",
    "source-next-btn",
    "source-open-pdf",
    "source-download-pdf",
    "tpl-session-item",
    "tpl-user-message",
    "tpl-assistant-message",
    "tpl-process-step",
    "tpl-citation-item",
    "tpl-notice-item",
    "tpl-search-result",
}

# 静态资源路径：页面依赖的全部本地文件。
STATIC_ASSETS = (
    "/ui/static/ui.css",
    "/ui/static/ui.js",
    "/ui/static/logo.svg",
    "/ui/static/favicon.svg",
)


@pytest.fixture(scope="module")
def client() -> TestClient:
    """创建只用于静态页面测试的 TestClient（假图，不执行真实工作流）。"""
    config = Settings(
        _env_file=None,
        app_name="ResearchLens-Test",
        app_version="9.9.9",
    )
    application = create_app(config, graph_factory=lambda: object())
    with TestClient(application) as test_client:
        yield test_client


def _extract_ids(html: str) -> set[str]:
    """提取 HTML 中所有 id 属性值。"""
    return set(re.findall(r'id="([^"]+)"', html))


# ---------------------------------------------------------------------------
# /ui 页面结构与文案
# ---------------------------------------------------------------------------


def test_ui_page_returns_html_with_expected_structure(client):
    """GET /ui 返回 HTML，包含首页态、工作台态关键 id 与模板。"""
    response = client.get("/ui")

    assert response.status_code == 200
    content_type = response.headers["content-type"]
    assert content_type.startswith("text/html")
    assert "utf-8" in content_type.lower()

    html = response.text
    ids = _extract_ids(html)
    missing = EXPECTED_IDS - ids
    assert not missing, f"页面缺少元素 id: {sorted(missing)}"

    # 首页态与工作台态容器都在 HTML 中，由脚本切换显隐。
    assert 'data-view="home"' in html
    assert 'id="home-view"' in html
    assert 'id="workspace-view"' in html


def test_ui_page_contains_expected_copy_and_placeholders(client):
    """页面文案、输入框 placeholder 与免责声明符合定稿约定。"""
    html = client.get("/ui").text

    assert "你好，我能帮什么忙吗？" in html
    assert 'placeholder="给研镜发送消息"' in html
    assert 'placeholder="问点什么，一起探索"' in html
    assert 'placeholder="搜索对话内容..."' in html
    assert "内容由 AI 生成，仅供参考，不构成投资建议" in html
    assert "仅支持 A 股财报、公告与投研分析类问题，不支持闲聊、写作、编程等非投研请求" in html
    for category_title in ("诊股分析", "条件选股", "公司对比", "公告检索"):
        assert category_title in html
    assert "开启新对话" in html
    assert "研究过程" in html
    assert "参考引用" in html
    assert "搜索会话" in html
    assert "删除会话" in html

    # 不做截图里的深度思考 / 智能搜索开关，也不沿用旧版大标题。
    assert "深度思考" not in html
    assert "智能搜索" not in html
    assert "洞见镜面之后" not in html


def test_ui_page_references_only_local_assets(client):
    """页面只引用 /ui/static 本地资源，不含外部链接。"""
    html = client.get("/ui").text

    assert 'href="/ui/static/ui.css"' in html
    assert 'src="/ui/static/ui.js"' in html
    assert 'href="/ui/static/favicon.svg"' in html
    assert 'src="/ui/static/logo.svg"' in html
    assert "http://" not in html
    assert "https://" not in html
    assert "//cdn" not in html


def test_ui_page_includes_required_templates(client):
    """消息、会话、研究步骤、引用与提示模板均存在于 HTML。"""
    html = client.get("/ui").text

    for class_name in (
        "session-item",
        "session-date",
        "message-user",
        "user-bubble",
        "message-assistant",
        "process-card",
        "process-step",
        "citation-item",
        "citation-card",
        "citation-card-head",
        "citation-card-title",
        "citation-card-download",
        "citation-pages",
        "citation-doc",
        "source-modal",
        "source-card",
        "source-chunks",
        "source-footer",
        "notice-item",
        "message-error",
        "retry-btn",
        "copy-btn",
    ):
        assert class_name in html


# ---------------------------------------------------------------------------
# 静态资源
# ---------------------------------------------------------------------------


def test_ui_static_assets_are_served_with_expected_types(client):
    """CSS / JS / logo / favicon 均可访问且内容类型正确。"""
    for asset in STATIC_ASSETS:
        response = client.get(asset)
        assert response.status_code == 200, asset
        assert response.content, asset

    css = client.get("/ui/static/ui.css")
    assert "text/css" in css.headers["content-type"]
    assert "--color-primary: #5b5bd6" in css.text
    assert "http://" not in css.text
    assert "https://" not in css.text
    assert "@import" not in css.text

    js = client.get("/ui/static/ui.js")
    assert "javascript" in js.headers["content-type"]

    logo = client.get("/ui/static/logo.svg")
    assert "image/svg+xml" in logo.headers["content-type"]
    assert "#5B5BD6" in logo.text
    assert "<svg" in logo.text

    favicon = client.get("/ui/static/favicon.svg")
    assert "image/svg+xml" in favicon.headers["content-type"]
    assert "#5B5BD6" in favicon.text
    assert 'viewBox="0 0 512 512"' in favicon.text


def test_ui_static_missing_and_traversal_paths_return_404(client):
    """未知静态文件与路径穿越请求返回 404，不泄露仓库文件。"""
    assert client.get("/ui/static/not-exists.js").status_code == 404

    for path in (
        "/ui/static/%2e%2e/ui.html",
        "/ui/static/%2e%2e%2fmain.py",
        "/ui/static/..%5cmain.py",
    ):
        response = client.get(path)
        assert response.status_code in (400, 404)


# ---------------------------------------------------------------------------
# 前端脚本契约
# ---------------------------------------------------------------------------


def test_ui_script_contains_api_and_sse_contract(client):
    """ui.js 包含会话、SSE、健康检查接口与全部事件名。"""
    js = client.get("/ui/static/ui.js").text

    for endpoint in ("/sessions", "/chat", "/health"):
        assert endpoint in js

    for event_name in (
        "start",
        "progress",
        "reset",
        "delta",
        "answer",
        "done",
        "error",
    ):
        assert f'"{event_name}"' in js

    for keyword in ("?limit=", "Retry-After", "AbortController", "encodeURIComponent"):
        assert keyword in js


def test_ui_script_contains_chinese_mappings_and_error_codes(client):
    """ui.js 包含节点、意图、工具中文映射与常见错误码。"""
    js = client.get("/ui/static/ui.js").text

    for node_label in ("准备对话", "理解问题", "检索公告", "查询数据", "生成回答", "校验答案"):
        assert node_label in js

    for intent_label in ("事实查询", "对比分析", "诊股分析", "条件选股"):
        assert intent_label in js

    for tool_label in (
        "公告检索",
        "财务查询",
        "指标计算",
        "条件选股",
        "因子计算",
        "因子排名",
        "因子回测",
    ):
        assert tool_label in js

    for error_code in ("rate_limited", "request_too_large", "stream_error", "timeout"):
        assert error_code in js

    assert "已通过数字与引用校验" in js
    for scope_label in ("寒暄", "非投研问题", "合规限制", "固定回复"):
        assert scope_label in js
    assert "direct_reply" in js
    assert "DIRECT_REPLY_INTENTS" in js


def test_ui_script_uses_safe_dom_rendering(client):
    """脚本使用 textContent 渲染文本，不拼接 HTML、不执行动态脚本。"""
    js = client.get("/ui/static/ui.js").text

    assert "textContent" in js
    assert "innerHTML" not in js
    assert "eval(" not in js
    assert "document.write" not in js
    assert "http://" not in js
    assert "https://" not in js


def test_ui_home_category_cards_include_expected_questions(client):
    """首页 4 张投研问题分类卡片各自携带完整示例问题，点击即可直接发送。"""
    html = client.get("/ui").text

    assert html.count('class="category-card"') == 4
    expected_questions = {
        "category-analyze": (
            "分析中国神华 2025 年的盈利能力、成长性与估值"
            "（ROE、毛利率、营收同比、净利润同比、PE、PB）。"
        ),
        "category-screen": "找出 2025 年 ROE 大于 15% 的股票",
        "category-compare": "对比中国神华和长江电力 2025 年的 ROE，谁更高？",
        "category-announcement": "中国神华 2025 年商品煤产量是多少？",
    }
    for card_id, question in expected_questions.items():
        assert f'id="{card_id}"' in html
        assert f'data-question="{question}"' in html

    js = client.get("/ui/static/ui.js").text
    assert 'querySelectorAll(".category-card")' in js
    assert "card.dataset.question" in js
    # 点击分类卡片只填充输入框并聚焦，不直接发送/检索。
    assert "dom.homeInput.value = question" in js
    assert "dom.homeInput.focus()" in js
    assert "setSelectionRange" in js


def test_ui_html_ids_match_script_references(client):
    """ui.js 中通过 byId 引用的每个 id 都存在于 ui.html。"""
    html = client.get("/ui").text
    js = client.get("/ui/static/ui.js").text

    html_ids = _extract_ids(html)
    referenced_ids = set(re.findall(r'byId\("([^"]+)"\)', js))

    assert referenced_ids, "未在 ui.js 中解析到任何 byId 引用"
    missing = referenced_ids - html_ids
    assert not missing, f"ui.js 引用了不存在的 id: {sorted(missing)}"

    # 关键交互元素必须同时被页面和脚本覆盖。
    for key_id in (
        "home-input",
        "home-send-btn",
        "question-input",
        "send-btn",
        "stop-btn",
        "session-list",
        "messages",
        "search-modal-input",
    ):
        assert key_id in referenced_ids


def test_ui_script_markdown_rendering_contract(client):
    """ui.js 包含安全 Markdown 渲染、原始答案保留与日期格式化契约。"""
    js = client.get("/ui/static/ui.js").text
    css = client.get("/ui/static/ui.css").text

    for keyword in (
        "renderMarkdown",
        "sanitizeMarkdownUrl",
        "assistant.rawAnswer",
        "md-table-wrap",
        "formatSessionDate",
        "formatSessionDateTime",
        "昨天",
        "handleAnswerReset",
        "handleAnswerDelta",
        "clearStreamingDraft",
        "is-streaming",
        "streamText",
    ):
        assert keyword in js

    # 流式草稿样式存在，且仍不把整段答案基础样式改成 pre-wrap。
    assert ".answer-text.is-streaming" in css
    assert "@keyframes streaming-cursor-blink" in css
    assert "white-space: pre-wrap" not in css.split(".answer-text {", 1)[1].split("}", 1)[0]

    # 危险协议拒绝逻辑（静态检查）与链接安全属性。
    assert "noopener noreferrer" in js
    assert 'target", "_blank"' in js
    # Markdown 排版样式存在且答案正文不再使用 pre-wrap 整体保留空白。
    assert ".md-table-wrap" in css
    assert ".user-bubble" in css
    assert ".session-date" in css
    assert "white-space: pre-wrap" not in css.split(".answer-text {", 1)[1].split("}", 1)[0]


def test_ui_script_source_viewer_contract(client):
    """ui.js / ui.css 包含原文弹窗、引用角标与 PDF 下载链接契约。"""
    js = client.get("/ui/static/ui.js").text
    css = client.get("/ui/static/ui.css").text

    for function_name in (
        "openSourceViewer",
        "closeSourceViewer",
        "loadSourcePage",
        "applySourcePageData",
        "sourcePageImageUrl",
        "setSourceMode",
        "adjustSourceZoom",
        "startSourceResize",
        "applySourceCardWidth",
        "renderCitations",
        "linkAnswerCitations",
        "stripEmbeddedReferences",
    ):
        assert f"function {function_name}" in js

    for keyword in (
        'API_REPORTS = "/reports"',
        "/pages/",
        "/image",
        "/download",
        "/file",
        "preventDefault",
        "inline-citation",
        "citation-page-link",
        "citation-card-download",
        "citation-card-title",
        "sourceViewer",
        "原页图片",
        "提取文本",
        "stripEmbeddedReferences",
    ):
        assert keyword in js

    for style in (
        ".source-modal",
        ".source-body",
        "overflow-y: auto",
        ".source-toolbar",
        ".source-tabs",
        ".source-image-wrap",
        ".source-page-image",
        ".source-resize-handle",
        "ew-resize",
        "1280px",
        "92vh",
        ".source-chunks",
        ".inline-citation",
        ".citation-list",
        ".citation-card",
        ".citation-pages",
        ".citation-page-link",
    ):
        assert style in css

    # 下载链接使用服务端 attachment 接口，弹窗 PDF 预览新标签打开。
    assert 'setAttribute("href", reportDownloadUrl' in js
    assert 'target="_blank"' in client.get("/ui").text


def test_ui_script_view_switch_and_grouping_helpers(client):
    """脚本包含两态切换与时间分组逻辑的关键函数与分组标签。"""
    js = client.get("/ui/static/ui.js").text

    for function_name in (
        "showHome",
        "showWorkspace",
        "groupSessionsByTime",
        "parseSseBlock",
        "consumeSseStream",
        "finalizeAnswer",
        "showAssistantError",
        "openSearchModal",
        "closeSearchModal",
        "renderSearchResults",
        "renderMarkdown",
        "sanitizeMarkdownUrl",
        "formatSessionDate",
    ):
        assert f"function {function_name}" in js

    for group_label in ("今天", "昨天", "7 天内", "30 天内"):
        assert group_label in js


# ---------------------------------------------------------------------------
# 根路由 / OpenAPI / 健康检查
# ---------------------------------------------------------------------------


def test_root_includes_ui_entry_and_health_still_works(client):
    """根路由包含 ui 入口，健康检查与 OpenAPI 保持正常。"""
    root = client.get("/")
    assert root.status_code == 200
    payload = root.json()
    assert payload["ui"] == "/ui"
    assert payload["health"] == "/health"
    assert payload["sessions"] == "/sessions"

    health = client.get("/health")
    assert health.status_code == 200
    assert health.json() == {
        "status": "ok",
        "app": "ResearchLens-Test",
        "version": "9.9.9",
    }

    openapi = client.get("/openapi.json").json()
    paths = openapi["paths"]
    assert "/chat" in paths
    assert "/sessions" in paths
    assert "/health" in paths
    # /ui 页面路由不在 OpenAPI 中暴露（include_in_schema=False）。
    assert "/ui" not in paths


def test_ui_route_does_not_require_graph_or_external_services(client):
    """静态页面与资源路由不依赖图执行，也不触发外部依赖。"""
    page = client.get("/ui")
    js = client.get("/ui/static/ui.js")

    assert page.status_code == 200
    assert js.status_code == 200
    # 断言页面大小合理：不是空壳占位文件。
    assert len(page.text) > 3000
    assert len(js.text) > 8000
