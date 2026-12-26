"""年报原文查看与 PDF 下载接口测试。

覆盖本地真实数据（data/chunks 与 data/pdfs）：
1. 登录后按 doc_id/page 返回该页原文 chunks、标题、章节、页码与上下页信息；
2. 缺页时上一页/下一页跳到实际存在的相邻页；
3. 未登录 401；非法 doc_id/page 422；不存在文档或页码 404；
4. /file 返回 inline PDF，/download 返回 attachment PDF 与 UTF-8 文件名。
"""

from __future__ import annotations

import os
import tempfile
from urllib.parse import quote

from fastapi.testclient import TestClient

from app.config import Settings
from app.main import create_app

DOC_ID = "1225064293"  # 中国神华 2025 年度报告
TITLE = "中国神华2025年度报告"


def _make_client(authenticated: bool = True) -> TestClient:
    """创建使用临时 SQLite 的测试客户端，可选注册并登录一个用户。"""
    config = Settings(
        _env_file=None,
        app_name="ResearchLens-Test",
        app_version="0.1.0",
        app_db_path=os.path.join(
            tempfile.mkdtemp(prefix="rl-reports-"),
            "app_state.db",
        ),
    )
    application = create_app(config, graph_factory=lambda: object())
    client = TestClient(application)
    if authenticated:
        response = client.post(
            "/auth/register",
            json={"username": "tester", "password": "secret1"},
        )
        assert response.status_code == 201
    return client


def test_source_page_returns_chunks_and_meta():
    """登录后可获取指定年报页的原文 chunks、标题与页码信息。"""
    client = _make_client()
    response = client.get(f"/reports/{DOC_ID}/pages/8")

    assert response.status_code == 200
    data = response.json()
    assert data["doc_id"] == DOC_ID
    assert data["title"] == TITLE
    assert data["company_name"] == "中国神华"
    assert data["report_year"] == 2025
    assert data["page"] == 8
    assert data["page_count"] == 310
    assert data["section"]
    assert data["chunks"], "第 8 页应包含切块文本"
    assert all(chunk["text"] for chunk in data["chunks"])
    assert data["has_prev"] is True
    assert data["has_next"] is True
    assert data["prev_page"] == 7
    assert data["next_page"] == 9


def test_source_page_boundaries_and_missing_page():
    """首页无上一页、末页无下一页；缺失页返回 404；相邻页跳过缺失页。"""
    client = _make_client()

    first = client.get(f"/reports/{DOC_ID}/pages/1").json()
    assert first["has_prev"] is False
    assert first["prev_page"] is None
    assert first["has_next"] is True

    last = client.get(f"/reports/{DOC_ID}/pages/310").json()
    assert last["has_next"] is False
    assert last["next_page"] is None
    assert last["has_prev"] is True

    # 第 3 页在切块数据中缺失：上一页（第 4 页）应跳到第 2 页。
    page4 = client.get(f"/reports/{DOC_ID}/pages/4").json()
    assert page4["prev_page"] == 2
    assert page4["next_page"] == 5

    assert client.get(f"/reports/{DOC_ID}/pages/3").status_code == 404
    assert client.get("/reports/9999999999/pages/1").status_code == 404


def test_source_page_validation_and_auth():
    """未登录 401；非法 doc_id/page 422。"""
    guest = _make_client(authenticated=False)
    for path in (
        f"/reports/{DOC_ID}/pages/8",
        f"/reports/{DOC_ID}/pages/8/image",
        f"/reports/{DOC_ID}/file",
        f"/reports/{DOC_ID}/download",
    ):
        assert guest.get(path).status_code == 401

    client = _make_client()
    assert client.get("/reports/abc/pages/1").status_code == 422
    assert client.get(f"/reports/{DOC_ID}/pages/0").status_code == 422
    assert client.get(f"/reports/{DOC_ID}/pages/-1").status_code == 422
    assert client.get("/reports/..%2Fsecret/pages/1").status_code in (404, 422)


def test_source_page_image_rendering():
    """登录后可获取指定页的原页 PNG 图片；越界页 404；未登录 401。"""
    guest = _make_client(authenticated=False)
    assert guest.get(f"/reports/{DOC_ID}/pages/8/image").status_code == 401

    client = _make_client()
    response = client.get(f"/reports/{DOC_ID}/pages/306/image")
    assert response.status_code == 200
    assert response.headers["content-type"] == "image/png"
    assert response.content.startswith(b"\x89PNG\r\n\x1a\n")
    assert len(response.content) > 10000

    assert client.get(f"/reports/{DOC_ID}/pages/9999/image").status_code == 404
    assert client.get(f"/reports/{DOC_ID}/pages/0/image").status_code == 422
    assert client.get("/reports/abc/pages/1/image").status_code == 422
    assert client.get("/reports/9999999999/pages/1/image").status_code == 404


def test_report_pdf_inline_and_download():
    """PDF 预览为 inline，下载为 attachment 且带 UTF-8 中文文件名。"""
    client = _make_client()
    encoded_name = quote(f"{TITLE}.pdf", safe="")

    inline = client.get(f"/reports/{DOC_ID}/file")
    assert inline.status_code == 200
    assert inline.headers["content-type"] == "application/pdf"
    disposition = inline.headers["content-disposition"]
    assert disposition.startswith("inline;")
    assert f"filename*=UTF-8''{encoded_name}" in disposition
    assert inline.content.startswith(b"%PDF")

    download = client.get(f"/reports/{DOC_ID}/download")
    assert download.status_code == 200
    assert download.headers["content-type"] == "application/pdf"
    disposition = download.headers["content-disposition"]
    assert disposition.startswith("attachment;")
    assert f"filename*=UTF-8''{encoded_name}" in disposition
    assert download.content == inline.content

    response = client.get("/reports/9999999999/file")
    assert response.status_code == 404
    assert response.json()["code"] == "report_not_found"
    assert client.get("/reports/9999999999/download").status_code == 404
