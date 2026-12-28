"""年报原文查看与 PDF 下载接口（需登录）。

本模块只读本地已下载的年报数据，不访问外部网络：

1. ``GET /reports/{doc_id}/pages/{page}``：按 ``doc_id`` 读取
   ``data/chunks/*_{doc_id}.jsonl`` 中该页的切块文本，并附带标题、章节、
   总页数与相邻页信息，供前端“原文悬浮弹窗”展示；
2. ``GET /reports/{doc_id}/pages/{page}/image``：用 ``pypdfium2`` 把 PDF
   对应页渲染成 PNG，供“原页图片”视图展示（地图、复杂表格等页面 100% 保真）；
3. ``GET /reports/{doc_id}/file``：以 ``inline`` 方式返回本地 PDF，供浏览器
   新标签预览原始排版；
4. ``GET /reports/{doc_id}/download``：以 ``attachment`` 方式返回 PDF，
   文件名取自 ``data/pdfs`` sidecar 中的年报标题。

所有接口都依赖 ``get_current_user``：未登录返回 401。``doc_id`` 只允许纯数字，
页码必须为正整数，不接受任何用户提供的文件路径。
"""

from __future__ import annotations

import io
import json
import re
from pathlib import Path
from typing import Any
from urllib.parse import quote

from fastapi import APIRouter, Depends, Path as ApiPath
from fastapi.responses import FileResponse, Response
from pydantic import BaseModel

from app.api.auth import UserResponse, get_current_user
from app.api.guard import GuardError

# 项目根目录：app/api/reports.py -> parents[0]=api, [1]=app, [2]=项目根。
PROJECT_ROOT = Path(__file__).resolve().parents[2]

# 年报 PDF 与切块 JSONL 所在目录（测试可通过 monkeypatch 替换）。
REPORTS_PDF_DIR = PROJECT_ROOT / "data" / "pdfs"
REPORTS_CHUNK_DIR = PROJECT_ROOT / "data" / "chunks"

# doc_id 白名单：仅数字，最长 32 位。
DOC_ID_PATTERN = r"^[0-9]{1,32}$"

__all__ = [
    "REPORTS_CHUNK_DIR",
    "REPORTS_PDF_DIR",
    "SourceChunk",
    "SourcePageResponse",
    "install_reports",
    "router",
]

router = APIRouter(tags=["reports"])


class SourceChunk(BaseModel):
    """某页原文中的一个切块。"""

    chunk_index: int
    section: str
    text: str


class SourcePageResponse(BaseModel):
    """年报某页原文响应。"""

    doc_id: str
    title: str
    company_name: str
    report_year: int | None
    page: int
    page_count: int | None
    section: str
    chunks: list[SourceChunk]
    has_prev: bool
    has_next: bool
    prev_page: int | None
    next_page: int | None


def _to_int(value: Any) -> int | None:
    """把配置/数据中的页码类字段安全转为整数；非法返回 None。"""
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, str) and value.strip().isdigit():
        return int(value.strip())
    return None


def _find_sidecar(doc_id: str) -> dict[str, Any] | None:
    """在 PDF 目录中查找 doc_id 对应的 sidecar JSON；不存在返回 None。"""
    if not REPORTS_PDF_DIR.is_dir():
        return None
    for path in sorted(REPORTS_PDF_DIR.glob("*.json")):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if isinstance(data, dict) and str(data.get("doc_id", "")) == doc_id:
            return data
    return None


def _find_chunk_file(doc_id: str) -> Path | None:
    """按 doc_id 定位切块 JSONL 文件（只匹配目录内的 *_<doc_id>.jsonl）。"""
    if not REPORTS_CHUNK_DIR.is_dir():
        return None
    matches = sorted(REPORTS_CHUNK_DIR.glob(f"*_{doc_id}.jsonl"))
    if matches:
        return matches[0]
    exact = REPORTS_CHUNK_DIR / f"{doc_id}.jsonl"
    return exact if exact.is_file() else None


def _compose_title(
    sidecar: dict[str, Any] | None,
    company_name: str,
    report_year: int | None,
    doc_id: str,
) -> str:
    """组合年报标题：优先 sidecar title，缺少公司名时自动补上公司简称。"""
    raw_title = str(sidecar.get("title", "")).strip() if sidecar else ""
    if raw_title:
        if company_name and company_name not in raw_title:
            return f"{company_name}{raw_title}"
        return raw_title
    if company_name and report_year:
        return f"{company_name}{report_year}年年度报告"
    if company_name:
        return f"{company_name}年度报告"
    return f"年报 {doc_id}"


def _safe_filename(title: str, doc_id: str) -> str:
    """把年报标题清理为可用的下载文件名（保证 .pdf 后缀）。"""
    cleaned = re.sub(r'[\\/:*?"<>|\x00-\x1f]+', "_", title).strip(" .")
    if not cleaned:
        cleaned = f"report_{doc_id}"
    if not cleaned.lower().endswith(".pdf"):
        cleaned += ".pdf"
    return cleaned


def _content_disposition(kind: str, filename: str, doc_id: str) -> str:
    """构造带 UTF-8 文件名的 Content-Disposition 头（含 ASCII 回退名）。"""
    encoded = quote(filename, safe="")
    fallback = f"report_{doc_id}.pdf"
    return f'{kind}; filename="{fallback}"; filename*=UTF-8\'\'{encoded}'


def _load_page_chunks(
    chunk_file: Path,
    page: int,
) -> tuple[list[SourceChunk], list[int], dict[str, Any]]:
    """读取 JSONL 中指定页的 chunks、全部可用页码与首条元数据。"""
    chunks: list[SourceChunk] = []
    pages: set[int] = set()
    meta: dict[str, Any] = {}
    try:
        with chunk_file.open("r", encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                try:
                    item = json.loads(line)
                except ValueError:
                    continue
                if not isinstance(item, dict):
                    continue
                item_page = _to_int(item.get("page"))
                if item_page is None or item_page <= 0:
                    continue
                # 收集全部可用页码用于上一页/下一页导航，仅保留目标页 chunk。
                pages.add(item_page)
                if not meta:
                    meta = item
                if item_page != page:
                    continue
                chunks.append(
                    SourceChunk(
                        chunk_index=_to_int(item.get("chunk_index")) or 0,
                        section=str(item.get("section", "") or ""),
                        text=str(item.get("text", "") or ""),
                    )
                )
    except OSError:
        return [], [], {}
    chunks.sort(key=lambda chunk: chunk.chunk_index)
    return chunks, sorted(pages), meta


def _resolve_pdf(doc_id: str) -> tuple[Path, dict[str, Any]]:
    """解析 doc_id 对应的本地 PDF 文件与 sidecar；不存在抛 404。"""
    sidecar = _find_sidecar(doc_id)
    if sidecar is None:
        raise GuardError(404, "report_not_found", "未找到该年报文件")
    candidate: Path | None = None
    raw_path = sidecar.get("file_path")
    if isinstance(raw_path, str) and raw_path:
        configured = Path(raw_path)
        if not configured.is_absolute():
            configured = PROJECT_ROOT / configured
        if configured.is_file():
            candidate = configured
    if candidate is None:
        # sidecar 未写 file_path 时，按 doc_id 扫描本地目录寻找同名 JSON/PDF 对。
        for json_path in sorted(REPORTS_PDF_DIR.glob("*.json")):
            try:
                data = json.loads(json_path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            if isinstance(data, dict) and str(data.get("doc_id", "")) == doc_id:
                sibling = json_path.with_suffix(".pdf")
                if sibling.is_file():
                    candidate = sibling
                break
    if candidate is None:
        raise GuardError(404, "report_not_found", "未找到该年报文件")
    return candidate, sidecar


@router.get("/reports/{doc_id}/pages/{page}", response_model=SourcePageResponse)
def get_source_page(
    doc_id: str = ApiPath(..., pattern=DOC_ID_PATTERN),
    page: int = ApiPath(..., ge=1),
    _user: UserResponse = Depends(get_current_user),
) -> SourcePageResponse:
    """返回指定年报指定页的原文 chunks 与相邻页信息。"""
    chunk_file = _find_chunk_file(doc_id)
    if chunk_file is None:
        raise GuardError(404, "source_not_found", "未找到该年报页原文")
    chunks, pages, meta = _load_page_chunks(chunk_file, page)
    if not chunks:
        raise GuardError(404, "source_not_found", "未找到该年报页原文")

    sidecar = _find_sidecar(doc_id) or {}
    company_name = str(
        sidecar.get("company_name") or meta.get("company_name") or ""
    )
    report_year = _to_int(sidecar.get("report_year"))
    if report_year is None:
        report_year = _to_int(meta.get("report_year"))
    page_count = _to_int(sidecar.get("page_count"))
    if page_count is None and pages:
        page_count = max(pages)

    sections: list[str] = []
    for chunk in chunks:
        if chunk.section and chunk.section not in sections:
            sections.append(chunk.section)

    # 上一页/下一页取已有页码中的相邻页，避免跳到没有抽取文本的空白页。
    prev_candidates = [item for item in pages if item < page]
    next_candidates = [item for item in pages if item > page]
    prev_page = max(prev_candidates) if prev_candidates else None
    next_page = min(next_candidates) if next_candidates else None

    return SourcePageResponse(
        doc_id=doc_id,
        title=_compose_title(sidecar, company_name, report_year, doc_id),
        company_name=company_name,
        report_year=report_year,
        page=page,
        page_count=page_count,
        section=" / ".join(sections),
        chunks=chunks,
        has_prev=prev_page is not None,
        has_next=next_page is not None,
        prev_page=prev_page,
        next_page=next_page,
    )


@router.get("/reports/{doc_id}/pages/{page}/image", response_class=Response)
def get_source_page_image(
    doc_id: str = ApiPath(..., pattern=DOC_ID_PATTERN),
    page: int = ApiPath(..., ge=1),
    _user: UserResponse = Depends(get_current_user),
) -> Response:
    """把年报 PDF 的指定页渲染为 PNG 原页图片（地图/复杂表格最保真）。"""
    pdf_path, _sidecar = _resolve_pdf(doc_id)
    try:
        import pypdfium2 as pdfium
    except ImportError as exc:  # pragma: no cover - 依赖缺失时给出明确错误
        raise GuardError(500, "report_render_failed", "年报页面渲染组件不可用") from exc
    try:
        document = pdfium.PdfDocument(str(pdf_path))
    except Exception as exc:  # noqa: BLE001 - 损坏 PDF 统一转为可读错误
        raise GuardError(404, "report_not_found", "未找到该年报文件") from exc
    try:
        if page > len(document):
            raise GuardError(404, "source_not_found", "未找到该年报页原文")
        try:
            bitmap = document[page - 1].render(scale=2.0)
            image = bitmap.to_pil()
            buffer = io.BytesIO()
            image.save(buffer, format="PNG")
        except Exception as exc:  # noqa: BLE001 - 单页渲染失败转为 500
            raise GuardError(500, "report_render_failed", "年报页面渲染失败") from exc
    finally:
        document.close()
    return Response(
        content=buffer.getvalue(),
        media_type="image/png",
        headers={"Cache-Control": "private, max-age=3600"},
    )


@router.get("/reports/{doc_id}/file", response_class=FileResponse)
def open_report_pdf(
    doc_id: str = ApiPath(..., pattern=DOC_ID_PATTERN),
    _user: UserResponse = Depends(get_current_user),
) -> FileResponse:
    """以内联方式返回年报 PDF（供浏览器新标签预览）。"""
    pdf_path, sidecar = _resolve_pdf(doc_id)
    title = _compose_title(
        sidecar,
        str(sidecar.get("company_name") or ""),
        _to_int(sidecar.get("report_year")),
        doc_id,
    )
    filename = _safe_filename(title, doc_id)
    return FileResponse(
        pdf_path,
        media_type="application/pdf",
        headers={
            "Content-Disposition": _content_disposition("inline", filename, doc_id)
        },
    )


@router.get("/reports/{doc_id}/download", response_class=FileResponse)
def download_report_pdf(
    doc_id: str = ApiPath(..., pattern=DOC_ID_PATTERN),
    _user: UserResponse = Depends(get_current_user),
) -> FileResponse:
    """以附件方式下载年报 PDF（文件名取 sidecar 年报标题）。"""
    pdf_path, sidecar = _resolve_pdf(doc_id)
    title = _compose_title(
        sidecar,
        str(sidecar.get("company_name") or ""),
        _to_int(sidecar.get("report_year")),
        doc_id,
    )
    filename = _safe_filename(title, doc_id)
    return FileResponse(
        pdf_path,
        media_type="application/pdf",
        headers={
            "Content-Disposition": _content_disposition(
                "attachment", filename, doc_id
            )
        },
    )


def install_reports(application: Any) -> None:
    """挂载年报原文查看与 PDF 下载路由。"""
    application.include_router(router)
