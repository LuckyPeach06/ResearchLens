"""公告 PDF 下载、校验与本地元数据。

数据流：
    CNINFO PDF URL
        -> httpx 流式下载到同名 .part 临时文件
        -> 校验文件大小、PDF 魔数、pdfplumber 可打开页数
        -> 原子替换为正式 PDF
        -> 写同名 JSON sidecar 元数据

文件命名：
    {code}_{publish_date}_{doc_id}.pdf
    例如 601088_2026-03-31_1225064293.pdf。
    文件名只使用代码、日期和公告 ID，不拼公告标题，避免中文、空格、
    括号等字符在不同文件系统下出现兼容问题。

设计原则：
    - 只下载公开公告，不处理登录、付费或受限内容；
    - 先写临时文件，校验通过后再替换正式文件，失败不留半成品；
    - 已存在且校验通过时默认跳过，force=True 可强制重新下载；
    - 库代码不打印，下载结果以 dict 返回，由命令行脚本负责输出；
    - PDF 与 sidecar 都放在 data/ 下，不进入 git。
"""

from __future__ import annotations

import hashlib
import json
import re
from datetime import datetime
from pathlib import Path
from typing import Any

import httpx
import pdfplumber

from app.data.db import PROJECT_ROOT

# PDF 默认落盘目录；data/ 已被 .gitignore 整体忽略。
PDF_DIR = PROJECT_ROOT / "data" / "pdfs"

# 一份正常年报通常有几 MB；下限用于拦截错误页、空文件和明显的坏下载。
MIN_PDF_BYTES = 100 * 1024
# 防御异常大的响应，避免磁盘被占满；正常年报远小于该值。
MAX_PDF_BYTES = 100 * 1024 * 1024
# 流式写入的块大小，避免把整个 PDF 读进内存。
CHUNK_SIZE = 256 * 1024

# 连接和读取分开设置：连接慢时尽快失败，正文下载给足时间。
DOWNLOAD_TIMEOUT = httpx.Timeout(60.0, connect=15.0)

# 巨潮静态文件服务器对浏览器标识较友好；Referer 使用公告查询页。
DOWNLOAD_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/124.0.0.0 Safari/537.36"
    ),
    "Referer": (
        "http://www.cninfo.com.cn/new/commonUrl/pageOfSearch"
        "?url=disclosure/list/search"
    ),
}

# PDF 文件头魔数，用于在解析前快速排除 HTML 错误页。
PDF_MAGIC = b"%PDF-"


def build_pdf_filename(code: str, publish_date: str, doc_id: str) -> str:
    """生成可追溯的 PDF 文件名。

    参数：
        code: 6 位 A 股代码，如 601088。
        publish_date: 公告日期，格式 YYYY-MM-DD。
        doc_id: 巨潮公告 ID，纯数字字符串。

    返回：
        形如 601088_2026-03-31_1225064293.pdf 的文件名。

    异常：
        ValueError：代码不是 6 位数字、日期格式或日期值非法、
        doc_id 不是纯数字。
    """
    code_text = str(code).strip()
    date_text = str(publish_date).strip()
    doc_id_text = str(doc_id).strip()

    if not re.fullmatch(r"\d{6}", code_text):
        raise ValueError(f"股票代码必须是 6 位数字，收到：{code_text!r}")

    if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", date_text):
        raise ValueError(f"公告日期必须是 YYYY-MM-DD，收到：{date_text!r}")
    try:
        datetime.strptime(date_text, "%Y-%m-%d")
    except ValueError as exc:
        raise ValueError(f"公告日期不是有效日期：{date_text!r}") from exc

    if not re.fullmatch(r"\d+", doc_id_text):
        raise ValueError(f"公告 ID 必须是纯数字，收到：{doc_id_text!r}")

    return f"{code_text}_{date_text}_{doc_id_text}.pdf"


def validate_pdf(path: str | Path, min_bytes: int = MIN_PDF_BYTES) -> int:
    """校验本地 PDF 是否可用。

    校验顺序：
        1. 文件存在；
        2. 文件大小不低于 min_bytes；
        3. 文件头是 PDF 魔数 %PDF-；
        4. pdfplumber 能打开，且页数大于 0。

    参数：
        path: PDF 文件路径。
        min_bytes: 允许的最小字节数，默认 100 KB。

    返回：
        PDF 页数。

    异常：
        ValueError：任一校验不通过，消息中说明具体原因。
    """
    pdf_path = Path(path)

    if not pdf_path.is_file():
        raise ValueError(f"PDF 文件不存在：{pdf_path}")

    file_size = pdf_path.stat().st_size
    if file_size < min_bytes:
        raise ValueError(
            f"PDF 文件过小：{file_size} 字节，下限 {min_bytes} 字节"
        )

    with pdf_path.open("rb") as file:
        magic = file.read(len(PDF_MAGIC))
    if magic != PDF_MAGIC:
        raise ValueError(f"文件头不是 PDF 魔数 %PDF-：{pdf_path}")

    try:
        with pdfplumber.open(pdf_path) as pdf:
            page_count = len(pdf.pages)
    except Exception as exc:
        # pdfplumber 可能抛多种解析异常，这里统一转成带路径的 ValueError。
        raise ValueError(f"PDF 无法打开：{pdf_path}（{exc}）") from exc

    if page_count <= 0:
        raise ValueError(f"PDF 没有有效页面：{pdf_path}")

    return page_count


def _sha256_file(path: Path) -> str:
    """计算文件 SHA256，用于元数据校验和去重。

    参数：
        path: 本地文件路径。

    返回：
        64 位十六进制 SHA256 字符串。

    异常：
        OSError：文件无法读取。
    """
    hasher = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(CHUNK_SIZE), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def _content_length(response: httpx.Response) -> int | None:
    """读取响应头中的 Content-Length。

    参数：
        response: httpx 响应对象。

    返回：
        非负整数；响应头缺失或格式非法时返回 None。

    说明：
        该值只用于下载前的上限预检，不能替代实际写入字节数统计，
        因为分块传输时服务器可能不返回 Content-Length。
    """
    raw_value = response.headers.get("Content-Length")
    if not raw_value:
        return None
    try:
        value = int(raw_value)
    except ValueError:
        return None
    return value if value >= 0 else None


def download_pdf(
    pdf_url: str,
    dest_path: str | Path,
    *,
    force: bool = False,
) -> dict[str, Any]:
    """下载 PDF 到本地，并完成校验和原子替换。

    参数：
        pdf_url: PDF 完整 URL，必须以 http:// 或 https:// 开头。
        dest_path: 正式文件路径；父目录不存在时自动创建。
        force: 为 True 时即使正式文件已存在也重新下载。

    返回：
        {
            "path": Path,
            "file_size": int,
            "sha256": str,
            "page_count": int,
            "skipped": bool,
        }

    异常：
        ValueError：URL 非法，或下载后的文件未通过 PDF 校验。
        RuntimeError：HTTP 请求失败、响应过大或下载过程中断。
        OSError：本地目录创建、临时文件写入或替换失败。
    """
    if not isinstance(pdf_url, str) or not pdf_url.startswith(
        ("http://", "https://")
    ):
        raise ValueError(f"PDF URL 必须以 http:// 或 https:// 开头：{pdf_url!r}")

    destination = Path(dest_path)
    destination.parent.mkdir(parents=True, exist_ok=True)

    # 已存在且通过校验时直接复用，避免重复下载几 MB 的文件。
    if destination.is_file() and not force:
        try:
            page_count = validate_pdf(destination)
            return {
                "path": destination,
                "file_size": destination.stat().st_size,
                "sha256": _sha256_file(destination),
                "page_count": page_count,
                "skipped": True,
            }
        except ValueError:
            # 旧文件不完整或不是 PDF，继续走下载流程覆盖它。
            pass

    # 先写 .part，校验通过后再替换，避免网络中断留下损坏的正式文件。
    temp_path = destination.with_name(destination.name + ".part")

    try:
        with httpx.stream(
            "GET",
            pdf_url,
            headers=DOWNLOAD_HEADERS,
            timeout=DOWNLOAD_TIMEOUT,
            follow_redirects=True,
        ) as response:
            response.raise_for_status()

            content_length = _content_length(response)
            if content_length is not None and content_length > MAX_PDF_BYTES:
                raise RuntimeError(
                    f"PDF 文件过大：{content_length} 字节，"
                    f"上限 {MAX_PDF_BYTES} 字节"
                )

            total_bytes = 0
            with temp_path.open("wb") as file:
                for chunk in response.iter_bytes(chunk_size=CHUNK_SIZE):
                    total_bytes += len(chunk)
                    if total_bytes > MAX_PDF_BYTES:
                        raise RuntimeError(
                            f"PDF 下载超过上限 {MAX_PDF_BYTES} 字节，已中止"
                        )
                    file.write(chunk)

        page_count = validate_pdf(temp_path)
        temp_path.replace(destination)

        return {
            "path": destination,
            "file_size": destination.stat().st_size,
            "sha256": _sha256_file(destination),
            "page_count": page_count,
            "skipped": False,
        }
    except (httpx.HTTPError, httpx.InvalidURL) as exc:
        raise RuntimeError(f"下载 PDF 失败：{pdf_url}（{exc}）") from exc
    finally:
        # 成功替换后临时文件已不存在；失败时清理残留。
        temp_path.unlink(missing_ok=True)


def load_metadata(path: str | Path) -> dict[str, Any] | None:
    """读取公告元数据 sidecar。

    参数：
        path: JSON 文件路径。

    返回：
        解析成功且顶层是对象时返回 dict；
        文件不存在、不是 UTF-8、JSON 损坏或顶层不是对象时返回 None。

    说明：
        元数据是辅助信息，读取失败不应中断下载流程，因此这里不抛异常。
    """
    metadata_path = Path(path)
    try:
        data = json.loads(metadata_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def write_metadata(metadata: dict[str, Any], path: str | Path) -> Path:
    """原子写入公告元数据 JSON。

    参数：
        metadata: 可 JSON 序列化的元数据字典。
        path: 目标 JSON 文件路径。

    返回：
        实际写入的路径。

    异常：
        OSError：目录创建、临时文件写入或替换失败。
        TypeError：metadata 含不可 JSON 序列化的值。
    """
    metadata_path = Path(path)
    metadata_path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = metadata_path.with_name(metadata_path.name + ".tmp")

    try:
        temp_path.write_text(
            json.dumps(metadata, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        temp_path.replace(metadata_path)
    finally:
        temp_path.unlink(missing_ok=True)

    return metadata_path


def _display_path(path: Path) -> str:
    """把本地路径转成元数据中的展示路径。

    参数：
        path: 本地文件路径。

    返回：
        位于项目根目录下时返回相对 POSIX 路径，例如
        data/pdfs/601088_2026-03-31_1225064293.pdf；
        否则返回原路径字符串。
    """
    try:
        return path.resolve().relative_to(PROJECT_ROOT.resolve()).as_posix()
    except ValueError:
        return str(path)


def _normalize_report_year(value: object) -> int | None:
    """校验并规范化年报所属年份。

    参数：
        value: 待校验年份，可为 None、整数或数字字符串。

    返回：
        正整数年份；value 为 None 或空字符串时返回 None。

    异常：
        ValueError: value 不是正整数年份。
    """
    if value is None:
        return None
    if isinstance(value, str) and not value.strip():
        return None
    if isinstance(value, bool) or not isinstance(value, (int, str)):
        raise ValueError(f"report_year 必须是正整数，收到：{value!r}")
    try:
        year = int(str(value).strip())
    except (TypeError, ValueError) as exc:
        raise ValueError(f"report_year 必须是正整数，收到：{value!r}") from exc
    if year <= 0:
        raise ValueError(f"report_year 必须是正整数，收到：{value!r}")
    return year


def download_annual_report_pdf(
    *,
    pdf_url: str,
    code: str,
    title: str,
    publish_date: str,
    doc_id: str,
    output_dir: str | Path = PDF_DIR,
    force: bool = False,
    company_name: str = "",
    report_year: int | str | None = None,
) -> dict[str, Any]:
    """下载一份公告 PDF，并写入同名 JSON 元数据。

    参数：
        pdf_url: PDF 完整 URL。
        code: 6 位股票代码。
        title: 公告标题。
        publish_date: 公告日期 YYYY-MM-DD。
        doc_id: 巨潮公告 ID。
        output_dir: PDF 输出目录，默认 data/pdfs。
        force: 为 True 时已存在也重新下载。
        company_name: 可选，公司简称，用于 sidecar 与后续 Chunk Header。
        report_year: 可选，年报所属年度，正整数。

    返回：
        元数据字典，额外带 "skipped" 表示本次是否跳过下载。
        sidecar 本身不写 "skipped"。

    异常：
        ValueError：标题为空、URL 非法、年份非法、文件名参数非法或 PDF 校验失败。
        RuntimeError：下载失败或响应过大。
        OSError：本地文件操作失败。
    """
    code_text = str(code).strip()
    title_text = str(title).strip()
    date_text = str(publish_date).strip()
    doc_id_text = str(doc_id).strip()
    company_name_text = str(company_name).strip()
    report_year_value = _normalize_report_year(report_year)

    if not title_text:
        raise ValueError("公告标题不能为空")
    if not isinstance(pdf_url, str) or not pdf_url.startswith(
        ("http://", "https://")
    ):
        raise ValueError(f"PDF URL 必须以 http:// 或 https:// 开头：{pdf_url!r}")

    filename = build_pdf_filename(code_text, date_text, doc_id_text)
    pdf_path = Path(output_dir) / filename
    metadata_path = pdf_path.with_suffix(".json")

    result = download_pdf(pdf_url, pdf_path, force=force)

    # 跳过下载时保留首次下载时间；重新下载或首次下载则使用当前时间。
    existing_metadata = load_metadata(metadata_path) if result["skipped"] else None
    downloaded_at = (
        str(existing_metadata.get("downloaded_at"))
        if existing_metadata and existing_metadata.get("downloaded_at")
        else datetime.now().isoformat(timespec="seconds")
    )
    # 跳过下载且调用方未传新值时，保留 sidecar 已有的公司名和年份。
    if not company_name_text and existing_metadata:
        company_name_text = str(
            existing_metadata.get("company_name") or ""
        ).strip()
    if report_year_value is None and existing_metadata:
        report_year_value = _normalize_report_year(
            existing_metadata.get("report_year")
        )

    metadata = {
        "doc_id": doc_id_text,
        "code": code_text,
        "company_name": company_name_text,
        "report_year": report_year_value,
        "title": title_text,
        "publish_date": date_text,
        "pdf_url": pdf_url,
        "file_path": _display_path(pdf_path),
        "file_size": result["file_size"],
        "page_count": result["page_count"],
        "sha256": result["sha256"],
        "downloaded_at": downloaded_at,
    }
    write_metadata(metadata, metadata_path)

    return {**metadata, "skipped": result["skipped"]}
