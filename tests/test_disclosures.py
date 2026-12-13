"""公告 PDF 下载辅助函数的单元测试。

这些测试不访问网络，也不写项目真实 data/ 目录：
    - 文件名生成与参数校验；
    - PDF 存在性、大小、魔数校验；
    - 元数据 JSON 原子写入与容错读取。
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from app.data.disclosures import (
    build_pdf_filename,
    load_metadata,
    validate_pdf,
    write_metadata,
)


def test_build_pdf_filename() -> None:
    """正常参数生成代码_日期_公告ID.pdf。"""
    assert (
        build_pdf_filename("601088", "2026-03-31", "1225064293")
        == "601088_2026-03-31_1225064293.pdf"
    )


@pytest.mark.parametrize(
    ("code", "publish_date", "doc_id"),
    [
        ("sh601088", "2026-03-31", "1225064293"),
        ("60108", "2026-03-31", "1225064293"),
        ("601088", "2026-2-1", "1225064293"),
        ("601088", "2026-02-30", "1225064293"),
        ("601088", "2026-03-31", "abc"),
        ("601088", "2026-03-31", ""),
    ],
)
def test_build_pdf_filename_rejects_invalid_input(
    code: str,
    publish_date: str,
    doc_id: str,
) -> None:
    """非法代码、日期或公告 ID 必须抛 ValueError。"""
    with pytest.raises(ValueError):
        build_pdf_filename(code, publish_date, doc_id)


def test_validate_pdf_rejects_missing_file(tmp_path: Path) -> None:
    """文件不存在时抛 ValueError。"""
    with pytest.raises(ValueError):
        validate_pdf(tmp_path / "missing.pdf")


def test_validate_pdf_rejects_too_small_file(tmp_path: Path) -> None:
    """小于最小字节数的文件即使有 PDF 头也抛 ValueError。"""
    path = tmp_path / "small.pdf"
    path.write_bytes(b"%PDF-1.4")

    with pytest.raises(ValueError):
        validate_pdf(path)


def test_validate_pdf_rejects_non_pdf_content(tmp_path: Path) -> None:
    """大小达标但文件头不是 %PDF- 时抛 ValueError。"""
    path = tmp_path / "not.pdf"
    path.write_bytes(b"not a pdf" * 30000)

    with pytest.raises(ValueError):
        validate_pdf(path)


def test_metadata_roundtrip(tmp_path: Path) -> None:
    """元数据写入后能原样读回。"""
    metadata = {
        "doc_id": "1225064293",
        "code": "601088",
        "title": "中国神华2025年度报告",
        "publish_date": "2026-03-31",
        "pdf_url": "http://example.com/report.pdf",
        "file_path": "data/pdfs/601088_2026-03-31_1225064293.pdf",
        "file_size": 6100255,
        "page_count": 200,
        "sha256": "abc123",
        "downloaded_at": "2026-12-13T10:00:00",
    }

    path = write_metadata(metadata, tmp_path / "metadata.json")

    assert path.exists()
    assert load_metadata(path) == metadata
    assert json.loads(path.read_text(encoding="utf-8"))["doc_id"] == "1225064293"


def test_load_metadata_returns_none_for_missing_or_broken_file(
    tmp_path: Path,
) -> None:
    """元数据缺失或损坏时返回 None，不抛异常。"""
    missing = tmp_path / "missing.json"
    broken = tmp_path / "broken.json"
    broken.write_text("{not-json", encoding="utf-8")

    assert load_metadata(missing) is None
    assert load_metadata(broken) is None
