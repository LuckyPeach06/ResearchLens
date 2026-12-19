"""indexer 写入前 Chunk Header 校验的单元测试。

这些测试不访问网络，也不写入 Qdrant：
    - 完整 Chunk Header 的 chunk 应通过校验；
    - 缺少 company_name/report_year 或元数据非法时拒绝；
    - Header 缺公司名、代码、年份、章节或与元数据不一致时拒绝。
"""

from __future__ import annotations

import pytest

from app.rag.indexer import _build_payload, _validate_chunk_for_index


def make_index_chunk(**overrides: object) -> dict:
    """构造一条可写入 Qdrant 的完整 chunk。"""
    chunk = {
        "doc_id": "1225064293",
        "code": "601088",
        "company_name": "中国神华",
        "report_year": 2025,
        "page": 19,
        "section": "第四节 管理层讨论与分析",
        "section_index": 3,
        "parent_id": "1225064293:sec:3",
        "chunk_index": 23,
        "text": "商品煤产量 3.321 亿吨",
        "index_text": (
            "【中国神华 601088 2025年 第四节 管理层讨论与分析】\n"
            "商品煤产量 3.321 亿吨"
        ),
    }
    chunk.update(overrides)
    return chunk


def test_validate_chunk_for_index_accepts_full_header() -> None:
    """元数据与完整 Chunk Header 一致时通过校验。"""
    _validate_chunk_for_index(make_index_chunk(), 0)


def test_build_payload_includes_company_name_and_report_year() -> None:
    """payload 包含用于召回过滤和结果展示的公司名、年度字段。"""
    payload = _build_payload(make_index_chunk())

    assert payload["company_name"] == "中国神华"
    assert payload["report_year"] == 2025
    assert isinstance(payload["report_year"], int)
    assert payload["code"] == "601088"


def test_validate_chunk_for_index_accepts_empty_section_header() -> None:
    """section 为空时 Header 允许只包含公司名、代码和年份。"""
    chunk = make_index_chunk(
        section="",
        index_text="【中国神华 601088 2025年】\n商品煤产量 3.321 亿吨",
    )
    _validate_chunk_for_index(chunk, 0)


@pytest.mark.parametrize(
    "overrides",
    [
        {"company_name": ""},
        {"company_name": None},
        {"code": ""},
        {"report_year": 0},
        {"report_year": -2025},
        {"report_year": "2025"},
        {"report_year": True},
    ],
)
def test_validate_chunk_for_index_rejects_invalid_header_metadata(
    overrides: dict,
) -> None:
    """Header 元数据字段非法时拒绝。"""
    with pytest.raises(ValueError):
        _validate_chunk_for_index(make_index_chunk(**overrides), 0)


@pytest.mark.parametrize(
    "index_text",
    [
        "【第四节 管理层讨论与分析】\n商品煤产量 3.321 亿吨",
        "【中国神华 2025年 第四节 管理层讨论与分析】\n商品煤产量 3.321 亿吨",
        "【中国神华 601088 第四节 管理层讨论与分析】\n商品煤产量 3.321 亿吨",
        "【中国神华 601088 2025年】\n商品煤产量 3.321 亿吨",
        "【贵州茅台 601088 2025年 第四节 管理层讨论与分析】\n商品煤产量 3.321 亿吨",
        "中国神华 601088 2025年 第四节 管理层讨论与分析\n商品煤产量 3.321 亿吨",
        "商品煤产量 3.321 亿吨",
    ],
)
def test_validate_chunk_for_index_rejects_header_mismatch(
    index_text: str,
) -> None:
    """index_text 首行与元数据生成的完整 Header 不一致时拒绝。"""
    with pytest.raises(ValueError):
        _validate_chunk_for_index(make_index_chunk(index_text=index_text), 0)


@pytest.mark.parametrize(
    "missing_field",
    ["company_name", "report_year"],
)
def test_validate_chunk_for_index_rejects_missing_required_fields(
    missing_field: str,
) -> None:
    """缺少 company_name 或 report_year 时拒绝。"""
    chunk = make_index_chunk()
    del chunk[missing_field]
    with pytest.raises(ValueError):
        _validate_chunk_for_index(chunk, 0)
