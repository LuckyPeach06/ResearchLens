"""RAG 清洗、章节切分、递归切块和 chunk JSONL 存储的单元测试。

所有测试只使用内联样例文本和 pytest 的 tmp_path：
    - 不访问网络；
    - 不读取 data/pdfs 或 data/chunks；
    - 覆盖页眉页脚、目录页、空页、长行、附件页和 JSONL 往返。
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from app.rag.chunk_store import (
    REQUIRED_CHUNK_FIELDS,
    add_index_text,
    build_index_text,
    load_chunks_jsonl,
    write_chunks_jsonl,
)
from app.rag.chunker import (
    build_chunks,
    chunk_page_text,
    clean_page_text,
    split_sections,
)


def make_chunk(**overrides: object) -> dict:
    """构造一条字段完整的 chunk，便于存储测试按需覆盖字段。"""
    chunk = {
        "doc_id": "1225064293",
        "code": "601088",
        "company_name": "中国神华",
        "report_year": 2025,
        "page": 4,
        "section": "第一节 释义",
        "section_index": 1,
        "parent_id": "1225064293:sec:1",
        "chunk_index": 0,
        "text": "正文",
    }
    chunk.update(overrides)
    return chunk


# ---------------------------------------------------------------------------
# clean_page_text
# ---------------------------------------------------------------------------


def test_clean_page_text_strips_blank_lines_and_header_footer() -> None:
    """去掉空行、首尾空白、年度报告页眉和纯数字页脚。"""
    raw = (
        "\n"
        "  中国神华2025年度报告  \n"
        "\n"
        "第一节 释义\n"
        "  正文第一行  \n"
        "\n"
        "3\n"
    )

    assert clean_page_text(raw, page=3) == "第一节 释义\n正文第一行"


def test_clean_page_text_keeps_long_body_line_with_annual_report() -> None:
    """正文首行虽然包含“年度报告”，但长度超过 80 时不能当页眉删掉。"""
    long_line = "年度报告" + "甲" * 100
    raw = f"{long_line}\n正文\n2"

    result = clean_page_text(raw, page=2)

    assert result.splitlines()[0] == long_line
    assert result == f"{long_line}\n正文"


@pytest.mark.parametrize(
    "footer",
    [
        "3",
        "第 3 页",
        "第3页",
        "3 / 310",
        "3/310",
        "Page 3 of 310",
        "page 3 of 310",
    ],
)
def test_clean_page_text_removes_common_page_footers(footer: str) -> None:
    """支持纯数字、中文页码、X/Y 和 Page X of Y 四种常见页脚。"""
    raw = f"正文\n{footer}"

    assert clean_page_text(raw, page=3, total_pages=310) == "正文"


@pytest.mark.parametrize(
    "footer",
    [
        "4",
        "第 4 页",
        "3 / 311",
        "4 / 310",
        "Page 3 of 311",
        "Page 4 of 310",
    ],
)
def test_clean_page_text_keeps_non_matching_footer(footer: str) -> None:
    """页码或总页数不匹配时，不能把最后一行当页脚删除。"""
    raw = f"正文\n{footer}"

    assert clean_page_text(raw, page=3, total_pages=310) == raw


def test_clean_page_text_keeps_attachment_table_last_line() -> None:
    """附件页最后一行是表格内容时，不能误判为页脚。"""
    raw = "中国神华2025年运营数据概览\n（三）对内部煤化工分部销售 5.0 1.2 405"

    assert clean_page_text(raw, page=303, total_pages=310) == raw


def test_clean_page_text_empty_text() -> None:
    """只有空白字符的页面清洗后返回空字符串。"""
    assert clean_page_text("\n  \n\t\n", page=1) == ""


# ---------------------------------------------------------------------------
# split_sections
# ---------------------------------------------------------------------------


def test_split_sections_tracks_pages_and_section_indexes() -> None:
    """第一节前归 0，同一节跨页保持相同 section_index。"""
    pages = [
        {"page": 1, "text": "封面\n重要提示"},
        {"page": 2, "text": "第一节 释义\n公司简称：测试"},
        {"page": 3, "text": "本节续页内容"},
        {"page": 4, "text": "第二节 公司简介\n公司信息"},
    ]

    segments = split_sections(pages)

    assert [
        (item["page"], item["section_index"], item["section"])
        for item in segments
    ] == [
        (1, 0, "封面与重要提示"),
        (2, 1, "第一节 释义"),
        (3, 1, "第一节 释义"),
        (4, 2, "第二节 公司简介"),
    ]


def test_split_sections_splits_multiple_headings_on_same_page() -> None:
    """同一页出现两个章节标题时，拆成两个页内 segment。"""
    pages = [
        {
            "page": 1,
            "text": "第一节 释义\n内容A\n第二节 公司简介\n内容B",
        }
    ]

    segments = split_sections(pages)

    assert len(segments) == 2
    assert segments[0]["section_index"] == 1
    assert segments[0]["section"] == "第一节 释义"
    assert segments[0]["text"] == "第一节 释义\n内容A"
    assert segments[1]["section_index"] == 2
    assert segments[1]["section"] == "第二节 公司简介"
    assert segments[1]["text"] == "第二节 公司简介\n内容B"


@pytest.mark.parametrize("toc_marker", ["目录", "Ŀ¼"])
def test_split_sections_skips_toc_page(toc_marker: str) -> None:
    """目录页（含“目录”或编码异常“Ŀ¼”）不进入 segment。"""
    toc_lines = [toc_marker]
    toc_lines.extend(
        f"章节标题{i} ................ {i}" for i in range(1, 7)
    )
    pages = [
        {"page": 1, "text": "封面"},
        {"page": 2, "text": "\n".join(toc_lines)},
        {"page": 3, "text": "第一节 释义\n正文"},
    ]

    segments = split_sections(pages)

    assert [item["page"] for item in segments] == [1, 3]
    assert all(item["page"] != 2 for item in segments)


def test_split_sections_ignores_table_reference_like_heading() -> None:
    """“第九节七、68”是表格引用，不能误判成章节标题。"""
    pages = [
        {
            "page": 1,
            "text": "第一节 释义\n正文\n第九节七、68\n后续内容",
        }
    ]

    segments = split_sections(pages)

    assert len(segments) == 1
    assert segments[0]["section_index"] == 1
    assert segments[0]["section"] == "第一节 释义"
    assert "第九节七、68" in segments[0]["text"]


def test_split_sections_skips_empty_pages() -> None:
    """清洗后为空的页面不产生 segment。"""
    pages = [
        {"page": 1, "text": ""},
        {"page": 2, "text": "   \n  "},
        {"page": 3, "text": "正文内容"},
    ]

    segments = split_sections(pages)

    assert len(segments) == 1
    assert segments[0]["page"] == 3
    assert segments[0]["section_index"] == 0
    assert segments[0]["section"] == "封面与重要提示"


# ---------------------------------------------------------------------------
# chunk_page_text
# ---------------------------------------------------------------------------


def test_chunk_page_text_short_segment_returns_one_chunk() -> None:
    """短文本只生成一个 chunk，元数据原样保留。"""
    segment = {
        "section": "第一节 释义",
        "section_index": 1,
        "page": 4,
        "text": "第一行\n第二行",
    }

    chunks = chunk_page_text(segment)

    assert chunks == [segment]


def test_chunk_page_text_greedy_packs_lines() -> None:
    """普通行按贪心装桶，装不下时先输出当前 chunk。"""
    segment = {
        "section": "第一节 释义",
        "section_index": 1,
        "page": 4,
        "text": "aaaa\nbbbb\ncccc",
    }

    chunks = chunk_page_text(segment, max_chars=10)

    assert [chunk["text"] for chunk in chunks] == ["aaaa\nbbbb", "cccc"]
    assert all(len(chunk["text"]) <= 10 for chunk in chunks)
    assert all(chunk["page"] == 4 for chunk in chunks)
    assert all(chunk["section_index"] == 1 for chunk in chunks)


def test_chunk_page_text_preserves_order_and_content() -> None:
    """多行文本切块后顺序不变、内容不丢失、没有空块。"""
    lines = [f"第{i}行内容" for i in range(20)]
    text = "\n".join(lines)
    segment = {
        "section": "第一节 释义",
        "section_index": 1,
        "page": 4,
        "text": text,
    }

    chunks = chunk_page_text(segment, max_chars=30)

    assert len(chunks) > 1
    assert all(chunk["text"] for chunk in chunks)
    assert all(len(chunk["text"]) <= 30 for chunk in chunks)
    joined = "\n".join(chunk["text"] for chunk in chunks)
    assert joined.replace("\n", "") == text.replace("\n", "")


@pytest.mark.parametrize(
    ("line", "max_chars", "expected_lengths", "expected_ending"),
    [
        # 句末句号在窗口后半段：优先在句号处切。
        ("甲" * 30 + "。" + "乙" * 40, 50, [31, 40], "。"),
        # 没有句末标点，退到全角逗号处切。
        ("甲" * 30 + "，" + "乙" * 40, 50, [31, 40], "，"),
        # 没有任何标点，长度不足两倍上限时均分。
        ("甲" * 90, 50, [45, 45], None),
        # 没有标点且较长时先按上限硬切，尾部均分。
        ("甲" * 120, 50, [50, 35, 35], None),
    ],
)
def test_chunk_page_text_splits_long_line(
    line: str,
    max_chars: int,
    expected_lengths: list[int],
    expected_ending: str | None,
) -> None:
    """超长行按“句末标点 -> 句内标点 -> 硬切/均分”切分且不丢内容。"""
    segment = {
        "section": "第一节 释义",
        "section_index": 1,
        "page": 4,
        "text": line,
    }

    chunks = chunk_page_text(segment, max_chars=max_chars)

    assert [len(chunk["text"]) for chunk in chunks] == expected_lengths
    assert all(len(chunk["text"]) <= max_chars for chunk in chunks)
    assert "".join(chunk["text"] for chunk in chunks) == line
    if expected_ending is not None:
        assert chunks[0]["text"].endswith(expected_ending)


def test_chunk_page_text_does_not_treat_ascii_comma_as_boundary() -> None:
    """半角逗号不参与长行切分，避免切断 1,234,567.89 这类数字。"""
    line = "甲" * 30 + "," + "乙" * 40
    segment = {
        "section": "第一节 释义",
        "section_index": 1,
        "page": 4,
        "text": line,
    }

    chunks = chunk_page_text(segment, max_chars=50)

    assert [len(chunk["text"]) for chunk in chunks] == [35, 36]
    assert not chunks[0]["text"].endswith(",")


@pytest.mark.parametrize("text", ["", "   ", "\n\n"])
def test_chunk_page_text_empty_text_returns_empty_list(text: str) -> None:
    """空文本或纯空白文本不产生 chunk。"""
    segment = {
        "section": "第一节 释义",
        "section_index": 1,
        "page": 4,
        "text": text,
    }

    assert chunk_page_text(segment) == []


@pytest.mark.parametrize("max_chars", [0, -1])
def test_chunk_page_text_rejects_invalid_max_chars(max_chars: int) -> None:
    """max_chars 必须大于 0。"""
    segment = {
        "section": "第一节 释义",
        "section_index": 1,
        "page": 4,
        "text": "正文",
    }

    with pytest.raises(ValueError):
        chunk_page_text(segment, max_chars=max_chars)


@pytest.mark.parametrize(
    "segment",
    [
        "not a dict",
        {"section": "第一节 释义", "section_index": 1, "page": 4},
        {
            "section": "第一节 释义",
            "section_index": 1,
            "page": 4,
            "text": 123,
        },
    ],
)
def test_chunk_page_text_rejects_invalid_segment(segment: object) -> None:
    """segment 非法、缺字段或 text 非字符串时抛 ValueError。"""
    with pytest.raises(ValueError):
        chunk_page_text(segment)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# build_chunks
# ---------------------------------------------------------------------------


def sample_pages() -> list[dict]:
    """构造用于 build_chunks 测试的跨页样例。"""
    return [
        {"page": 1, "text": "封面"},
        {"page": 2, "text": "第一节 释义\n内容A"},
        {"page": 3, "text": "释义续页"},
        {"page": 4, "text": "第二节 公司简介\n内容B"},
    ]


def test_build_chunks_adds_document_fields_and_global_index() -> None:
    """补充文档元数据、parent_id/chunk_index，并保留原文顺序。"""
    metadata = {
        "doc_id": "1225064293",
        "code": "601088",
        "company_name": "中国神华",
        "report_year": 2025,
    }

    chunks = build_chunks(sample_pages(), metadata, max_chars=1000)

    assert len(chunks) == 4
    assert [chunk["chunk_index"] for chunk in chunks] == [0, 1, 2, 3]
    assert all(chunk["doc_id"] == "1225064293" for chunk in chunks)
    assert all(chunk["code"] == "601088" for chunk in chunks)
    assert all(chunk["company_name"] == "中国神华" for chunk in chunks)
    assert all(chunk["report_year"] == 2025 for chunk in chunks)
    assert [chunk["parent_id"] for chunk in chunks] == [
        "1225064293:sec:0",
        "1225064293:sec:1",
        "1225064293:sec:1",
        "1225064293:sec:2",
    ]
    assert [chunk["page"] for chunk in chunks] == [1, 2, 3, 4]


def test_build_chunks_empty_pages_returns_empty_list() -> None:
    """没有页面时返回空列表。"""
    metadata = {
        "doc_id": "1225064293",
        "code": "601088",
        "company_name": "中国神华",
        "report_year": 2025,
    }

    assert build_chunks([], metadata) == []


@pytest.mark.parametrize(
    "metadata",
    [
        "not a dict",
        {},
        {"doc_id": "1225064293"},
        {"code": "601088"},
        {"doc_id": " ", "code": "601088", "company_name": "中国神华", "report_year": 2025},
        {"doc_id": "1225064293", "code": "", "company_name": "中国神华", "report_year": 2025},
        {"doc_id": "1225064293", "code": "601088", "company_name": "", "report_year": 2025},
        {"doc_id": "1225064293", "code": "601088", "company_name": "中国神华", "report_year": 0},
        {"doc_id": "1225064293", "code": "601088", "company_name": "中国神华", "report_year": "2025"},
        {"doc_id": "1225064293", "code": "601088", "company_name": "中国神华", "report_year": True},
    ],
)
def test_build_chunks_rejects_invalid_metadata(metadata: object) -> None:
    """metadata 非法、缺字段或值为空/类型不对时抛 ValueError。"""
    with pytest.raises(ValueError):
        build_chunks(sample_pages(), metadata)  # type: ignore[arg-type]


def test_build_chunks_rejects_invalid_max_chars() -> None:
    """max_chars 小于等于 0 时抛 ValueError。"""
    metadata = {
        "doc_id": "1225064293",
        "code": "601088",
        "company_name": "中国神华",
        "report_year": 2025,
    }

    with pytest.raises(ValueError):
        build_chunks(sample_pages(), metadata, max_chars=0)


# ---------------------------------------------------------------------------
# chunk_store
# ---------------------------------------------------------------------------


def test_build_index_text_adds_chunk_header() -> None:
    """section 非空时拼完整 Chunk Header，section 为空时省略章节标题。"""
    chunk = {
        "company_name": "中国神华",
        "code": "601088",
        "report_year": 2025,
        "section": "第一节 释义",
        "text": "正文",
    }

    assert build_index_text(chunk) == (
        "【中国神华 601088 2025年 第一节 释义】\n正文"
    )
    assert build_index_text({**chunk, "section": ""}) == (
        "【中国神华 601088 2025年】\n正文"
    )
    assert build_index_text({**chunk, "section": None}) == (
        "【中国神华 601088 2025年】\n正文"
    )


def test_build_index_text_rejects_missing_header_metadata() -> None:
    """缺少公司名、代码或年份时拒绝生成 index_text。"""
    with pytest.raises(ValueError):
        build_index_text({"section": "第一节 释义", "text": "正文"})


def test_add_index_text_does_not_mutate_original() -> None:
    """add_index_text 返回新字典，不修改输入 chunk。"""
    original = {
        "company_name": "中国神华",
        "code": "601088",
        "report_year": 2025,
        "section": "第一节 释义",
        "text": "正文",
    }

    enriched = add_index_text([original])

    assert "index_text" not in original
    assert enriched[0] is not original
    assert enriched[0]["index_text"] == (
        "【中国神华 601088 2025年 第一节 释义】\n正文"
    )


def test_write_and_load_chunks_jsonl_roundtrip(tmp_path: Path) -> None:
    """JSONL 写入后能原样读回，字段齐全且自动创建父目录。"""
    enriched = add_index_text([make_chunk()])
    path = tmp_path / "nested" / "chunks.jsonl"

    written_path = write_chunks_jsonl(enriched, path)
    loaded = load_chunks_jsonl(written_path)

    assert written_path == path
    assert loaded == enriched
    assert all(
        field in loaded[0] for field in REQUIRED_CHUNK_FIELDS
    )


def test_write_chunks_jsonl_rejects_missing_index_text(tmp_path: Path) -> None:
    """缺少 index_text 的 chunk 不允许写入 JSONL。"""
    with pytest.raises(ValueError):
        write_chunks_jsonl([make_chunk()], tmp_path / "bad.jsonl")


def test_load_chunks_jsonl_rejects_invalid_json_line(tmp_path: Path) -> None:
    """JSONL 某行不是合法 JSON 时抛 ValueError。"""
    path = tmp_path / "broken.jsonl"
    path.write_text("{not-json}\n", encoding="utf-8")

    with pytest.raises(ValueError):
        load_chunks_jsonl(path)


def test_load_chunks_jsonl_rejects_non_object_line(tmp_path: Path) -> None:
    """JSONL 某行是数组而不是 JSON 对象时抛 ValueError。"""
    path = tmp_path / "list.jsonl"
    path.write_text(json.dumps([1, 2, 3]) + "\n", encoding="utf-8")

    with pytest.raises(ValueError):
        load_chunks_jsonl(path)


def test_load_chunks_jsonl_missing_file(tmp_path: Path) -> None:
    """文件不存在时抛 FileNotFoundError。"""
    with pytest.raises(FileNotFoundError):
        load_chunks_jsonl(tmp_path / "missing.jsonl")
