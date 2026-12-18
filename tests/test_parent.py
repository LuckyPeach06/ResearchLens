"""app.rag.parent 父子回填模块的离线单元测试。

测试使用 tmp_path 构造 chunk JSONL，不读取真实 data/chunks：
    - build_parent_map 按 parent_id 分组、按 chunk_index 排序并收集 pages/children；
    - backfill_results 以命中 child 为锚点截取 2 页 / 2000 字符局部窗口；
    - 窗口只选择和排除完整 child，不做字符级截断；
    - 找不到父块或命中 child 时用 child 自身兜底。
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from app.rag.parent import (
    DEFAULT_PARENT_MAX_CHARS,
    DEFAULT_PARENT_MAX_PAGES,
    backfill_results,
    build_parent_map,
)


def make_parent_chunk(
    doc_id: str,
    parent_id: str,
    chunk_index: int,
    page: int,
    text: str,
) -> dict:
    """构造一条用于父块映射测试的最小 chunk。"""
    return {
        "doc_id": doc_id,
        "code": "601088",
        "company_name": "中国神华",
        "report_year": 2025,
        "page": page,
        "section": "第四节 管理层讨论与分析",
        "section_index": 3,
        "parent_id": parent_id,
        "chunk_index": chunk_index,
        "text": text,
        "index_text": (
            f"【中国神华 601088 2025年 第四节 管理层讨论与分析】\n{text}"
        ),
    }


def write_chunks(path: Path, chunks: list[dict]) -> Path:
    """把 chunk 列表写入 JSONL 文件。"""
    path.write_text(
        "\n".join(json.dumps(chunk, ensure_ascii=False) for chunk in chunks) + "\n",
        encoding="utf-8",
    )
    return path


def test_build_parent_map_groups_sorts_and_collects_pages(tmp_path: Path) -> None:
    """按 parent_id 分组，chunk_index 排序，pages 去重并保持顺序。"""
    chunks = [
        make_parent_chunk("doc1", "doc1:sec:3", 2, 2, "子块二"),
        make_parent_chunk("doc1", "doc1:sec:3", 0, 1, "子块零"),
        make_parent_chunk("doc1", "doc1:sec:3", 1, 1, "子块一"),
        make_parent_chunk("doc1", "doc1:sec:4", 3, 5, "另一节"),
    ]
    write_chunks(tmp_path / "doc1.jsonl", chunks)
    (tmp_path / "failures.json").write_text("{}", encoding="utf-8")

    parent_map = build_parent_map(tmp_path)

    assert set(parent_map) == {"doc1:sec:3", "doc1:sec:4"}
    parent = parent_map["doc1:sec:3"]
    assert parent["doc_id"] == "doc1"
    assert parent["code"] == "601088"
    assert parent["section"] == "第四节 管理层讨论与分析"
    assert parent["chunk_indices"] == [0, 1, 2]
    assert parent["chunk_count"] == 3
    assert parent["pages"] == [1, 2]
    assert parent["text"] == "子块零\n子块一\n子块二"
    assert [child["chunk_index"] for child in parent["children"]] == [0, 1, 2]
    assert [child["page"] for child in parent["children"]] == [1, 1, 2]


def test_build_parent_map_rejects_empty_dir(tmp_path: Path) -> None:
    """没有 JSONL 文件时抛 FileNotFoundError。"""
    with pytest.raises(FileNotFoundError):
        build_parent_map(tmp_path)


def test_build_parent_map_rejects_bad_json_line(tmp_path: Path) -> None:
    """JSON 行不是对象或缺少 parent_id 时抛 ValueError。"""
    bad_json = tmp_path / "bad_json.jsonl"
    bad_json.write_text("[]\n", encoding="utf-8")
    with pytest.raises(ValueError):
        build_parent_map(tmp_path)

    bad_json.unlink()
    missing_parent = tmp_path / "missing_parent.jsonl"
    missing_parent.write_text(json.dumps({"doc_id": "d"}) + "\n", encoding="utf-8")
    with pytest.raises(ValueError):
        build_parent_map(tmp_path)


def test_backfill_results_selects_local_window_and_does_not_mutate() -> None:
    """以命中 child 为锚点在章节内左右扩展，返回副本并保留原始结果。"""
    children = [
        {
            "chunk_index": index,
            "page": 1 + index // 2,
            "text": chr(65 + index) * 500,
        }
        for index in range(6)
    ]
    parent_map = {
        "doc1:sec:3": {
            "parent_id": "doc1:sec:3",
            "children": children,
        }
    }
    results = [
        {
            "doc_id": "doc1",
            "chunk_index": 2,
            "page": 2,
            "parent_id": "doc1:sec:3",
            "text": "C" * 500,
        }
    ]

    backfilled = backfill_results(results, parent_map)

    assert len(backfilled) == 1
    item = backfilled[0]
    # 命中块 C 占 500 字符，加上相邻块最多到 2000 字符 / 2 页。
    assert item["parent_chunk_indices"] == [1, 2, 3]
    assert item["parent_pages"] == [1, 2]
    assert item["parent_chunk_count"] == 3
    assert item["parent_text"].split("\n") == ["B" * 500, "C" * 500, "D" * 500]
    assert "parent_text" not in results[0]
    assert "parent_pages" not in results[0]


def test_backfill_results_never_truncates_single_chunk() -> None:
    """字符上限只决定是否加入相邻整块，不会截断命中块文本。"""
    long_text = "X" * 1800
    parent_map = {
        "doc1:sec:3": {
            "parent_id": "doc1:sec:3",
            "children": [
                {"chunk_index": 0, "page": 1, "text": "A" * 500},
                {"chunk_index": 1, "page": 1, "text": long_text},
                {"chunk_index": 2, "page": 1, "text": "B" * 500},
            ],
        }
    }
    results = [
        {
            "doc_id": "doc1",
            "chunk_index": 1,
            "page": 1,
            "parent_id": "doc1:sec:3",
            "text": long_text,
        }
    ]

    item = backfill_results(results, parent_map)[0]

    assert item["parent_chunk_indices"] == [1]
    assert item["parent_text"] == long_text


def test_backfill_results_respects_max_pages() -> None:
    """页数上限阻止扩展到第三页，即使字符数还没超。"""
    parent_map = {
        "doc1:sec:3": {
            "parent_id": "doc1:sec:3",
            "children": [
                {"chunk_index": 0, "page": 1, "text": "A" * 100},
                {"chunk_index": 1, "page": 2, "text": "B" * 100},
                {"chunk_index": 2, "page": 3, "text": "C" * 100},
            ],
        }
    }
    results = [
        {
            "doc_id": "doc1",
            "chunk_index": 1,
            "page": 2,
            "parent_id": "doc1:sec:3",
            "text": "B" * 100,
        }
    ]

    item = backfill_results(results, parent_map)[0]

    assert item["parent_chunk_indices"] == [1, 2]
    assert item["parent_pages"] == [2, 3]


def test_backfill_results_supports_custom_window_options() -> None:
    """max_parent_chars / max_parent_pages 可以自定义。"""
    parent_map = {
        "doc1:sec:3": {
            "parent_id": "doc1:sec:3",
            "children": [
                {"chunk_index": 0, "page": 1, "text": "A" * 100},
                {"chunk_index": 1, "page": 1, "text": "B" * 100},
            ],
        }
    }
    results = [
        {
            "doc_id": "doc1",
            "chunk_index": 0,
            "page": 1,
            "parent_id": "doc1:sec:3",
            "text": "A" * 100,
        }
    ]

    item = backfill_results(
        results,
        parent_map,
        max_parent_chars=100,
        max_parent_pages=1,
    )[0]

    assert item["parent_chunk_indices"] == [0]


def test_backfill_results_falls_back_to_child_when_parent_missing() -> None:
    """父块不存在或 chunk_index 找不到时使用 child 自身兜底。"""
    parent_map = {
        "doc1:sec:3": {
            "parent_id": "doc1:sec:3",
            "children": [
                {"chunk_index": 0, "page": 1, "text": "A"},
            ],
        }
    }
    results = [
        {
            "doc_id": "doc2",
            "chunk_index": 4,
            "page": 9,
            "parent_id": "missing",
            "text": "child text",
        },
        {
            "doc_id": "doc1",
            "chunk_index": 99,
            "page": 8,
            "parent_id": "doc1:sec:3",
            "text": "unknown child",
        },
        "not-a-dict",
    ]

    backfilled = backfill_results(results, parent_map)

    assert len(backfilled) == 2
    assert backfilled[0]["parent_text"] == "child text"
    assert backfilled[0]["parent_pages"] == [9]
    assert backfilled[0]["parent_chunk_count"] == 1
    assert backfilled[0]["parent_chunk_indices"] == [4]
    assert backfilled[1]["parent_text"] == "unknown child"
    assert backfilled[1]["parent_pages"] == [8]
    assert backfilled[1]["parent_chunk_indices"] == [99]


@pytest.mark.parametrize(
    ("max_chars", "max_pages"),
    [
        (0, 2),
        (-1, 2),
        (True, 2),
        ("2000", 2),
        (2000, 0),
        (2000, -1),
        (2000, True),
        (2000, "2"),
    ],
)
def test_backfill_results_validates_window_limits(
    max_chars: object,
    max_pages: object,
) -> None:
    """窗口上限不是正整数时抛 ValueError。"""
    with pytest.raises(ValueError):
        backfill_results(
            [],
            {},
            max_parent_chars=max_chars,  # type: ignore[arg-type]
            max_parent_pages=max_pages,  # type: ignore[arg-type]
        )


def test_default_parent_window_constants() -> None:
    """默认窗口参数保持为 2000 字符 / 2 页。"""
    assert DEFAULT_PARENT_MAX_CHARS == 2000
    assert DEFAULT_PARENT_MAX_PAGES == 2
