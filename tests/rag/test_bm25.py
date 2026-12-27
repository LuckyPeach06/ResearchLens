"""BM25 分词、索引构建与检索的离线单元测试。

测试只使用内联 chunk 和 tmp_path，不读取 data/chunks，也不访问网络：
    - 停用词加载与 tokenize 过滤；
    - BM25 索引构建、正分过滤、code 过滤与字段返回；
    - 参数校验和 JSONL 加载。
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

import app.rag.bm25 as bm25_module
from app.rag.bm25 import (
    DEFAULT_B,
    DEFAULT_K1,
    BM25Index,
    bm25_retrieve,
    build_bm25_index,
    clear_bm25_cache,
    load_bm25_index,
    load_stopwords,
    tokenize,
)


def make_bm25_chunk(
    doc_id: str,
    code: str,
    page: int,
    chunk_index: int,
    index_text: str,
    report_year: int = 2025,
) -> dict:
    """构造一条满足 BM25 索引要求的最小 chunk。"""
    return {
        "doc_id": doc_id,
        "code": code,
        "company_name": "中国神华" if code == "601088" else "贵州茅台",
        "report_year": report_year,
        "page": page,
        "section": "第四节 管理层讨论与分析",
        "section_index": 3,
        "parent_id": f"{doc_id}:sec:3",
        "chunk_index": chunk_index,
        "text": index_text.split("\n", 1)[-1],
        "index_text": index_text,
    }


def make_sample_chunks() -> list[dict]:
    """构造三条可用于 BM25 检索的 chunk。"""
    return [
        make_bm25_chunk(
            "doc1",
            "601088",
            19,
            0,
            "【中国神华 601088 2025年 第四节 管理层讨论与分析】\n2025年商品煤产量3.321亿吨",
        ),
        make_bm25_chunk(
            "doc1",
            "601088",
            156,
            1,
            "【中国神华 601088 2025年 第九节 财务报告】\n归属于母公司股东的净利润52,849百万元",
        ),
        make_bm25_chunk(
            "doc2",
            "600519",
            8,
            2,
            "【贵州茅台 600519 2025年 第三节 管理层讨论与分析】\n公司主要业务是茅台酒及系列酒的生产与销售",
        ),
    ]


def test_load_stopwords_skips_comments_and_blank_lines(tmp_path: Path) -> None:
    """停用词文件会跳过空行和注释，并将英文词转小写。"""
    path = tmp_path / "stopwords.txt"
    path.write_text("# 注释\n\n的\nTHE\n  Quit  \n", encoding="utf-8")

    assert load_stopwords(path) == {"的", "the", "quit"}


def test_load_stopwords_rejects_missing_file(tmp_path: Path) -> None:
    """停用词文件不存在时抛 FileNotFoundError。"""
    with pytest.raises(FileNotFoundError):
        load_stopwords(tmp_path / "missing.txt")


def test_tokenize_filters_stopwords_and_punctuation() -> None:
    """分词结果小写、去除停用词和纯标点。"""
    tokens = tokenize("中国神华2025年商品煤产量，是多少？")

    assert "商品煤产量" in tokens
    assert "的" not in tokens
    assert "是" not in tokens
    assert "，" not in tokens
    assert "？" not in tokens
    assert all(token == token.strip().lower() for token in tokens)
    assert tokenize("的 是 ，。？") == []


def test_tokenize_rejects_non_string() -> None:
    """text 不是字符串时抛 ValueError。"""
    with pytest.raises(ValueError):
        tokenize(None)  # type: ignore[arg-type]


def test_build_bm25_index_searches_relevant_chunk() -> None:
    """中文关键词能命中对应 chunk，并返回对齐字段和 index_text。"""
    chunks = make_sample_chunks()
    index = build_bm25_index(chunks)

    assert isinstance(index, BM25Index)
    assert index.k1 == DEFAULT_K1
    assert index.b == DEFAULT_B
    assert index.chunks == chunks
    assert len(index.tokenized_corpus) == 3

    results = index.search("商品煤产量", top_k=5)

    assert results
    assert results[0]["doc_id"] == "doc1"
    assert results[0]["page"] == 19
    assert results[0]["chunk_index"] == 0
    assert results[0]["score"] > 0
    assert results[0]["index_text"].startswith("【中国神华 601088 2025年")
    assert set(results[0]) == {
        "score",
        "doc_id",
        "code",
        "company_name",
        "report_year",
        "page",
        "section",
        "section_index",
        "parent_id",
        "text",
        "index_text",
        "chunk_index",
    }


def test_bm25_search_supports_code_filter() -> None:
    """传入 code 时只在对应公司 chunk 内检索。"""
    index = build_bm25_index(make_sample_chunks())

    results = index.search("主要业务", top_k=5, code="600519")

    assert [item["doc_id"] for item in results] == ["doc2"]
    assert all(item["code"] == "600519" for item in results)


def test_bm25_search_supports_year_filter_before_top_k() -> None:
    """year 过滤在排序和 top_k 截断前生效，不匹配年份不占 top_k 名额。"""
    chunks = [
        # 2024 年 chunk 查询词词频更高，不过滤时 BM25 分数会高于 2025 chunk。
        make_bm25_chunk(
            "doc1",
            "601088",
            1,
            0,
            "【中国神华 601088 2024年 第四节 管理层讨论与分析】\n"
            "商品煤产量 商品煤产量 商品煤产量",
            report_year=2024,
        ),
        make_bm25_chunk(
            "doc2",
            "601088",
            2,
            1,
            "【中国神华 601088 2025年 第四节 管理层讨论与分析】\n"
            "商品煤产量",
            report_year=2025,
        ),
        make_bm25_chunk(
            "doc3",
            "600519",
            3,
            2,
            "【贵州茅台 600519 2025年 第三节 管理层讨论与分析】\n"
            "白酒生产销售",
            report_year=2025,
        ),
        make_bm25_chunk(
            "doc4",
            "600519",
            4,
            3,
            "【贵州茅台 600519 2024年 第三节 管理层讨论与分析】\n"
            "销售渠道覆盖全国",
            report_year=2024,
        ),
        make_bm25_chunk(
            "doc5",
            "600519",
            5,
            4,
            "【贵州茅台 600519 2025年 第三节 管理层讨论与分析】\n"
            "研发投入持续增加",
            report_year=2025,
        ),
    ]
    index = build_bm25_index(chunks)

    # top_k=1 时，若先截断再过滤，2024 高分会占掉唯一名额；
    # 正确行为是在 2025 候选中取第 1 条。
    results = index.search("商品煤产量", top_k=1, year=2025)

    assert len(results) == 1
    assert results[0]["doc_id"] == "doc2"
    assert results[0]["report_year"] == 2025
    assert results[0]["company_name"] == "中国神华"

    # bm25_retrieve 同样透传 year。
    retrieved = bm25_retrieve("商品煤产量", index=index, top_k=1, year=2024)
    assert [item["doc_id"] for item in retrieved] == ["doc1"]
    assert retrieved[0]["report_year"] == 2024


def test_bm25_search_returns_empty_when_no_positive_score() -> None:
    """没有正分候选或查询词全被过滤时返回空列表。"""
    index = build_bm25_index(make_sample_chunks())

    assert index.search("不存在的词汇xyz", top_k=5) == []
    assert index.search("的 是 ，。", top_k=5) == []


def test_bm25_search_respects_top_k_and_stable_order() -> None:
    """top_k 会截断结果，同分时保持原始 chunk 顺序。"""
    chunks = [
        make_bm25_chunk(
            "doc1", "601088", 1, 0, "【中国神华 601088 2025年 第一节 释义】\n营业收入"
        ),
        make_bm25_chunk(
            "doc1", "601088", 2, 1, "【中国神华 601088 2025年 第一节 释义】\n营业收入"
        ),
        make_bm25_chunk(
            "doc2", "600519", 8, 2, "【贵州茅台 600519 2025年 第三节 管理层讨论与分析】\n公司主要业务是白酒生产销售"
        ),
        make_bm25_chunk(
            "doc2", "600519", 9, 3, "【贵州茅台 600519 2025年 第三节 管理层讨论与分析】\n销售渠道覆盖全国"
        ),
        make_bm25_chunk(
            "doc2", "600519", 10, 4, "【贵州茅台 600519 2025年 第三节 管理层讨论与分析】\n生产基地位于赤水河畔"
        ),
        make_bm25_chunk(
            "doc2", "600519", 11, 5, "【贵州茅台 600519 2025年 第三节 管理层讨论与分析】\n品牌价值持续提升"
        ),
    ]
    index = build_bm25_index(chunks)

    results = index.search("营业收入", top_k=1)

    assert len(results) == 1
    assert results[0]["chunk_index"] == 0


@pytest.mark.parametrize(
    ("query", "top_k", "code"),
    [
        ("", 5, None),
        ("   ", 5, None),
        (None, 5, None),
        ("测试", 0, None),
        ("测试", -1, None),
        ("测试", True, None),
        ("测试", "5", None),
        ("测试", 5, "12345"),
        ("测试", 5, "abcdef"),
    ],
)
def test_bm25_search_validates_params(
    query: object,
    top_k: object,
    code: object,
) -> None:
    """非法 query / top_k / code 抛 ValueError。"""
    index = build_bm25_index(make_sample_chunks())
    with pytest.raises(ValueError):
        index.search(query, top_k=top_k, code=code)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "chunks",
    [
        [],
        "not-list",
        [{"index_text": ""}],
        [{"index_text": "   "}],
        [{"index_text": None}],
    ],
)
def test_build_bm25_index_rejects_invalid_chunks(chunks: object) -> None:
    """chunks 非法、为空或缺少有效 index_text 时抛 ValueError。"""
    with pytest.raises(ValueError):
        build_bm25_index(chunks)  # type: ignore[arg-type]


@pytest.mark.parametrize("year", [0, -1, True, False, 1.5, "2025"])
def test_bm25_search_rejects_invalid_year(year: object) -> None:
    """year 传入时必须是正整数。"""
    index = build_bm25_index(make_sample_chunks())
    with pytest.raises(ValueError, match="year"):
        index.search("商品煤产量", top_k=5, year=year)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("k1", "b"),
    [
        (-1.0, 0.75),
        (True, 0.75),
        ("1.5", 0.75),
        (1.5, -0.1),
        (1.5, 1.1),
        (1.5, True),
    ],
)
def test_build_bm25_index_validates_k1_and_b(k1: object, b: object) -> None:
    """k1/b 不合法时抛 ValueError。"""
    with pytest.raises(ValueError):
        build_bm25_index(make_sample_chunks(), k1=k1, b=b)  # type: ignore[arg-type]


def test_load_bm25_index_reads_jsonl_files(tmp_path: Path) -> None:
    """load_bm25_index 能从 JSONL 文件构建索引，并排除 failures.json。"""
    chunks = make_sample_chunks()
    path = tmp_path / "chunks.jsonl"
    path.write_text(
        "\n".join(json.dumps(chunk, ensure_ascii=False) for chunk in chunks) + "\n",
        encoding="utf-8",
    )
    (tmp_path / "failures.json").write_text("{}", encoding="utf-8")

    index = load_bm25_index([path])

    assert len(index.chunks) == 3
    assert index.source_files == [str(path)]


def test_bm25_retrieve_uses_given_index_without_loading_disk() -> None:
    """传入已构建的 index 时直接检索，不读取 data/chunks。"""
    index = build_bm25_index(make_sample_chunks())

    results = bm25_retrieve("研发费用", top_k=5, index=index)

    assert results == []


def test_load_bm25_index_rejects_empty_file_list() -> None:
    """没有任何 JSONL 文件时抛 FileNotFoundError。"""
    with pytest.raises(FileNotFoundError):
        load_bm25_index([])


def test_load_bm25_index_reuses_cache_and_invalidates_on_changes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """相同文件与参数复用缓存；文件内容、参数变化或 clear 后重建。"""
    clear_bm25_cache()
    chunks = make_sample_chunks()
    path = tmp_path / "chunks.jsonl"
    path.write_text(
        "\n".join(json.dumps(chunk, ensure_ascii=False) for chunk in chunks) + "\n",
        encoding="utf-8",
    )
    load_calls: list[Path] = []
    original = bm25_module.load_chunks_jsonl

    def counting_load(target: Path) -> list[dict]:
        load_calls.append(target)
        return original(target)

    monkeypatch.setattr(bm25_module, "load_chunks_jsonl", counting_load)

    first = load_bm25_index([path])
    second = load_bm25_index([path])
    assert second is first
    assert len(load_calls) == 1

    # 文件大小/mtime 变化触发缓存失效并重建。
    path.write_text(
        "\n".join(
            json.dumps(chunk, ensure_ascii=False) for chunk in chunks + chunks[:1]
        ) + "\n",
        encoding="utf-8",
    )
    third = load_bm25_index([path])
    assert third is not first
    assert len(third.chunks) == 4
    assert len(load_calls) == 2

    # k1 参数变化不复用缓存。
    fourth = load_bm25_index([path], k1=1.2)
    assert fourth is not third
    assert fourth.k1 == 1.2

    # clear_bm25_cache 后强制重建。
    clear_bm25_cache()
    fifth = load_bm25_index([path], k1=1.2)
    assert fifth is not fourth
    assert len(load_calls) == 4
