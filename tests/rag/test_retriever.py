"""dense_retrieve 的单元测试。

这些测试不访问网络，也不连接真实 Qdrant：
    - 校验 query / top_k / code 参数；
    - mock embedding 和 Qdrant 客户端，验证查询参数和结果映射；
    - 验证 embedding / Qdrant 异常的包装。
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

import app.rag.retriever as retriever_module
from app.rag.retriever import dense_retrieve


@pytest.fixture(autouse=True)
def block_real_dependencies(monkeypatch: pytest.MonkeyPatch) -> None:
    """默认禁止测试意外调用真实 embedding 或 Qdrant。

    每个测试如果需要正常流程，会再用 monkeypatch 覆盖成自己的 fake。
    """

    def fail(*args: object, **kwargs: object) -> None:
        raise AssertionError("测试不应访问真实外部依赖")

    monkeypatch.setattr(retriever_module, "embed_text", fail)
    monkeypatch.setattr(retriever_module, "ensure_collection", fail)
    monkeypatch.setattr(retriever_module, "get_qdrant_client", fail)


def install_fake_dependencies(
    monkeypatch: pytest.MonkeyPatch,
    *,
    points: list[SimpleNamespace] | None = None,
    vector: list[float] | None = None,
    embed_error: Exception | None = None,
    query_error: Exception | None = None,
) -> tuple[SimpleNamespace, SimpleNamespace]:
    """安装 fake embedding / ensure_collection / Qdrant 客户端。

    参数：
        monkeypatch: pytest 的 monkeypatch。
        points: 假 Qdrant 返回的 points 列表。
        vector: 假 embedding 返回的查询向量。
        embed_error: 设置后 fake embed_text 抛出该异常。
        query_error: 设置后 fake query_points 抛出该异常。

    返回：
        (fake_client, state)
        fake_client.calls 记录 query_points 的调用参数；
        state.embed_calls 记录 embed_text 的入参；
        state.ensure_calls 记录 ensure_collection 的调用次数。
    """
    state = SimpleNamespace(
        embed_calls=[],
        ensure_calls=0,
    )
    fake_vector = vector if vector is not None else [0.1, 0.2, 0.3]

    def fake_embed(text: str) -> list[float]:
        state.embed_calls.append(text)
        if embed_error is not None:
            raise embed_error
        return fake_vector

    def fake_ensure_collection() -> str:
        state.ensure_calls += 1
        return "research_lens_docs"

    class FakeQdrantClient:
        """只实现 query_points 的假 Qdrant 客户端。"""

        def __init__(self) -> None:
            self.calls: list[dict] = []

        def query_points(self, **kwargs: object) -> SimpleNamespace:
            self.calls.append(kwargs)
            if query_error is not None:
                raise query_error
            return SimpleNamespace(points=points or [])

    fake_client = FakeQdrantClient()

    monkeypatch.setattr(retriever_module, "embed_text", fake_embed)
    monkeypatch.setattr(
        retriever_module,
        "ensure_collection",
        fake_ensure_collection,
    )
    monkeypatch.setattr(
        retriever_module,
        "get_qdrant_client",
        lambda: fake_client,
    )
    return fake_client, state


def make_point(score: float, payload: dict | None) -> SimpleNamespace:
    """构造一个假的 Qdrant ScoredPoint。"""
    return SimpleNamespace(score=score, payload=payload)


def test_dense_retrieve_maps_points_and_passes_query_options(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """不带 code 时 query_filter=None，并把 point 映射为结果字典。"""
    payload = {
        "doc_id": "1225064293",
        "code": "601088",
        "company_name": "中国神华",
        "report_year": 2025,
        "page": 303,
        "section": "第十一节 近 5 年主要财务信息摘要",
        "section_index": 11,
        "parent_id": "1225064293:sec:11",
        "chunk_index": 382,
        "text": "中国神华2025年运营数据概览",
        "index_text": "【中国神华 601088 2025年 第十一节 近 5 年主要财务信息摘要】\n中国神华2025年运营数据概览",
    }
    fake_client, state = install_fake_dependencies(
        monkeypatch,
        points=[
            make_point(0.8218, payload),
            make_point(0.5, None),
        ],
        vector=[0.4, 0.5, 0.6],
    )

    results = dense_retrieve("中国神华2025年营业收入", top_k=3)

    assert state.embed_calls == ["中国神华2025年营业收入"]
    assert state.ensure_calls == 1
    assert len(fake_client.calls) == 1

    call = fake_client.calls[0]
    assert call["collection_name"] == "research_lens_docs"
    assert call["query"] == [0.4, 0.5, 0.6]
    assert call["query_filter"] is None
    assert call["limit"] == 3
    assert call["with_payload"] is True

    assert results == [
        {
            "score": 0.8218,
            **{key: payload[key] for key in payload},
        },
        {
            "score": 0.5,
            "doc_id": None,
            "code": None,
            "company_name": None,
            "report_year": None,
            "page": None,
            "section": None,
            "section_index": None,
            "parent_id": None,
            "chunk_index": None,
            "text": None,
            "index_text": None,
        },
    ]


def test_dense_retrieve_builds_code_filter(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """指定 code 时构造 code == 指定值的 Qdrant filter。"""
    fake_client, _ = install_fake_dependencies(monkeypatch, points=[])

    results = dense_retrieve("贵州茅台营业收入", top_k=5, code="600519")

    assert results == []
    query_filter = fake_client.calls[0]["query_filter"]
    assert query_filter is not None
    assert len(query_filter.must) == 1
    condition = query_filter.must[0]
    assert condition.key == "code"
    assert condition.match.value == "600519"


def test_dense_retrieve_builds_year_filter(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """指定 year 时构造 report_year == 指定年份的 Qdrant filter。"""
    fake_client, _ = install_fake_dependencies(monkeypatch, points=[])

    results = dense_retrieve("商品煤产量", top_k=5, year=2025)

    assert results == []
    query_filter = fake_client.calls[0]["query_filter"]
    assert query_filter is not None
    assert len(query_filter.must) == 1
    condition = query_filter.must[0]
    assert condition.key == "report_year"
    assert condition.match.value == 2025


def test_dense_retrieve_builds_code_and_year_filter(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """同时指定 code/year 时两个条件都存在，Qdrant 按 AND 过滤。"""
    fake_client, _ = install_fake_dependencies(monkeypatch, points=[])

    results = dense_retrieve(
        "商品煤产量",
        top_k=5,
        code="601088",
        year=2025,
    )

    assert results == []
    query_filter = fake_client.calls[0]["query_filter"]
    assert query_filter is not None
    assert len(query_filter.must) == 2
    conditions = {
        condition.key: condition.match.value for condition in query_filter.must
    }
    assert conditions == {"code": "601088", "report_year": 2025}


def test_dense_retrieve_empty_response_returns_empty_list(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Qdrant 没有命中时返回空列表。"""
    install_fake_dependencies(monkeypatch, points=[])

    assert dense_retrieve("测试问题") == []


@pytest.mark.parametrize("query", ["", "   ", None, 123])
def test_dense_retrieve_rejects_invalid_query(query: object) -> None:
    """query 必须是非空字符串。"""
    with pytest.raises(ValueError):
        dense_retrieve(query)  # type: ignore[arg-type]


@pytest.mark.parametrize("top_k", [0, -1, "5", True, False, 1.5])
def test_dense_retrieve_rejects_invalid_top_k(top_k: object) -> None:
    """top_k 必须是非 bool 正整数。"""
    with pytest.raises(ValueError):
        dense_retrieve("测试问题", top_k=top_k)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "code",
    ["abc", "12345", "1234567", "60051a", "", 600519],
)
def test_dense_retrieve_rejects_invalid_code(code: object) -> None:
    """code 传入时必须是 6 位数字字符串。"""
    with pytest.raises(ValueError):
        dense_retrieve("测试问题", code=code)  # type: ignore[arg-type]


@pytest.mark.parametrize("year", [0, -1, True, False, 1.5, "2025", None])
def test_dense_retrieve_rejects_invalid_year_for_non_none(
    monkeypatch: pytest.MonkeyPatch,
    year: object,
) -> None:
    """year 传入时必须是正整数；None 表示不过滤，单独处理。"""
    if year is None:
        fake_client, _ = install_fake_dependencies(monkeypatch, points=[])
        assert dense_retrieve("测试问题", year=None) == []
        assert fake_client.calls[0]["query_filter"] is None
        return

    with pytest.raises(ValueError, match="year"):
        dense_retrieve("测试问题", year=year)  # type: ignore[arg-type]


def test_dense_retrieve_wraps_embedding_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """embedding 异常被包装为 RuntimeError，并保留原始原因。"""
    cause = ValueError("embedding boom")
    install_fake_dependencies(monkeypatch, embed_error=cause)

    with pytest.raises(RuntimeError, match="embedding 请求失败") as exc_info:
        dense_retrieve("测试问题")

    assert exc_info.value.__cause__ is cause


def test_dense_retrieve_wraps_qdrant_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Qdrant 异常被包装为 RuntimeError，并保留原始原因。"""
    cause = RuntimeError("qdrant boom")
    install_fake_dependencies(monkeypatch, query_error=cause)

    with pytest.raises(RuntimeError, match="Qdrant 请求失败") as exc_info:
        dense_retrieve("测试问题")

    assert exc_info.value.__cause__ is cause
