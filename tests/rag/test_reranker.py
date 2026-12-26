"""Rerank 模块的单元测试。

这些测试不访问网络，也不调用真实混合检索：
    - 校验 query / top_k / candidate_k / candidates 参数；
    - 验证空候选、空文本过滤、原始排名与候选索引对齐；
    - mock HTTP 响应，验证请求参数、排序、截断和字段保留；
    - 验证配置缺失、HTTP 异常、非法 JSON 和响应结构异常；
    - 验证 rerank_retrieve 向 hybrid_retrieve 传递的候选数量。
"""

from __future__ import annotations

import math

import httpx
import pytest

import app.rag.reranker as reranker_module
from app.rag.reranker import rerank, rerank_retrieve


def make_candidate(
    doc_id: str,
    chunk_index: int,
    text: object,
    *,
    score: float = 0.5,
) -> dict:
    """构造一条混合检索候选结果。"""
    return {
        "doc_id": doc_id,
        "code": "601088",
        "page": 17,
        "section": "第三节 管理层讨论与分析",
        "section_index": 3,
        "parent_id": f"{doc_id}:sec:3",
        "chunk_index": chunk_index,
        "text": text,
        "score": score,
        "dense_rank": chunk_index + 1,
        "bm25_rank": chunk_index + 1,
    }


def make_rerank_payload(*pairs: tuple[object, object]) -> dict:
    """根据 (index, relevance_score) 对构造 Rerank 响应 JSON。"""
    return {
        "output": {
            "results": [
                {"index": index, "relevance_score": score}
                for index, score in pairs
            ]
        }
    }


class FakeResponse:
    """模拟 httpx.Response 的最小接口。"""

    def __init__(
        self,
        payload: object = None,
        *,
        json_error: Exception | None = None,
        status_code: int = 200,
        text: str = "",
    ) -> None:
        self._payload = payload
        self._json_error = json_error
        self.status_code = status_code
        self.text = text

    def raise_for_status(self) -> None:
        """状态码 >= 400 时抛出与 httpx 一致的 HTTPStatusError。"""
        if self.status_code >= 400:
            request = httpx.Request("POST", "https://example.test/rerank")
            response = httpx.Response(
                self.status_code,
                request=request,
                text=self.text,
            )
            raise httpx.HTTPStatusError(
                "HTTP error",
                request=request,
                response=response,
            )

    def json(self) -> object:
        """返回预设 JSON 或抛出预设异常。"""
        if self._json_error is not None:
            raise self._json_error
        return self._payload


def install_fake_post(
    monkeypatch: pytest.MonkeyPatch,
    *,
    response: FakeResponse | None = None,
    error: Exception | None = None,
) -> list[dict]:
    """替换 reranker 模块中的 httpx.post 并记录调用参数。"""
    calls: list[dict] = []

    def fake_post(url: str, **kwargs: object) -> FakeResponse:
        calls.append({"url": url, **kwargs})
        if error is not None:
            raise error
        assert response is not None
        return response

    monkeypatch.setattr(reranker_module.httpx, "post", fake_post)
    return calls


@pytest.fixture(autouse=True)
def block_real_external_dependencies(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """默认禁止测试意外访问真实 HTTP 或 hybrid_retrieve。"""

    def fail(*args: object, **kwargs: object) -> None:
        raise AssertionError("测试不应访问真实外部依赖")

    monkeypatch.setattr(reranker_module.httpx, "post", fail)
    monkeypatch.setattr(reranker_module, "hybrid_retrieve", fail)


@pytest.fixture(autouse=True)
def configure_rerank_settings(monkeypatch: pytest.MonkeyPatch) -> None:
    """为每个测试提供固定的 rerank 配置，避免依赖本地 .env。"""
    monkeypatch.setattr(reranker_module.settings, "rerank_api_key", "test-rerank-key")
    monkeypatch.setattr(
        reranker_module.settings,
        "rerank_base_url",
        "https://example.test/rerank",
    )
    monkeypatch.setattr(reranker_module.settings, "rerank_model", "gte-rerank-v2")
    monkeypatch.setattr(reranker_module.settings, "embed_api_key", "")
    # 固定关闭 IPv4 优先，避免本机 .env 开启时走 IPv4 分支绕过 fake httpx.post。
    monkeypatch.setattr(reranker_module.settings, "network_prefer_ipv4", False)


def test_rerank_returns_empty_list_for_empty_candidates() -> None:
    """候选为空时直接返回空列表，不调用 rerank API。"""
    assert rerank("商品煤产量", []) == []


def test_rerank_returns_empty_list_when_all_texts_are_blank() -> None:
    """所有候选 text 均为空时直接返回空列表，不调用 rerank API。"""
    candidates = [
        make_candidate("d1", 0, ""),
        make_candidate("d2", 1, "   "),
        make_candidate("d3", 2, None),
    ]

    assert rerank("商品煤产量", candidates) == []


def test_rerank_skips_blank_text_and_maps_original_rank(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """跳过空文本候选后，documents 与 index 映射仍保持正确，original_rank 保留原位置。"""
    candidates = [
        make_candidate("d1", 0, "第一段有效文本", score=0.9),
        make_candidate("d2", 1, "   ", score=0.8),
        make_candidate("d3", 2, None, score=0.7),
        make_candidate("d4", 3, "第四段有效文本", score=0.6),
    ]
    calls = install_fake_post(
        monkeypatch,
        response=FakeResponse(
            make_rerank_payload((1, 0.95), (0, 0.4))
        ),
    )

    results = rerank("商品煤产量", candidates, top_k=5)

    assert len(calls) == 1
    call = calls[0]
    assert call["url"] == "https://example.test/rerank"
    assert call["headers"]["Authorization"] == "Bearer test-rerank-key"
    assert call["headers"]["Content-Type"] == "application/json"
    assert call["json"] == {
        "model": "gte-rerank-v2",
        "input": {
            "query": "商品煤产量",
            "documents": ["第一段有效文本", "第四段有效文本"],
        },
        "parameters": {"top_n": 2},
    }

    assert [item["doc_id"] for item in results] == ["d4", "d1"]
    assert [item["rerank_score"] for item in results] == [0.95, 0.4]
    assert [item["original_rank"] for item in results] == [4, 1]
    assert [item["score"] for item in results] == [0.6, 0.9]
    assert results[1]["page"] == 17
    assert results[1]["section"] == "第三节 管理层讨论与分析"


def test_rerank_prefers_index_text_over_text(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """候选带有 index_text 时，发送给 rerank 的文档应使用 index_text。"""
    candidate = make_candidate("d1", 0, "正文文本")
    candidate["index_text"] = (
        "【中国神华 601088 2025年 第三节 管理层讨论与分析】\n正文文本"
    )
    calls = install_fake_post(
        monkeypatch,
        response=FakeResponse(make_rerank_payload((0, 0.9))),
    )

    rerank("测试查询", [candidate], top_k=1)

    assert calls[0]["json"]["input"]["documents"] == [
        "【中国神华 601088 2025年 第三节 管理层讨论与分析】\n正文文本"
    ]


def test_rerank_sorts_and_respects_top_k(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """结果按 rerank_score 降序排列，并截断到 top_k。"""
    candidates = [
        make_candidate("d1", 0, "文本一"),
        make_candidate("d2", 1, "文本二"),
        make_candidate("d3", 2, "文本三"),
    ]
    install_fake_post(
        monkeypatch,
        response=FakeResponse(
            make_rerank_payload((0, 0.1), (2, 0.9))
        ),
    )

    results = rerank("测试查询", candidates, top_k=2)

    assert [item["doc_id"] for item in results] == ["d3", "d1"]
    assert [item["original_rank"] for item in results] == [3, 1]


def test_rerank_tie_breaks_by_original_rank(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """rerank 分数相同时按原始排名升序排列。"""
    candidates = [
        make_candidate("d1", 0, "文本一"),
        make_candidate("d2", 1, "文本二"),
    ]
    install_fake_post(
        monkeypatch,
        response=FakeResponse(
            make_rerank_payload((1, 0.5), (0, 0.5))
        ),
    )

    results = rerank("测试查询", candidates, top_k=2)

    assert [item["doc_id"] for item in results] == ["d1", "d2"]
    assert [item["original_rank"] for item in results] == [1, 2]


def test_rerank_falls_back_to_embed_api_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """rerank_api_key 为空时回退使用 embed_api_key。"""
    monkeypatch.setattr(reranker_module.settings, "rerank_api_key", "")
    monkeypatch.setattr(reranker_module.settings, "embed_api_key", "embed-key")
    calls = install_fake_post(
        monkeypatch,
        response=FakeResponse(make_rerank_payload((0, 0.8))),
    )

    results = rerank(
        "测试查询",
        [make_candidate("d1", 0, "有效文本")],
        top_k=1,
    )

    assert len(results) == 1
    assert calls[0]["headers"]["Authorization"] == "Bearer embed-key"


def test_rerank_raises_when_api_key_missing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """rerank_api_key 和 embed_api_key 都为空时抛出 RuntimeError。"""
    monkeypatch.setattr(reranker_module.settings, "rerank_api_key", "")
    monkeypatch.setattr(reranker_module.settings, "embed_api_key", "")

    with pytest.raises(RuntimeError, match="未配置 rerank_api_key"):
        rerank("测试查询", [make_candidate("d1", 0, "有效文本")])


def test_rerank_raises_when_model_missing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """未配置 rerank_model 时抛出 RuntimeError。"""
    monkeypatch.setattr(reranker_module.settings, "rerank_model", "")

    with pytest.raises(RuntimeError, match="未配置 rerank_model"):
        rerank("测试查询", [make_candidate("d1", 0, "有效文本")])


def test_rerank_raises_when_base_url_missing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """未配置 rerank_base_url 时抛出 RuntimeError。"""
    monkeypatch.setattr(reranker_module.settings, "rerank_base_url", "")

    with pytest.raises(RuntimeError, match="未配置 rerank_base_url"):
        rerank("测试查询", [make_candidate("d1", 0, "有效文本")])


@pytest.mark.parametrize(
    ("query", "top_k"),
    [
        ("", 5),
        ("   ", 5),
        (None, 5),
        ("测试查询", 0),
        ("测试查询", -1),
        ("测试查询", True),
        ("测试查询", "5"),
    ],
)
def test_rerank_validates_query_and_top_k(
    query: object,
    top_k: object,
) -> None:
    """非法 query 或 top_k 抛出 ValueError。"""
    with pytest.raises(ValueError):
        rerank(query, [make_candidate("d1", 0, "有效文本")], top_k=top_k)


@pytest.mark.parametrize("candidates", [None, "not-list", {}])
def test_rerank_validates_candidates_type(candidates: object) -> None:
    """candidates 不是列表时抛出 ValueError。"""
    with pytest.raises(ValueError, match="candidates 必须是列表"):
        rerank("测试查询", candidates)


def test_rerank_rejects_non_dict_candidate() -> None:
    """候选列表中出现非字典项时抛出 ValueError。"""
    with pytest.raises(ValueError, match="必须是字典"):
        rerank("测试查询", ["not-a-dict"])


def test_rerank_wraps_http_status_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """HTTP 状态错误被包装为 RuntimeError 并保留状态码和响应体。"""
    install_fake_post(
        monkeypatch,
        response=FakeResponse(status_code=400, text="bad request"),
    )

    with pytest.raises(RuntimeError, match="HTTP 400.*bad request"):
        rerank("测试查询", [make_candidate("d1", 0, "有效文本")])


def test_rerank_wraps_network_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """网络错误被包装为 RuntimeError。"""
    install_fake_post(monkeypatch, error=httpx.ConnectError("连接失败"))

    with pytest.raises(RuntimeError, match="Rerank 请求失败"):
        rerank("测试查询", [make_candidate("d1", 0, "有效文本")])


def test_rerank_wraps_invalid_json(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """响应不是合法 JSON 时抛出 RuntimeError。"""
    install_fake_post(
        monkeypatch,
        response=FakeResponse(json_error=ValueError("invalid json")),
    )

    with pytest.raises(RuntimeError, match="不是合法 JSON"):
        rerank("测试查询", [make_candidate("d1", 0, "有效文本")])


@pytest.mark.parametrize(
    "payload",
    [
        [],
        {},
        {"output": {}},
        {"output": {"results": "bad"}},
        {"output": {"results": [{"index": 0, "relevance_score": 0.5}]}},
        {"output": {"results": [1, {"index": 1, "relevance_score": 0.5}]}},
        {
            "output": {
                "results": [
                    {"index": True, "relevance_score": 0.5},
                    {"index": 1, "relevance_score": 0.4},
                ]
            }
        },
        {
            "output": {
                "results": [
                    {"index": "0", "relevance_score": 0.5},
                    {"index": 1, "relevance_score": 0.4},
                ]
            }
        },
        {
            "output": {
                "results": [
                    {"index": -1, "relevance_score": 0.5},
                    {"index": 1, "relevance_score": 0.4},
                ]
            }
        },
        {
            "output": {
                "results": [
                    {"index": 2, "relevance_score": 0.5},
                    {"index": 1, "relevance_score": 0.4},
                ]
            }
        },
        {
            "output": {
                "results": [
                    {"index": 0, "relevance_score": 0.5},
                    {"index": 0, "relevance_score": 0.4},
                ]
            }
        },
        {
            "output": {
                "results": [
                    {"index": 0, "relevance_score": None},
                    {"index": 1, "relevance_score": 0.4},
                ]
            }
        },
        {
            "output": {
                "results": [
                    {"index": 0, "relevance_score": "0.5"},
                    {"index": 1, "relevance_score": 0.4},
                ]
            }
        },
        {
            "output": {
                "results": [
                    {"index": 0, "relevance_score": True},
                    {"index": 1, "relevance_score": 0.4},
                ]
            }
        },
        {
            "output": {
                "results": [
                    {"index": 0, "relevance_score": math.nan},
                    {"index": 1, "relevance_score": 0.4},
                ]
            }
        },
        {
            "output": {
                "results": [
                    {"index": 0, "relevance_score": math.inf},
                    {"index": 1, "relevance_score": 0.4},
                ]
            }
        },
    ],
)
def test_rerank_rejects_invalid_response(
    monkeypatch: pytest.MonkeyPatch,
    payload: object,
) -> None:
    """响应结构、数量、index 或分数不合法时抛出 RuntimeError。"""
    install_fake_post(monkeypatch, response=FakeResponse(payload))
    candidates = [
        make_candidate("d1", 0, "文本一"),
        make_candidate("d2", 1, "文本二"),
    ]

    with pytest.raises(RuntimeError):
        rerank("测试查询", candidates, top_k=5)


def test_rerank_retrieve_passes_candidate_k_to_hybrid_and_top_k_to_rerank(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """rerank_retrieve 用 candidate_k 召回，最终用 top_k 截断重排结果。"""
    hybrid_calls: list[dict] = []

    def fake_hybrid_retrieve(**kwargs: object) -> list[dict]:
        hybrid_calls.append(kwargs)
        return [
            make_candidate("d1", 0, "中国神华商品煤产量", score=0.6),
            make_candidate("d2", 1, "动力煤产量", score=0.5),
        ]

    monkeypatch.setattr(reranker_module, "hybrid_retrieve", fake_hybrid_retrieve)
    calls = install_fake_post(
        monkeypatch,
        response=FakeResponse(
            make_rerank_payload((1, 0.9), (0, 0.3))
        ),
    )

    results = rerank_retrieve(
        "商品煤产量",
        top_k=2,
        candidate_k=5,
        code="601088",
    )

    assert hybrid_calls == [
        {
            "query": "商品煤产量",
            "top_k": 5,
            "candidate_k": 5,
            "code": "601088",
            "year": None,
        }
    ]
    assert calls[0]["json"]["parameters"] == {"top_n": 2}
    assert [item["doc_id"] for item in results] == ["d2", "d1"]
    assert [item["rerank_score"] for item in results] == [0.9, 0.3]
    assert [item["original_rank"] for item in results] == [2, 1]


def test_rerank_retrieve_returns_empty_when_hybrid_returns_empty(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """混合检索无候选时直接返回空列表，不调用 rerank API。"""
    monkeypatch.setattr(reranker_module, "hybrid_retrieve", lambda **kwargs: [])

    assert rerank_retrieve("无结果查询", top_k=5, candidate_k=20) == []


def test_rerank_retrieve_passes_year_to_hybrid(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """显式传入 year 时透传给 hybrid_retrieve。"""
    hybrid_calls: list[dict] = []

    def fake_hybrid_retrieve(**kwargs: object) -> list[dict]:
        hybrid_calls.append(kwargs)
        return []

    monkeypatch.setattr(reranker_module, "hybrid_retrieve", fake_hybrid_retrieve)

    results = rerank_retrieve(
        "商品煤产量",
        top_k=3,
        candidate_k=10,
        code="601088",
        year=2025,
    )

    assert results == []
    assert hybrid_calls == [
        {
            "query": "商品煤产量",
            "top_k": 10,
            "candidate_k": 10,
            "code": "601088",
            "year": 2025,
        }
    ]


@pytest.mark.parametrize("year", [0, -1, True, False, 1.5, "2025"])
def test_rerank_retrieve_rejects_invalid_year(year: object) -> None:
    """year 传入时必须是正整数。"""
    with pytest.raises(ValueError, match="year"):
        rerank_retrieve("测试查询", year=year)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("query", "top_k", "candidate_k"),
    [
        ("", 5, 20),
        ("测试查询", 0, 20),
        ("测试查询", 5, 0),
        ("测试查询", True, 20),
        ("测试查询", 5, False),
        ("测试查询", "5", 20),
        ("测试查询", 5, "20"),
    ],
)
def test_rerank_retrieve_validates_arguments(
    query: object,
    top_k: object,
    candidate_k: object,
) -> None:
    """rerank_retrieve 的 query / top_k / candidate_k 不合法时抛出 ValueError。"""
    with pytest.raises(ValueError):
        rerank_retrieve(query, top_k=top_k, candidate_k=candidate_k)
