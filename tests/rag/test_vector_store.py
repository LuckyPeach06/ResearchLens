"""Qdrant payload 索引初始化逻辑测试。

测试用 fake client/info 直接验证 _ensure_payload_indexes：
- 缺失的 code / report_year 索引会按正确类型创建；
- 已存在的索引不会重复创建；
- 创建失败时错误信息包含具体字段名。
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from qdrant_client.http import models

import app.rag.vector_store as vector_store


class FakeQdrantClient:
    """记录 create_payload_index 调用参数的假客户端。"""

    def __init__(self, error: Exception | None = None) -> None:
        self.calls: list[dict] = []
        self.error = error

    def create_payload_index(self, **kwargs: object) -> None:
        self.calls.append(kwargs)
        if self.error is not None:
            raise self.error


def make_collection_info(payload_schema: dict) -> SimpleNamespace:
    """构造只带 payload_schema 的假集合信息。"""
    return SimpleNamespace(payload_schema=payload_schema)


def test_ensure_payload_indexes_creates_missing_code_and_year_indexes() -> None:
    """空 payload_schema 时依次创建 code keyword 和 report_year integer 索引。"""
    client = FakeQdrantClient()
    info = make_collection_info({})

    vector_store._ensure_payload_indexes(client, "docs", info)

    assert client.calls == [
        {
            "collection_name": "docs",
            "field_name": "code",
            "field_schema": models.PayloadSchemaType.KEYWORD,
            "wait": True,
        },
        {
            "collection_name": "docs",
            "field_name": "report_year",
            "field_schema": models.PayloadSchemaType.INTEGER,
            "wait": True,
        },
    ]


def test_ensure_payload_indexes_creates_only_missing_year_index() -> None:
    """已有 code 索引时只补建 report_year 索引。"""
    client = FakeQdrantClient()
    info = make_collection_info({"code": object()})

    vector_store._ensure_payload_indexes(client, "docs", info)

    assert len(client.calls) == 1
    assert client.calls[0]["field_name"] == "report_year"
    assert client.calls[0]["field_schema"] == models.PayloadSchemaType.INTEGER


def test_ensure_payload_indexes_skips_existing_indexes() -> None:
    """code 和 report_year 都已存在时不发起任何请求。"""
    client = FakeQdrantClient()
    info = make_collection_info({"code": object(), "report_year": object()})

    vector_store._ensure_payload_indexes(client, "docs", info)

    assert client.calls == []


def test_ensure_payload_indexes_wraps_create_error_with_field_name() -> None:
    """创建索引失败时抛出 RuntimeError，并在错误信息中带字段名。"""
    client = FakeQdrantClient(error=RuntimeError("qdrant down"))
    info = make_collection_info({})

    with pytest.raises(RuntimeError, match="docs.code"):
        vector_store._ensure_payload_indexes(client, "docs", info)
