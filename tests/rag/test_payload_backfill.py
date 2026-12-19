"""Qdrant payload 回填逻辑测试。

使用 fake Qdrant 客户端验证：
- 按 (code, report_year) 分组并生成确定性 point id；
- dry-run 不调用 Qdrant；
- 正式回填只调用 set_payload 合并 payload 字段；
- 回填校验按总数和分组过滤计数判断是否完整。
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from qdrant_client.http import models

from app.rag.indexer import build_point_id
from app.rag.payload_backfill import (
    backfill_payloads,
    plan_payload_updates,
    verify_payload_backfill,
)


def make_chunk(
    doc_id: str,
    chunk_index: int,
    code: str,
    company_name: str,
    report_year: int,
) -> dict:
    """构造回填所需的最小 chunk。"""
    return {
        "doc_id": doc_id,
        "chunk_index": chunk_index,
        "code": code,
        "company_name": company_name,
        "report_year": report_year,
    }


def make_chunks() -> list[dict]:
    """构造跨公司、跨年度的 chunk 集合。"""
    return [
        make_chunk("doc1", 0, "601088", "中国神华", 2025),
        make_chunk("doc1", 1, "601088", "中国神华", 2025),
        make_chunk("doc2", 0, "600519", "贵州茅台", 2025),
        make_chunk("doc3", 0, "601088", "中国神华", 2024),
    ]


class FakeQdrantClient:
    """记录 set_payload 调用并按过滤条件返回 count 的假客户端。"""

    def __init__(self, counts: dict[tuple[str, int], int] | None = None) -> None:
        self.set_payload_calls: list[dict] = []
        self.counts = counts or {}
        self.total_count: int | None = None

    def set_payload(self, **kwargs: object) -> None:
        self.set_payload_calls.append(kwargs)

    def count(self, **kwargs: object) -> SimpleNamespace:
        count_filter = kwargs.get("count_filter")
        if count_filter is None:
            return SimpleNamespace(count=self.total_count if self.total_count is not None else 0)

        values: dict[str, object] = {}
        for condition in count_filter.must:
            values[condition.key] = condition.match.value
        key = (str(values["code"]), int(values["report_year"]))
        return SimpleNamespace(count=self.counts.get(key, 0))


def test_plan_payload_updates_groups_and_builds_point_ids() -> None:
    """按 (code, report_year) 分组，point id 使用确定性 UUID5。"""
    groups = plan_payload_updates(make_chunks())

    assert [group["code"] for group in groups] == ["600519", "601088", "601088"]
    assert [group["report_year"] for group in groups] == [2025, 2024, 2025]

    by_key = {(group["code"], group["report_year"]): group for group in groups}
    assert by_key[("601088", 2025)]["company_name"] == "中国神华"
    assert by_key[("601088", 2025)]["point_ids"] == [
        build_point_id("doc1", 0),
        build_point_id("doc1", 1),
    ]
    assert by_key[("600519", 2025)]["point_ids"] == [build_point_id("doc2", 0)]
    assert by_key[("601088", 2024)]["point_ids"] == [build_point_id("doc3", 0)]


def test_plan_payload_updates_rejects_invalid_chunks() -> None:
    """缺少字段或字段非法时抛 ValueError。"""
    with pytest.raises(ValueError, match="缺少字段"):
        plan_payload_updates([{"doc_id": "doc1"}])
    with pytest.raises(ValueError, match="report_year"):
        plan_payload_updates(
            [make_chunk("doc1", 0, "601088", "中国神华", 0)]
        )


def test_backfill_payloads_dry_run_does_not_touch_qdrant() -> None:
    """dry_run 只返回计划，不调用 Qdrant client。"""
    summary = backfill_payloads(
        client=None,
        collection_name="docs",
        chunks=make_chunks(),
        dry_run=True,
    )

    assert summary["dry_run"] is True
    assert summary["group_count"] == 3
    assert summary["point_count"] == 4
    assert summary["updated_groups"] == 0
    assert summary["updated_points"] == 0


def test_backfill_payloads_calls_set_payload_per_group() -> None:
    """正式回填按分组调用 set_payload，只写入 company_name/report_year。"""
    client = FakeQdrantClient()

    summary = backfill_payloads(
        client=client,
        collection_name="docs",
        chunks=make_chunks(),
    )

    assert summary["updated_groups"] == 3
    assert summary["updated_points"] == 4
    assert len(client.set_payload_calls) == 3
    for call in client.set_payload_calls:
        assert call["collection_name"] == "docs"
        assert set(call["payload"]) == {"company_name", "report_year"}
        assert call["wait"] is True

    payloads = {(call["payload"]["company_name"], call["payload"]["report_year"]) for call in client.set_payload_calls}
    assert payloads == {("中国神华", 2025), ("贵州茅台", 2025), ("中国神华", 2024)}


def test_verify_payload_backfill_reports_success() -> None:
    """总数和每个分组过滤计数一致时校验通过。"""
    client = FakeQdrantClient(
        counts={
            ("600519", 2025): 1,
            ("601088", 2024): 1,
            ("601088", 2025): 2,
        }
    )
    client.total_count = 4

    verification = verify_payload_backfill(client, "docs", make_chunks())

    assert verification["ok"] is True
    assert verification["expected_total"] == 4
    assert verification["actual_total"] == 4
    assert all(group["ok"] for group in verification["groups"])


def test_verify_payload_backfill_detects_mismatch() -> None:
    """分组过滤计数或总数不一致时校验失败。"""
    client = FakeQdrantClient(
        counts={
            ("600519", 2025): 1,
            ("601088", 2024): 0,
            ("601088", 2025): 2,
        }
    )
    client.total_count = 4

    verification = verify_payload_backfill(client, "docs", make_chunks())

    assert verification["ok"] is False
    failed = [group for group in verification["groups"] if not group["ok"]]
    assert [(group["code"], group["report_year"]) for group in failed] == [
        ("601088", 2024)
    ]
