"""Qdrant payload 回填工具。

用途
----
为已经写入 Qdrant 的历史 chunk 补齐新增的 payload 字段
``company_name`` 和 ``report_year``：

- 从本地 ``data/chunks/*.jsonl`` 读取 chunk 元数据；
- 用确定性 point id（doc_id + chunk_index 的 UUID5）定位 Qdrant 中已有的点；
- 只调用 ``set_payload`` 合并字段，不重新调用 Embedding、不修改向量、
  不改变集合点数；
- 提供回填后的按 ``code + report_year`` 过滤计数校验。

本模块不打印、不解析命令行参数，命令行入口见
``scripts/backfill_qdrant_payload.py``。
"""

from __future__ import annotations

from typing import Any

from qdrant_client import QdrantClient
from qdrant_client.http import models

from app.common.validation import validate_positive_int
from app.rag.indexer import build_point_id


def plan_payload_updates(chunks: list[dict]) -> list[dict[str, Any]]:
    """根据 chunk 列表生成按 ``(code, report_year)`` 分组的 payload 更新计划。

    参数
    ----
    chunks:
        从 chunk JSONL 读取的 chunk 字典列表；每项必须包含 doc_id、
        chunk_index、code、company_name、report_year。

    返回
    ----
    list[dict]
        按 ``(code, report_year)`` 排序的更新计划，每项包含：
        - code: 股票代码字符串
        - company_name: 公司简称
        - report_year: 年报年度整数
        - point_ids: 该分组对应的确定性 Qdrant point id 列表

    异常
    ----
    ValueError
        chunk 不是字典、缺少必要字段、字段值非法，或同一个 point id
        出现重复时抛出。
    """
    grouped: dict[tuple[str, int], dict[str, Any]] = {}
    seen_point_ids: set[str] = set()

    for index, chunk in enumerate(chunks):
        # 逐条校验必需字段，保证生成的 point id 与 payload 都可信。
        if not isinstance(chunk, dict):
            raise ValueError(f"第 {index} 个 chunk 必须是字典")

        required_fields = (
            "doc_id",
            "chunk_index",
            "code",
            "company_name",
            "report_year",
        )
        missing_fields = [
            field for field in required_fields if field not in chunk
        ]
        if missing_fields:
            raise ValueError(
                f"第 {index} 个 chunk 缺少字段：{', '.join(missing_fields)}"
            )

        code = str(chunk["code"]).strip()
        if not code:
            raise ValueError(f"第 {index} 个 chunk 的 code 不能为空")

        company_name = str(chunk.get("company_name") or "").strip()
        if not company_name:
            raise ValueError(
                f"第 {index} 个 chunk 的 company_name 不能为空"
            )

        report_year = validate_positive_int(
            chunk.get("report_year"),
            "report_year",
        )

        point_id = build_point_id(
            str(chunk["doc_id"]),
            chunk["chunk_index"],
        )
        if point_id in seen_point_ids:
            raise ValueError(
                f"第 {index} 个 chunk 的 point id 重复：{point_id}"
            )
        seen_point_ids.add(point_id)

        # 同一 (code, report_year) 合并为一次 set_payload，减少 Qdrant 调用次数。
        key = (code, report_year)
        group = grouped.get(key)
        if group is None:
            group = {
                "code": code,
                "company_name": company_name,
                "report_year": report_year,
                "point_ids": [],
            }
            grouped[key] = group
        elif group["company_name"] != company_name:
            raise ValueError(
                f"同一 (code, report_year) 出现多个公司名："
                f"{group['company_name']!r} / {company_name!r}"
            )
        group["point_ids"].append(point_id)

    return [grouped[key] for key in sorted(grouped)]


def backfill_payloads(
    client: QdrantClient | None,
    collection_name: str,
    chunks: list[dict],
    *,
    dry_run: bool = False,
) -> dict[str, Any]:
    """把 company_name / report_year 回填到 Qdrant 已存在的 point payload。

    参数
    ----
    client:
        Qdrant 客户端；dry_run=True 时可以为 None。
    collection_name:
        目标集合名。
    chunks:
        本地 chunk 列表，用于确定 point id 和 payload 值。
    dry_run:
        True 时只生成更新计划，不调用 Qdrant。

    返回
    ----
    dict
        包含 dry_run、groups、group_count、point_count、updated_groups、
        updated_points。dry_run=True 时 updated_* 均为 0。

    异常
    ----
    ValueError
        chunk 数据非法；或非 dry_run 调用时 client 为 None。
    RuntimeError
        Qdrant set_payload 调用失败。
    """
    groups = plan_payload_updates(chunks)
    summary: dict[str, Any] = {
        "dry_run": dry_run,
        "groups": groups,
        "group_count": len(groups),
        "point_count": sum(len(group["point_ids"]) for group in groups),
        "updated_groups": 0,
        "updated_points": 0,
    }
    if dry_run:
        return summary

    if client is None:
        raise ValueError("非 dry_run 回填必须提供 Qdrant client")

    # 按分组只更新 payload，不重算向量、不改变集合点数。
    for group in groups:
        payload = {
            "company_name": group["company_name"],
            "report_year": group["report_year"],
        }
        try:
            client.set_payload(
                collection_name=collection_name,
                payload=payload,
                points=group["point_ids"],
                wait=True,
            )
        except Exception as exc:
            raise RuntimeError(
                f"回填 Qdrant payload 失败：code={group['code']}, "
                f"report_year={group['report_year']}（{exc}）"
            ) from exc
        summary["updated_groups"] += 1
        summary["updated_points"] += len(group["point_ids"])

    return summary


def verify_payload_backfill(
    client: QdrantClient,
    collection_name: str,
    chunks: list[dict],
) -> dict[str, Any]:
    """校验回填结果：集合总点数与每个 code/year 分组的过滤计数。

    参数
    ----
    client:
        Qdrant 客户端。
    collection_name:
        目标集合名。
    chunks:
        本地 chunk 列表。

    返回
    ----
    dict
        包含 ok、expected_total、actual_total、groups；groups 中每项
        记录 code、company_name、report_year、expected_count、actual_count、ok。

    异常
    ----
    ValueError
        chunk 数据非法。
    RuntimeError
        Qdrant 查询失败。
    """
    groups = plan_payload_updates(chunks)

    try:
        actual_total = client.count(
            collection_name=collection_name,
            exact=True,
        ).count
    except Exception as exc:
        raise RuntimeError(
            f"统计 Qdrant 集合点数失败：{collection_name}（{exc}）"
        ) from exc

    # 逐组用 code + report_year 过滤计数，确认每个分组的 payload 都能被筛出。
    group_results: list[dict[str, Any]] = []
    for group in groups:
        count_filter = models.Filter(
            must=[
                models.FieldCondition(
                    key="code",
                    match=models.MatchValue(value=group["code"]),
                ),
                models.FieldCondition(
                    key="report_year",
                    match=models.MatchValue(value=group["report_year"]),
                ),
            ]
        )
        try:
            actual_count = client.count(
                collection_name=collection_name,
                count_filter=count_filter,
                exact=True,
            ).count
        except Exception as exc:
            raise RuntimeError(
                f"校验 Qdrant payload 失败：code={group['code']}, "
                f"report_year={group['report_year']}（{exc}）"
            ) from exc

        expected_count = len(group["point_ids"])
        group_results.append(
            {
                "code": group["code"],
                "company_name": group["company_name"],
                "report_year": group["report_year"],
                "expected_count": expected_count,
                "actual_count": actual_count,
                "ok": actual_count == expected_count,
            }
        )

    expected_total = len(chunks)
    ok = actual_total == expected_total and all(
        item["ok"] for item in group_results
    )
    return {
        "ok": ok,
        "expected_total": expected_total,
        "actual_total": actual_total,
        "groups": group_results,
    }


__all__ = [
    "backfill_payloads",
    "plan_payload_updates",
    "verify_payload_backfill",
]
