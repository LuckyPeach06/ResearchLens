"""回填 Qdrant 历史 point 的 company_name / report_year payload。

用途
----
已有 chunk 在写入 Qdrant 时还没有 ``company_name`` 和 ``report_year``
payload 字段。本脚本读取本地 ``data/chunks/*.jsonl``，计算确定性 point id，
只更新已有 point 的 payload，不重新调用 Embedding、不修改向量。

用法
----
    python scripts/backfill_qdrant_payload.py --dry-run
    python scripts/backfill_qdrant_payload.py

返回码
------
    0：回填并校验成功（或 dry-run 完成）
    1：回填后校验不通过
    2：加载 chunk 或访问 Qdrant 失败
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# 允许直接运行 "python scripts/backfill_qdrant_payload.py" 时导入 app 包。
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.rag.chunk_store import CHUNKS_DIR, load_chunks_jsonl
from app.rag.payload_backfill import (
    backfill_payloads,
    verify_payload_backfill,
)
from app.rag.vector_store import ensure_collection, get_qdrant_client

# Windows 控制台默认编码不一定是 UTF-8，避免中文输出乱码。
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")


def parse_args() -> argparse.Namespace:
    """解析命令行参数。

    返回：
        argparse.Namespace：
        - chunks_dir: chunk JSONL 所在目录，默认 data/chunks；
        - dry_run: 只打印更新计划，不写 Qdrant。
    """
    parser = argparse.ArgumentParser(
        description="回填 Qdrant 已有 point 的 company_name / report_year payload"
    )
    parser.add_argument(
        "--chunks-dir",
        default=str(CHUNKS_DIR),
        help="chunk JSONL 目录，默认 data/chunks",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="只打印分组和点数计划，不连接或修改 Qdrant",
    )
    return parser.parse_args()


def load_chunks_from_dir(chunks_dir: str | Path) -> list[dict]:
    """读取目录下所有 chunk JSONL 文件（排除 failures.json）。

    参数：
        chunks_dir: 存放 *.jsonl 的目录。

    返回：
        合并后的 chunk 列表。

    异常：
        FileNotFoundError: 目录下没有可用的 chunk JSONL 文件。
    """
    root = Path(chunks_dir)
    jsonl_paths = sorted(
        path
        for path in root.glob("*.jsonl")
        if path.name != "failures.json"
    )
    if not jsonl_paths:
        raise FileNotFoundError(f"没有找到 chunk JSONL 文件：{root}")

    chunks: list[dict] = []
    for path in jsonl_paths:
        chunks.extend(load_chunks_jsonl(path))
    return chunks


def main() -> int:
    """执行 payload 回填并输出结果摘要。

    返回：
        0：成功；1：回填校验失败；2：执行异常。
    """
    try:
        args = parse_args()
        chunks = load_chunks_from_dir(args.chunks_dir)
    except Exception as exc:
        print(f"加载 chunk 失败：{type(exc).__name__}: {exc}", file=sys.stderr)
        return 2

    if args.dry_run:
        # dry-run 不连接 Qdrant，也不触发 ensure_collection() 创建索引。
        summary = backfill_payloads(
            client=None,
            collection_name="",
            chunks=chunks,
            dry_run=True,
        )
        print(f"[dry-run] 待回填 chunk 数：{summary['point_count']}")
        print(f"[dry-run] 分组数：{summary['group_count']}")
        for group in summary["groups"]:
            print(
                f"  - code={group['code']} company={group['company_name']} "
                f"report_year={group['report_year']} "
                f"points={len(group['point_ids'])}"
            )
        return 0

    try:
        # ensure_collection() 会在集合存在时补建缺失的 report_year 索引。
        collection_name = ensure_collection()
        client = get_qdrant_client()
        summary = backfill_payloads(
            client=client,
            collection_name=collection_name,
            chunks=chunks,
        )
        verification = verify_payload_backfill(
            client=client,
            collection_name=collection_name,
            chunks=chunks,
        )
    except Exception as exc:
        print(f"回填 Qdrant payload 失败：{type(exc).__name__}: {exc}", file=sys.stderr)
        return 2

    print(f"集合：{collection_name}")
    print(
        f"回填完成：groups={summary['updated_groups']}，"
        f"points={summary['updated_points']}"
    )
    print(
        f"校验结果：expected_total={verification['expected_total']}，"
        f"actual_total={verification['actual_total']}"
    )
    for group in verification["groups"]:
        status = "OK" if group["ok"] else "MISMATCH"
        print(
            f"  - [{status}] code={group['code']} "
            f"report_year={group['report_year']} "
            f"expected={group['expected_count']} actual={group['actual_count']}"
        )

    if not verification["ok"]:
        print("回填校验失败：存在数量不一致的分组", file=sys.stderr)
        return 1
    print("回填校验通过")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
