"""把单份年报 PDF 导出为 chunk JSONL。

用法：
    python scripts/export_chunks.py \
        --pdf data/pdfs/601088_2026-03-31_1225064293.pdf

说明：
    - 默认读取 PDF 同 stem 的 .json sidecar 元数据；
    - 默认输出到 data/chunks/，文件名沿用 PDF 的 stem，例如
      data/chunks/601088_2026-03-31_1225064293.jsonl；
    - 处理链路：extract_pages -> build_chunks -> add_index_text
      -> write_chunks_jsonl；
    - 只做本地文本处理和 JSONL 落盘，不调用 embedding，
      不写 Qdrant 或 DuckDB。
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

# 允许直接运行 "python scripts/export_chunks.py" 时，
# 能从项目根目录导入 app 包。
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")

from app.data.disclosures import load_metadata
from app.rag.chunk_store import (
    CHUNKS_DIR,
    add_index_text,
    write_chunks_jsonl,
)
from app.rag.chunker import build_chunks
from app.rag.pdf_parser import extract_pages


def parse_args() -> argparse.Namespace:
    """解析命令行参数。

    --pdf         : 年报 PDF 路径，必填
    --metadata    : 公告元数据 JSON 路径，默认 PDF 同 stem 的 .json
    --output-dir  : JSONL 输出目录，默认 data/chunks
    --max-chars   : 单个 chunk 的最大字符数，默认 1000
    """
    parser = argparse.ArgumentParser(description="导出单份年报 PDF 的 chunk JSONL")
    parser.add_argument("--pdf", required=True, help="年报 PDF 路径")
    parser.add_argument(
        "--metadata",
        default=None,
        help="公告元数据 JSON 路径，默认使用 PDF 同 stem 的 .json",
    )
    parser.add_argument(
        "--output-dir",
        default=str(CHUNKS_DIR),
        help=f"JSONL 输出目录，默认 {CHUNKS_DIR}",
    )
    parser.add_argument(
        "--max-chars",
        type=int,
        default=1000,
        help="单个 chunk 的最大字符数，默认 1000",
    )
    return parser.parse_args()


def main() -> int:
    """执行单份 PDF 的切块与 JSONL 导出。

    返回：
        0：导出成功；
        1：文件、元数据、切块或写入失败。
    """
    args = parse_args()
    pdf_path = Path(args.pdf)
    metadata_path = (
        Path(args.metadata)
        if args.metadata
        else pdf_path.with_suffix(".json")
    )

    # 元数据缺失时无法生成 doc_id/code，直接失败，避免产出无法引用的 chunk。
    metadata = load_metadata(metadata_path)
    if metadata is None:
        print(f"导出失败：无法读取元数据 {metadata_path}")
        return 1

    try:
        pages = extract_pages(pdf_path)
        chunks = build_chunks(pages, metadata, max_chars=args.max_chars)
        enriched_chunks = add_index_text(chunks)
        output_path = Path(args.output_dir) / f"{pdf_path.stem}.jsonl"
        written_path = write_chunks_jsonl(enriched_chunks, output_path)
    except (
        ValueError,
        OSError,
        RuntimeError,
        KeyError,
        AttributeError,
        TypeError,
    ) as exc:
        print(f"导出失败：{exc}")
        return 1

    # 输出摘要，方便确认导出文件、chunk 数量和长度上限。
    summary = {
        "pdf": str(pdf_path),
        "metadata": str(metadata_path),
        "output": str(written_path),
        "doc_id": metadata.get("doc_id"),
        "code": metadata.get("code"),
        "chunks": len(enriched_chunks),
        "max_text_chars": max(
            (len(chunk["text"]) for chunk in enriched_chunks),
            default=0,
        ),
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
