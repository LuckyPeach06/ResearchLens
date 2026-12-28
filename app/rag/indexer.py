"""chunk 向量化与写入 Qdrant。

处理链路：
    data/chunks/*.jsonl
      -> load_chunks_jsonl()  读回 chunk
      -> embed_texts()        用 index_text 生成 1024 维向量
      -> PointStruct          拼 point id、vector 和 payload
      -> upsert()             写入 research_lens_docs 集合

point id 使用 doc_id + chunk_index 的 UUID5，保证重跑时覆盖同一个点，
不会因为重复索引产生多余数据。
"""

from __future__ import annotations

import uuid
from pathlib import Path

from qdrant_client.http import models

from app.common.validation import (
    validate_non_negative_int,
    validate_positive_int,
)
from app.rag.chunk_store import (
    CHUNKS_DIR,
    REQUIRED_CHUNK_FIELDS,
    build_chunk_header,
    load_chunks_jsonl,
)
from app.rag.embedding import DEFAULT_BATCH_SIZE, embed_texts
from app.rag.vector_store import ensure_collection, get_qdrant_client


def build_point_id(doc_id: str, chunk_index: int) -> str:
    """根据文档 ID 和 chunk 编号生成确定性的 Qdrant point id。

    参数：
        doc_id: 巨潮公告 ID。
        chunk_index: 文档内从 0 开始的 chunk 编号。

    返回：
        UUID5 字符串，同一 doc_id + chunk_index 每次生成结果一致。

    异常：
        ValueError: doc_id 为空，或 chunk_index 不是非负整数。
    """
    doc_id_text = str(doc_id).strip()
    if not doc_id_text:
        raise ValueError("doc_id 不能为空")
    chunk_index = validate_non_negative_int(chunk_index, "chunk_index")

    # 使用 UUID5 确定性 ID，重跑索引时 upsert 覆盖同一 point 而非重复追加。
    name = f"research-lens:{doc_id_text}:{chunk_index}"
    return str(uuid.uuid5(uuid.NAMESPACE_URL, name))


def _validate_chunk_for_index(chunk: object, index: int) -> None:
    """校验单个 chunk 是否满足写入 Qdrant 的要求。

    参数：
        chunk: 待校验的 chunk。
        index: chunk 在本次输入列表中的位置，用于错误信息。

    异常：
        ValueError: chunk 不是字典、缺少字段、类型非法，
            Header 元数据（company_name/code/report_year/section）非法，
            或 index_text 首行与元数据生成的完整 Chunk Header 不一致。
    """
    if not isinstance(chunk, dict):
        raise ValueError(f"第 {index} 个 chunk 必须是字典")

    missing_fields = [
        field for field in REQUIRED_CHUNK_FIELDS if field not in chunk
    ]
    if missing_fields:
        raise ValueError(
            f"第 {index} 个 chunk 缺少字段: {', '.join(missing_fields)}"
        )

    doc_id = str(chunk.get("doc_id") or "").strip()
    if not doc_id:
        raise ValueError(f"第 {index} 个 chunk 的 doc_id 不能为空")

    chunk_index = validate_non_negative_int(
        chunk.get("chunk_index"),
        f"第 {index} 个 chunk 的 chunk_index",
    )

    if not isinstance(chunk.get("text"), str):
        raise ValueError(f"第 {index} 个 chunk 的 text 必须是字符串")

    index_text = chunk.get("index_text")
    if not isinstance(index_text, str) or not index_text.strip():
        raise ValueError(f"第 {index} 个 chunk 的 index_text 不能为空")

    # 严格校验 Chunk Header：必须与 chunk 元数据按
    # 【公司名 股票代码 年份 章节标题】生成的 Header 完全一致，
    # 不允许缺公司名、代码、年份、章节或顺序不一致。
    try:
        expected_header = build_chunk_header(chunk)
    except ValueError as exc:
        raise ValueError(
            f"第 {index} 个 chunk 的 Chunk Header 元数据不合法：{exc}"
        ) from exc

    # index_text 首行必须与元数据 Header 完全一致，避免索引与引用元数据脱节。
    actual_header = index_text.splitlines()[0].strip()
    if actual_header != expected_header:
        raise ValueError(
            f"第 {index} 个 chunk 的 index_text Header 与元数据不一致："
            f"期望 {expected_header}，实际 {actual_header}"
        )


def _build_payload(chunk: dict) -> dict:
    """把 chunk 中需要随向量保存的字段整理成 Qdrant payload。

    参数：
        chunk: 已通过校验的 chunk 字典。

    返回：
        dict，包含定位字段、展示正文、Chunk Header 文本以及用于召回过滤
        的 company_name / report_year 元数据。
    """
    return {
        "doc_id": str(chunk["doc_id"]),
        "code": str(chunk["code"]),
        "company_name": str(chunk["company_name"]),
        "report_year": int(chunk["report_year"]),
        "page": chunk["page"],
        "section": chunk["section"],
        "section_index": chunk["section_index"],
        "parent_id": chunk["parent_id"],
        "chunk_index": chunk["chunk_index"],
        "text": chunk["text"],
        "index_text": chunk["index_text"],
    }


def index_chunks(
    chunks: list[dict],
    batch_size: int = DEFAULT_BATCH_SIZE,
) -> dict:
    """把一批 chunk 向量化并写入 Qdrant 集合。

    参数：
        chunks: chunk 字典列表，每项必须包含 REQUIRED_CHUNK_FIELDS，
            且 index_text 首行必须与元数据生成的完整 Chunk Header 一致
            （例如【公司名 股票代码 年份 章节标题】）。
        batch_size: 每批处理多少个 chunk，默认 10。

    返回：
        dict，包含：
            collection: 目标集合名；
            chunks: 本次处理的 chunk 数量；
            batches: 实际写入批次数；
            points: 写入完成后集合的精确点数。

    异常：
        ValueError: chunks 或 batch_size 非法，或某个 chunk 字段不满足要求。
        RuntimeError: Embedding 调用失败、Qdrant 写入失败或计数失败。
    """
    if not isinstance(chunks, list):
        raise ValueError("chunks 必须是列表")
    batch_size = validate_positive_int(batch_size, "batch_size")

    # 先完整校验，避免跑到中途才因为某个坏 chunk 留下半批数据。
    for index, chunk in enumerate(chunks):
        _validate_chunk_for_index(chunk, index)

    # 集合必须存在，且维度/距离配置与 embedding 保持一致。
    collection_name = ensure_collection()
    client = get_qdrant_client()

    batch_count = 0
    for start in range(0, len(chunks), batch_size):
        batch = chunks[start:start + batch_size]

        # 用 index_text 而不是裸 text 做 embedding，确保 Chunk Header 生效。
        vectors = embed_texts(
            [str(chunk["index_text"]) for chunk in batch],
            batch_size=batch_size,
        )
        if len(vectors) != len(batch):
            raise RuntimeError(
                f"Embedding 返回数量与 chunk 数量不一致："
                f"{len(vectors)} != {len(batch)}"
            )

        # 每条 chunk 对应一个确定 point：向量来自 index_text，payload 保留引用字段。
        points = [
            models.PointStruct(
                id=build_point_id(
                    str(chunk["doc_id"]),
                    int(chunk["chunk_index"]),
                ),
                vector=vector,
                payload=_build_payload(chunk),
            )
            for chunk, vector in zip(batch, vectors)
        ]

        try:
            client.upsert(
                collection_name=collection_name,
                points=points,
                wait=True,
            )
        except Exception as exc:
            raise RuntimeError(
                f"写入 Qdrant 失败（批次 {batch_count + 1}，"
                f"chunk {start}-{start + len(batch) - 1}）：{exc}"
            ) from exc

        batch_count += 1

    try:
        point_count = client.count(
            collection_name=collection_name,
            exact=True,
        ).count
    except Exception as exc:
        raise RuntimeError(
            f"统计 Qdrant 点数失败：{collection_name}（{exc}）"
        ) from exc

    return {
        "collection": collection_name,
        "chunks": len(chunks),
        "batches": batch_count,
        "points": point_count,
    }


def index_jsonl_files(
    paths: list[str | Path] | None = None,
    batch_size: int = DEFAULT_BATCH_SIZE,
) -> dict:
    """读取一个或多个 chunk JSONL 文件并写入 Qdrant。

    参数：
        paths: JSONL 文件路径列表；为 None 时扫描 data/chunks/*.jsonl，
            并排除 failures.json。
        batch_size: 每批处理的 chunk 数量，默认 10。

    返回：
        dict，包含 index_chunks() 的统计，并额外带：
            files: 每个文件路径对应的 chunk 数量；
            count_matches: Qdrant 点数是否等于本次 chunk 总数。

    异常：
        FileNotFoundError: 没有找到任何 JSONL 文件。
        ValueError: chunk 字段不满足要求。
        RuntimeError: 读取、Embedding 或写入 Qdrant 失败。
    """
    if paths is None:
        jsonl_paths = sorted(
            path
            for path in CHUNKS_DIR.glob("*.jsonl")
            if path.name != "failures.json"
        )
    else:
        jsonl_paths = [Path(path) for path in paths]

    if not jsonl_paths:
        raise FileNotFoundError(f"没有找到 chunk JSONL 文件：{CHUNKS_DIR}")

    all_chunks: list[dict] = []
    file_counts: dict[str, int] = {}
    for path in jsonl_paths:
        file_chunks = load_chunks_jsonl(path)
        all_chunks.extend(file_chunks)
        file_counts[str(path)] = len(file_chunks)

    result = index_chunks(all_chunks, batch_size=batch_size)
    result["files"] = file_counts
    result["count_matches"] = result["points"] == len(all_chunks)
    return result
