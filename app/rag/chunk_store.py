"""chunk 索引文本与 JSONL 存储。

处理链路：
    build_chunks() 产出的 chunk
      -> build_index_text()   拼出带章节标题的 Chunk Header 索引文本
      -> add_index_text()     复制 chunk 并补充 index_text
      -> write_chunks_jsonl() 原子写入 JSONL
      -> load_chunks_jsonl()  逐行读回并校验

JSONL 约定：
    - 每行一个 JSON 对象，UTF-8，ensure_ascii=False；
    - 必填字段：doc_id / code / company_name / report_year /
      page / section / section_index / parent_id / chunk_index /
      text / index_text；
    - company_name（公司简称）、report_year（年报所属年份）和 code、
      section 一起拼进 Chunk Header，帮助 BM25 和向量检索匹配
      公司名、代码、年份和章节；
    - data/ 已被 .gitignore 忽略，chunks 文件不进入 git。
"""

from __future__ import annotations

import json
from pathlib import Path

from app.common.validation import validate_positive_int

from app.data.db import PROJECT_ROOT

# chunk JSONL 的默认输出目录；data/ 已被 .gitignore 整体忽略。
CHUNKS_DIR = PROJECT_ROOT / "data" / "chunks"

# 写入和读回 JSONL 时必须存在的字段。
# index_text 是带 Chunk Header 的索引文本，缺了它就无法直接向量化或建 BM25。
REQUIRED_CHUNK_FIELDS = (
    "doc_id",
    "code",
    "company_name",
    "report_year",
    "page",
    "section",
    "section_index",
    "parent_id",
    "chunk_index",
    "text",
    "index_text",
)


def _validate_chunk_fields(chunk: dict, label: str) -> None:
    """校验一个 chunk 是否包含 JSONL 所需的全部字段。

    参数：
        chunk: 待校验的 chunk 字典。
        label: 错误信息中的位置描述，例如“第 0 个 chunk”或“chunk JSONL 第 3 行”。

    异常：
        ValueError: chunk 不是字典，或缺少 REQUIRED_CHUNK_FIELDS 中的字段。
    """
    if not isinstance(chunk, dict):
        raise ValueError(f"{label} 必须是字典")

    missing_fields = [
        field for field in REQUIRED_CHUNK_FIELDS if field not in chunk
    ]
    if missing_fields:
        raise ValueError(
            f"{label} 缺少字段: {', '.join(missing_fields)}"
        )


def build_chunk_header(chunk: dict) -> str:
    """根据 chunk 元数据生成完整的 Chunk Header。

    参数：
        chunk: 至少包含 company_name、code、report_year、section 的
            chunk 字典。

    返回：
        str，按固定顺序生成：
        【公司名 股票代码 年份 章节标题】
        例如：【中国神华 601088 2025年 第四节 管理层讨论与分析】；
        section 为空时返回【公司名 股票代码 年份】。

    异常：
        ValueError: chunk 不是字典，缺少必要字段，或 company_name/code
            为空、report_year 不是正整数。
    """
    if not isinstance(chunk, dict):
        raise ValueError("chunk 必须是字典")

    required_header_fields = (
        "company_name",
        "code",
        "report_year",
        "section",
    )
    missing_fields = [
        field for field in required_header_fields if field not in chunk
    ]
    if missing_fields:
        raise ValueError(f"chunk 缺少字段: {', '.join(missing_fields)}")

    company_name = str(chunk.get("company_name") or "").strip()
    if not company_name:
        raise ValueError("chunk['company_name'] 不能为空")

    code = str(chunk.get("code") or "").strip()
    if not code:
        raise ValueError("chunk['code'] 不能为空")

    report_year = validate_positive_int(
        chunk.get("report_year"),
        "chunk['report_year']",
    )

    # Header 顺序固定为【公司名 股票代码 年份 章节标题】，供 BM25/向量召回识别元数据。
    header_parts = [company_name, code, f"{report_year}年"]
    section = chunk["section"]
    section_text = "" if section is None else str(section).strip()
    if section_text:
        header_parts.append(section_text)

    return f"【{' '.join(header_parts)}】"


def build_index_text(chunk: dict) -> str:
    """为单个 chunk 生成带完整 Chunk Header 的索引文本。

    参数：
        chunk: 至少包含 company_name、code、report_year、section、text
            的 chunk 字典。

    返回：
        str，格式为：
            【公司名 股票代码 年份 章节标题】
            text
        示例：
            【中国神华 601088 2025年 第四节 管理层讨论与分析】
            ...chunk 正文...

    异常：
        ValueError: chunk 不是字典，缺少必要字段，缺少 section/text，
            或 text 不是字符串，或 Header 元数据非法。

    说明：
        原始 text 保持不变，用于展示和引用；
        index_text 只用于后续向量化和 BM25 建索引。
    """
    if not isinstance(chunk, dict):
        raise ValueError("chunk 必须是字典")
    if "section" not in chunk or "text" not in chunk:
        raise ValueError("chunk 缺少字段: section/text")

    text = chunk["text"]
    if not isinstance(text, str):
        raise ValueError("chunk['text'] 必须是字符串")

    # 只影响检索索引文本；原始 text 保持原样，用于展示、引用和回查。
    header = build_chunk_header(chunk)
    return f"{header}\n{text}"


def add_index_text(chunks: list[dict]) -> list[dict]:
    """为一批 chunk 补充 index_text，不修改原始 chunk。

    参数：
        chunks: build_chunks() 返回的 chunk 列表。

    返回：
        list[dict]，每个元素是原 chunk 的浅拷贝，并新增 index_text 字段；
        顺序与原列表一致。

    异常：
        ValueError: chunks 不是列表，或其中某个元素不是字典/缺少 section、text。
    """
    if not isinstance(chunks, list):
        raise ValueError("chunks 必须是列表")

    enriched_chunks: list[dict] = []
    for index, chunk in enumerate(chunks):
        if not isinstance(chunk, dict):
            raise ValueError(f"第 {index} 个 chunk 必须是字典")

        # 浅拷贝避免修改调用方传入的原始 chunk 字典。
        enriched_chunk = dict(chunk)
        enriched_chunk["index_text"] = build_index_text(chunk)
        enriched_chunks.append(enriched_chunk)

    return enriched_chunks


def write_chunks_jsonl(chunks: list[dict], path: str | Path) -> Path:
    """把 chunk 列表原子写入 JSONL 文件。

    参数：
        chunks: 每个元素都必须包含 REQUIRED_CHUNK_FIELDS 中的全部字段。
        path: 目标 JSONL 路径，父目录不存在时会自动创建。

    返回：
        实际写入的 Path。

    异常：
        ValueError: chunks 不是列表，或某个 chunk 不是字典/缺少必要字段。
        OSError: 目录创建、临时文件写入或替换失败。
        TypeError: chunk 含有不可 JSON 序列化的值。

    说明：
        先写同目录下的 .tmp 文件，全部写完后再原子替换目标文件；
        中途失败不会留下半截 JSONL。
    """
    if not isinstance(chunks, list):
        raise ValueError("chunks 必须是列表")

    # 先校验全部 chunk，避免写到一半才发现字段缺失。
    for index, chunk in enumerate(chunks):
        _validate_chunk_fields(chunk, f"第 {index} 个 chunk")

    target_path = Path(path)
    target_path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = target_path.with_name(target_path.name + ".tmp")

    try:
        # 先写同目录临时文件，成功后再原子替换，避免中断留下半截 JSONL。
        with temp_path.open("w", encoding="utf-8", newline="\n") as handle:
            for chunk in chunks:
                line = json.dumps(chunk, ensure_ascii=False)
                handle.write(line + "\n")
        temp_path.replace(target_path)
    finally:
        # 成功替换后临时文件已不存在；失败时清理残留。
        temp_path.unlink(missing_ok=True)

    return target_path


def load_chunks_jsonl(path: str | Path) -> list[dict]:
    """读取并校验 chunk JSONL 文件。

    参数：
        path: JSONL 文件路径。

    返回：
        list[dict]，按文件行顺序排列的 chunk 列表；空行会被跳过。

    异常：
        FileNotFoundError: 文件不存在。
        ValueError: 某行不是合法 JSON、不是 JSON 对象，或缺少必要字段。
        OSError: 文件读取失败。

    说明：
        读取时逐行校验 JSON 对象和必要字段，供验证脚本和后续检索模块复用。
    """
    file_path = Path(path)
    if not file_path.is_file():
        raise FileNotFoundError(f"找不到 chunk JSONL 文件：{file_path}")

    chunks: list[dict] = []
    with file_path.open("r", encoding="utf-8") as handle:
        for line_number, raw_line in enumerate(handle, start=1):
            line = raw_line.strip()
            if not line:
                continue

            try:
                chunk = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"chunk JSONL 第 {line_number} 行不是合法 JSON"
                ) from exc

            _validate_chunk_fields(chunk, f"chunk JSONL 第 {line_number} 行")
            chunks.append(chunk)

    return chunks
