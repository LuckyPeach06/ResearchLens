"""父子回填：按 parent_id 组织章节父子块，并在回填时为命中 child 截取局部窗口。

背景：
    - chunker 生成的每个 child chunk 都有 parent_id（doc_id:sec:section_index），
      表示所属章节；
    - 直接把整节作为父块会包含几十页、几万字符，无法放入上下文；
    - 本模块以命中的 child 为锚点，在同一章节的相邻 child 中截取连续的局部
      父块窗口，默认最多 2 页 / 2000 字符；
    - 窗口按整块 child 选择和排除，不对文本做字符级截断。

对外接口：
    - build_parent_map()：读取 data/chunks/*.jsonl，按 parent_id 聚合父块；
    - backfill_results()：为 child 检索结果补充局部父块上下文。
"""

from __future__ import annotations

import json
from pathlib import Path

from app.common.validation import validate_positive_int
from app.rag.chunk_store import CHUNKS_DIR

# 父子回填的局部窗口上限：以命中的 child 为锚点，在同章节内扩展邻近 child，
# 避免把整节几十页、几万字符一次性作为父块返回。
DEFAULT_PARENT_MAX_CHARS = 2000
DEFAULT_PARENT_MAX_PAGES = 2


def build_parent_map(chunks_dir: Path = CHUNKS_DIR) -> dict[str, dict]:
    """读取 chunk JSONL，构建 parent_id -> 父块 的映射。

    参数：
        chunks_dir: 存放 *.jsonl chunk 文件的目录。

    返回：
        dict[parent_id, dict]，父块结构包含：
        - parent_id: 父块 ID
        - doc_id / code / section / section_index: 父块元数据
        - text: 同一 parent_id 下所有 child 的文本按 chunk_index 拼接
        - pages: 同一 parent_id 下按 chunk_index 顺序去重后的页码列表
        - chunk_indices: 该父块包含的 child chunk_index 列表
        - chunk_count: 该父块包含的 child 数量
        - children: 按 chunk_index 排序的 child 摘要列表，每项包含
          chunk_index、page、text；backfill_results 用它按命中 child
          截取局部父块窗口，避免回填整节。

    异常：
        FileNotFoundError: 目录下没有可用的 chunk JSONL 文件。
        ValueError: JSON 行不是对象，或缺少 parent_id。
        OSError: 读取文件失败。
    """
    chunks_root = Path(chunks_dir)
    jsonl_paths = sorted(
        path
        for path in chunks_root.glob("*.jsonl")
        if path.name != "failures.json"
    )
    if not jsonl_paths:
        raise FileNotFoundError(f"没有找到 chunk JSONL 文件：{chunks_root}")

    # 先按 parent_id 收集所有 child，再统一排序和拼接，
    # 因为文件遍历顺序不一定等于 chunk_index 顺序。
    grouped_chunks: dict[str, list[dict]] = {}
    for path in jsonl_paths:
        with path.open("r", encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, start=1):
                stripped = line.strip()
                if not stripped:
                    continue
                item = json.loads(stripped)
                if not isinstance(item, dict):
                    raise ValueError(
                        f"{path.name} 第 {line_number} 行不是 JSON 对象"
                    )
                parent_id = item.get("parent_id")
                if not isinstance(parent_id, str) or not parent_id.strip():
                    raise ValueError(
                        f"{path.name} 第 {line_number} 行缺少 parent_id"
                    )
                grouped_chunks.setdefault(parent_id, []).append(item)

    parent_map: dict[str, dict] = {}
    for parent_id, children in grouped_chunks.items():
        children.sort(key=lambda chunk: int(chunk.get("chunk_index") or 0))
        first_child = children[0]

        # 按 child 顺序收集页码并去重，保留跨页父块包含的所有页面。
        pages = _ordered_pages(children)

        parent_map[parent_id] = {
            "parent_id": parent_id,
            "doc_id": first_child.get("doc_id"),
            "code": first_child.get("code"),
            "section": first_child.get("section"),
            "section_index": first_child.get("section_index"),
            "text": "\n".join(str(child.get("text") or "") for child in children),
            "pages": pages,
            "chunk_indices": [child.get("chunk_index") for child in children],
            "chunk_count": len(children),
            "children": [
                {
                    "chunk_index": child.get("chunk_index"),
                    "page": child.get("page"),
                    "text": str(child.get("text") or ""),
                }
                for child in children
            ],
        }

    return parent_map


def _ordered_pages(children: list[dict]) -> list[int]:
    """按 child 顺序收集并去重页码。

    参数：
        children: 同一父块下的 child 摘要列表。

    返回：
        按出现顺序去重后的页码列表。
    """
    pages: list[int] = []
    for child in children:
        page = child.get("page")
        if isinstance(page, int) and not isinstance(page, bool):
            if page not in pages:
                pages.append(page)
    return pages


def _window_text_chars(children: list[dict]) -> int:
    """计算一组 child 拼接后的字符数（含换行分隔）。

    参数：
        children: 候选窗口内的 child 摘要列表。

    返回：
        拼接文本后的字符数；空列表返回 0。
    """
    if not children:
        return 0
    return sum(len(str(child.get("text") or "")) for child in children) + len(children) - 1


def _select_parent_window(
    children: list[dict],
    hit_chunk_index: object,
    max_chars: int,
    max_pages: int,
) -> list[dict]:
    """以命中的 child 为锚点，在同章节内选择连续的局部父块窗口。

    参数：
        children: 同一 section 下按 chunk_index 排序的 child 列表。
        hit_chunk_index: 命中结果对应的 chunk_index。
        max_chars: 窗口文本字符数上限。
        max_pages: 窗口覆盖页码数上限。

    返回：
        连续 child 列表；找不到命中 child 或 children 为空时返回 []。

    说明：
        从命中 child 开始，交替尝试向右、向左扩展相邻 child；
        只有加入下一块后仍满足字符数和页数上限时才扩展。
    """
    if not isinstance(children, list) or not children:
        return []

    # 先定位命中 child 在已排序子块中的位置，作为窗口扩展锚点。
    hit_position: int | None = None
    for position, child in enumerate(children):
        if child.get("chunk_index") == hit_chunk_index:
            hit_position = position
            break
    if hit_position is None:
        return []

    start = hit_position
    end = hit_position
    # 交替向右、向左扩展；加入下一块会超字符或超页数时停止该方向扩展。
    while True:
        expanded = False

        if end + 1 < len(children):
            candidate = children[start:end + 2]
            if (
                _window_text_chars(candidate) <= max_chars
                and len(_ordered_pages(candidate)) <= max_pages
            ):
                end += 1
                expanded = True

        if start - 1 >= 0:
            candidate = children[start - 1:end + 1]
            if (
                _window_text_chars(candidate) <= max_chars
                and len(_ordered_pages(candidate)) <= max_pages
            ):
                start -= 1
                expanded = True

        if not expanded:
            break

    return children[start:end + 1]


def backfill_results(
    results: list[dict],
    parent_map: dict[str, dict],
    *,
    max_parent_chars: int = DEFAULT_PARENT_MAX_CHARS,
    max_parent_pages: int = DEFAULT_PARENT_MAX_PAGES,
) -> list[dict]:
    """把 child 检索结果按 parent_id 回填为局部父块上下文。

    参数：
        results: child 粒度的检索结果列表。
        parent_map: build_parent_map() 构建的父块映射。
        max_parent_chars: 局部父块窗口的文本字符数上限，默认 2000。
        max_parent_pages: 局部父块窗口的页码数上限，默认 2。

    返回：
        list[dict]，每条保留原 child 字段，并补充：
        - parent_text: 命中 child 所在局部窗口的拼接文本
        - parent_pages: 局部窗口覆盖的页码列表
        - parent_chunk_count: 局部窗口包含的 child 数量
        - parent_chunk_indices: 局部窗口包含的 child chunk_index 列表
        如果找不到 parent_id 对应的父块，则用当前 child 自身信息兜底，
        不抛出异常，保证检索流程不中断。

    异常：
        ValueError: max_parent_chars 或 max_parent_pages 不是正整数。

    说明：
        返回的是新字典副本，不会修改传入的 results 中的原始字典。
        当前 parent_id 表示整节，若直接回填会包含几十页、几万字符；
        这里以命中 child 为锚点截取局部窗口，兼顾上下文完整性和长度控制。
        窗口只选择和排除完整 child，不对单个 child 文本做字符级截断。
    """
    max_parent_chars = validate_positive_int(
        max_parent_chars,
        "max_parent_chars",
    )
    max_parent_pages = validate_positive_int(
        max_parent_pages,
        "max_parent_pages",
    )

    backfilled_results: list[dict] = []
    for item in results:
        if not isinstance(item, dict):
            continue
        enriched = dict(item)
        parent_id = item.get("parent_id")
        parent = parent_map.get(parent_id) if isinstance(parent_id, str) else None

        selected_children: list[dict] = []
        if isinstance(parent, dict):
            children = parent.get("children")
            if isinstance(children, list):
                selected_children = _select_parent_window(
                    children=children,
                    hit_chunk_index=item.get("chunk_index"),
                    max_chars=max_parent_chars,
                    max_pages=max_parent_pages,
                )

        if selected_children:
            # 命中 child 所在章节的局部窗口：保存拼接文本、覆盖页与子块索引。
            enriched["parent_text"] = "\n".join(
                str(child.get("text") or "") for child in selected_children
            )
            enriched["parent_pages"] = _ordered_pages(selected_children)
            enriched["parent_chunk_count"] = len(selected_children)
            enriched["parent_chunk_indices"] = [
                child.get("chunk_index") for child in selected_children
            ]
        else:
            # 找不到父块或命中 child 时使用 child 自身兜底。
            page = item.get("page")
            enriched["parent_text"] = item.get("text") or ""
            enriched["parent_pages"] = (
                [page]
                if isinstance(page, int) and not isinstance(page, bool)
                else []
            )
            enriched["parent_chunk_count"] = 1
            enriched["parent_chunk_indices"] = [item.get("chunk_index")]

        backfilled_results.append(enriched)

    return backfilled_results
