"""检索评测 runner：评测 dense / BM25 / hybrid / rerank 与父子回填效果。

整体流程：
    1. 读取 retrieval_set.json：每条数据包含 query、code 和 expected(doc_id/page 列表)；
    2. 读取 data/chunks/*.jsonl，按 parent_id 构建父块映射，用于父子回填；
    3. 对评测集中的查询分别运行 dense / BM25 / hybrid / rerank，取 top_k 结果；
    4. 计算每条查询的首次命中排名，再汇总为 Top1、Top3、MRR；
    5. 对比 child-only 与 parent 回填结果，输出 Markdown 报告。

评测口径：
    - 结果里的 (doc_id, page) 出现在 expected 列表中就算命中；
    - 首次命中排名从 1 开始计数，前 top_k 条都没有命中记为未命中；
    - 所有指标都是对评测集中全部查询求平均；
    - 主对比使用 code=None 测全库检索，评估跨公司干扰下的检索能力；
    - 父子回填不改变 child 检索排序，因此额外提供“父块 pages 是否覆盖期望页”
      的上下文覆盖指标，用于观察回填带来的上下文收益与长度代价。
"""

from __future__ import annotations

from pathlib import Path
import json
import re

EVAL_DIR = Path(__file__).resolve().parent
GOLD_SET_PATH = EVAL_DIR / "retrieval_set.json"

# 版本化报告命名：retrieval_report_v1.md、retrieval_report_v2.md ...
# 每次评测生成新版本文件，不覆盖历史报告。
REPORT_PREFIX = "retrieval_report_v"
REPORT_SUFFIX = ".md"

# 项目根目录：app/eval/runner.py -> app/eval -> app -> 项目根目录
PROJECT_ROOT = Path(__file__).resolve().parents[2]
CHUNKS_DIR = PROJECT_ROOT / "data" / "chunks"

# 参与对比的检索方法，报告和评测都按这个顺序输出。
METHODS = ("dense", "bm25", "hybrid", "rerank")

# 评测默认参数：最终取前 5 条用于计算 Top1 / Top3 / MRR，
# 混合检索与重排阶段各召回 20 条候选。
DEFAULT_TOP_K = 5
DEFAULT_CANDIDATE_K = 20

# 父子回填的局部窗口上限：以命中的 child 为锚点，在同章节内扩展邻近 child，
# 避免把整节几十页、几万字符一次性作为父块返回。
DEFAULT_PARENT_MAX_CHARS = 2000
DEFAULT_PARENT_MAX_PAGES = 2


def load_set(path: Path = GOLD_SET_PATH) -> list[dict]:
    """读取检索评测集 JSON。

    参数：
        path: 评测集文件路径，默认 app/eval/retrieval_set.json。

    返回：
        list[dict]，每条包含 id、query、code、expected、category、note。

    异常：
        OSError: 读取文件失败。
        ValueError: JSON 解析失败，或顶层不是列表。
    """
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, list):
        raise ValueError("评测集顶层必须是 JSON 列表")
    return data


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
        pages: list[int] = []
        for child in children:
            page = child.get("page")
            if isinstance(page, int) and not isinstance(page, bool):
                if page not in pages:
                    pages.append(page)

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


def _match_key(doc_id: object, page: object) -> tuple[str, int] | None:
    """把结果的 doc_id/page 规范化为可比较的 (str, int) 键。

    参数：
        doc_id: 文档 ID。
        page: 页码。

    返回：
        (doc_id 字符串, page 整数)；任一为空或页码不能转成整数时返回 None。
    """
    if doc_id is None or page is None:
        return None
    try:
        return str(doc_id), int(page)
    except (TypeError, ValueError):
        return None


def find_first_hit_rank(
    results: list[dict],
    expected: list[dict],
    top_k: int = DEFAULT_TOP_K,
) -> int | None:
    """计算一条查询的首次命中排名。

    参数：
        results: 某个检索方法返回的结果列表，每项包含 doc_id 和 page。
        expected: 该查询的期望结果列表，每项包含 doc_id 和 page。
        top_k: 最多检查前几条结果，默认 5。

    返回：
        首次命中的 1-based 排名；前 top_k 条都没有命中时返回 None。

    异常：
        ValueError: top_k 不是正整数。
    """
    if (
        not isinstance(top_k, int)
        or isinstance(top_k, bool)
        or top_k <= 0
    ):
        raise ValueError("top_k 必须是正整数")

    # 先把期望结果转成集合，避免每条结果都和 expected 做嵌套循环。
    expected_keys: set[tuple[str, int]] = set()
    for item in expected:
        if not isinstance(item, dict):
            continue
        key = _match_key(item.get("doc_id"), item.get("page"))
        if key is not None:
            expected_keys.add(key)

    if not expected_keys:
        return None

    for rank, item in enumerate(results[:top_k], start=1):
        if not isinstance(item, dict):
            continue
        key = _match_key(item.get("doc_id"), item.get("page"))
        if key is not None and key in expected_keys:
            return rank

    return None


def compute_metrics(
    records: list[dict],
    top_k: int = DEFAULT_TOP_K,
) -> dict:
    """根据每条查询的首次命中排名汇总 Top1、Top3、MRR。

    参数：
        records: 每条记录至少包含 first_hit_rank（int 或 None）。
        top_k: 评测使用的最终结果数量，仅用于限定有效排名范围。

    返回：
        dict，形如 {"top1": float, "top3": float, "mrr": float}。
        记录为空时返回三个 0.0。

    异常：
        ValueError: top_k 不是正整数。
    """
    if (
        not isinstance(top_k, int)
        or isinstance(top_k, bool)
        or top_k <= 0
    ):
        raise ValueError("top_k 必须是正整数")

    total = len(records)
    if total == 0:
        return {"top1": 0.0, "top3": 0.0, "mrr": 0.0}

    top1_hits = 0
    top3_hits = 0
    reciprocal_rank_sum = 0.0

    for record in records:
        if not isinstance(record, dict):
            continue
        rank = record.get("first_hit_rank")
        if (
            not isinstance(rank, int)
            or isinstance(rank, bool)
            or rank <= 0
            or rank > top_k
        ):
            continue

        if rank == 1:
            top1_hits += 1
        if rank <= 3:
            top3_hits += 1
        reciprocal_rank_sum += 1.0 / rank

    return {
        "top1": top1_hits / total,
        "top3": top3_hits / total,
        "mrr": reciprocal_rank_sum / total,
    }


def retrieve_with_method(
    method_name: str,
    query: str,
    top_k: int = DEFAULT_TOP_K,
    *,
    code: str | None = None,
    candidate_k: int = DEFAULT_CANDIDATE_K,
) -> list[dict]:
    """按方法名调用对应的检索入口。

    参数：
        method_name: 检索方法名，支持 dense / bm25 / hybrid / rerank。
        query: 用户查询文本。
        top_k: 返回结果数量。
        code: 可选股票代码；主评测传 None 表示全库检索。
        candidate_k: hybrid 和 rerank 阶段的候选召回数量，默认 20。

    返回：
        list[dict]，检索结果列表。

    异常：
        ValueError: method_name 不是支持的方法名。
        RuntimeError: 底层检索接口失败。
    """
    if not isinstance(method_name, str) or not method_name.strip():
        raise ValueError("method_name 必须是非空字符串")
    method = method_name.strip().lower()

    if method == "dense":
        from app.rag.retriever import dense_retrieve

        return dense_retrieve(query=query, top_k=top_k, code=code)

    if method == "bm25":
        from app.rag.bm25 import bm25_retrieve

        return bm25_retrieve(query=query, top_k=top_k, code=code)

    if method == "hybrid":
        from app.rag.hybrid import hybrid_retrieve

        return hybrid_retrieve(
            query=query,
            top_k=top_k,
            candidate_k=candidate_k,
            code=code,
        )

    if method == "rerank":
        from app.rag.reranker import rerank_retrieve

        return rerank_retrieve(
            query=query,
            top_k=top_k,
            candidate_k=candidate_k,
            code=code,
        )

    raise ValueError(
        f"不支持的检索方法：{method_name!r}，可选值：{', '.join(METHODS)}"
    )


def _ordered_pages(children: list[dict]) -> list[int]:
    """按 child 顺序收集并去重页码。"""
    pages: list[int] = []
    for child in children:
        page = child.get("page")
        if isinstance(page, int) and not isinstance(page, bool):
            if page not in pages:
                pages.append(page)
    return pages


def _window_text_chars(children: list[dict]) -> int:
    """计算一组 child 拼接后的字符数（含换行分隔）。"""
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

    hit_position: int | None = None
    for position, child in enumerate(children):
        if child.get("chunk_index") == hit_chunk_index:
            hit_position = position
            break
    if hit_position is None:
        return []

    start = hit_position
    end = hit_position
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
        不抛出异常，保证评测流程不中断。

    异常：
        ValueError: max_parent_chars 或 max_parent_pages 不是正整数。

    说明：
        返回的是新字典副本，不会修改传入的 results 中的原始字典。
        当前 parent_id 表示整节，若直接回填会包含几十页、几万字符；
        这里以命中 child 为锚点截取局部窗口，兼顾上下文完整性和长度控制。
    """
    if (
        not isinstance(max_parent_chars, int)
        or isinstance(max_parent_chars, bool)
        or max_parent_chars <= 0
    ):
        raise ValueError("max_parent_chars 必须是正整数")
    if (
        not isinstance(max_parent_pages, int)
        or isinstance(max_parent_pages, bool)
        or max_parent_pages <= 0
    ):
        raise ValueError("max_parent_pages 必须是正整数")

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


def find_parent_coverage_rank(
    backfilled_results: list[dict],
    expected: list[dict],
    top_k: int = DEFAULT_TOP_K,
) -> int | None:
    """按父块 pages 是否覆盖期望页计算首次覆盖排名。

    参数：
        backfilled_results: backfill_results() 返回的父块回填结果。
        expected: 该查询的期望结果列表，每项包含 doc_id 和 page。
        top_k: 最多检查前几条结果，默认 5。

    返回：
        第一条父块 pages 覆盖期望页的结果排名（1-based）；
        前 top_k 条都没有覆盖时返回 None。

    说明：
        该指标用于观察父子回填的上下文覆盖收益：
        只要结果对应文档的父块 pages 中包含期望 page，就认为覆盖成功。
        它比 child 精确命中更宽松，因为父块可能覆盖多个页面。
    """
    if (
        not isinstance(top_k, int)
        or isinstance(top_k, bool)
        or top_k <= 0
    ):
        raise ValueError("top_k 必须是正整数")

    expected_pages_by_doc: dict[str, set[int]] = {}
    for item in expected:
        if not isinstance(item, dict):
            continue
        key = _match_key(item.get("doc_id"), item.get("page"))
        if key is None:
            continue
        doc_id, page = key
        expected_pages_by_doc.setdefault(doc_id, set()).add(page)

    if not expected_pages_by_doc:
        return None

    for rank, item in enumerate(backfilled_results[:top_k], start=1):
        if not isinstance(item, dict):
            continue
        doc_id = item.get("doc_id")
        if doc_id is None:
            continue
        expected_pages = expected_pages_by_doc.get(str(doc_id))
        if not expected_pages:
            continue

        for page in item.get("parent_pages") or []:
            try:
                page_int = int(page)
            except (TypeError, ValueError):
                continue
            if page_int in expected_pages:
                return rank

    return None


def _compact_top_results(results: list[dict], top_k: int) -> list[dict]:
    """提取简洁的结果摘要，供报告中的失败案例分析使用。

    参数：
        results: 检索结果列表。
        top_k: 最多保留前几条。

    返回：
        list[dict]，每项包含 doc_id、page、section、score。
    """
    compact: list[dict] = []
    for item in results[:top_k]:
        if not isinstance(item, dict):
            continue
        compact.append(
            {
                "doc_id": item.get("doc_id"),
                "page": item.get("page"),
                "section": item.get("section"),
                "score": item.get("score"),
            }
        )
    return compact


def _mean(values: list[float]) -> float:
    """求平均值；空列表返回 0.0。"""
    if not values:
        return 0.0
    return sum(values) / len(values)


def evaluate_all(
    gold_set: list[dict],
    top_k: int = DEFAULT_TOP_K,
    candidate_k: int = DEFAULT_CANDIDATE_K,
    parent_map: dict[str, dict] | None = None,
) -> dict:
    """对评测集运行所有方法，并返回各方法与父子回填的评测结果。

    参数：
        gold_set: load_set() 读取的评测集列表。
        top_k: 每个方法取前几条结果进行评分。
        candidate_k: hybrid 和 rerank 的候选召回数量。
        parent_map: 可选，已构建的父块映射；为 None 时自动构建。

    返回：
        dict，包含：
        - query_count: 查询数量
        - methods: 参与评测的方法名列表
        - top_k / candidate_k / code_filter: 评测参数
        - queries: 查询元数据摘要
        - metrics: {方法名: {"top1", "top3", "mrr"}}，child 精确命中
        - details: child 粒度的每条查询明细
        - parent_metrics: {方法名: {"top1", "top3", "mrr"}}，父块覆盖口径
        - parent_details: 父块覆盖口径的每条查询明细
        - parent_stats: {方法名: {"avg_parent_pages", "avg_parent_chars"}}

    异常：
        ValueError: gold_set 不是列表。
        RuntimeError: 任一检索方法调用失败。
    """
    if not isinstance(gold_set, list):
        raise ValueError("gold_set 必须是列表")

    if parent_map is None:
        parent_map = build_parent_map()

    metrics: dict[str, dict] = {}
    details: list[dict] = []
    parent_metrics: dict[str, dict] = {}
    parent_details: list[dict] = []
    parent_stats: dict[str, dict] = {}

    for method in METHODS:
        method_details: list[dict] = []
        method_parent_details: list[dict] = []

        for query_item in gold_set:
            if not isinstance(query_item, dict):
                continue

            query_id = query_item.get("id")
            query = query_item.get("query", "")
            expected = query_item.get("expected") or []

            # 主对比使用 code=None：在全部 5 家公司语料中检索，
            # 检验模型是否能排除其他公司相似报表的干扰。
            results = retrieve_with_method(
                method_name=method,
                query=query,
                top_k=top_k,
                code=None,
                candidate_k=candidate_k,
            )

            first_hit_rank = find_first_hit_rank(
                results=results,
                expected=expected,
                top_k=top_k,
            )

            detail = {
                "method": method,
                "query_id": query_id,
                "query": query,
                "first_hit_rank": first_hit_rank,
                "top_results": _compact_top_results(results, top_k),
            }
            details.append(detail)
            method_details.append(detail)

            # 父子回填：在相同检索结果上扩展父块，量化上下文覆盖与长度代价。
            backfilled_results = backfill_results(results, parent_map)
            parent_rank = find_parent_coverage_rank(
                backfilled_results=backfilled_results,
                expected=expected,
                top_k=top_k,
            )

            parent_pages_counts = [
                len(item.get("parent_pages") or [])
                for item in backfilled_results[:top_k]
            ]
            parent_char_counts = [
                len(item.get("parent_text") or "")
                for item in backfilled_results[:top_k]
            ]

            parent_detail = {
                "method": method,
                "query_id": query_id,
                "query": query,
                "first_hit_rank": parent_rank,
                "child_first_hit_rank": first_hit_rank,
                "avg_parent_pages": _mean(
                    [float(value) for value in parent_pages_counts]
                ),
                "avg_parent_chars": _mean(
                    [float(value) for value in parent_char_counts]
                ),
                "top_parent_pages": [
                    item.get("parent_pages") or []
                    for item in backfilled_results[:top_k]
                ],
            }
            parent_details.append(parent_detail)
            method_parent_details.append(parent_detail)

        metrics[method] = compute_metrics(method_details, top_k=top_k)
        parent_metrics[method] = compute_metrics(
            method_parent_details,
            top_k=top_k,
        )
        parent_stats[method] = {
            "avg_parent_pages": _mean(
                [
                    float(item["avg_parent_pages"])
                    for item in method_parent_details
                ]
            ),
            "avg_parent_chars": _mean(
                [
                    float(item["avg_parent_chars"])
                    for item in method_parent_details
                ]
            ),
        }

    query_summaries = [
        {
            "id": item.get("id"),
            "query": item.get("query"),
            "code": item.get("code"),
            "category": item.get("category"),
            "expected": item.get("expected") or [],
        }
        for item in gold_set
        if isinstance(item, dict)
    ]

    return {
        "query_count": len(query_summaries),
        "methods": list(METHODS),
        "top_k": top_k,
        "candidate_k": candidate_k,
        "code_filter": None,
        "queries": query_summaries,
        "metrics": metrics,
        "details": details,
        "parent_metrics": parent_metrics,
        "parent_details": parent_details,
        "parent_stats": parent_stats,
    }


def _format_rate(value: object) -> str:
    """把 0~1 的指标格式化为“小数 (百分比)”形式。"""
    try:
        number = float(value)
    except (TypeError, ValueError):
        number = 0.0
    return f"{number:.4f} ({number * 100:.1f}%)"


def _format_rank(rank: object) -> str:
    """格式化首次命中排名。"""
    if isinstance(rank, int) and not isinstance(rank, bool) and rank > 0:
        return str(rank)
    return "未命中"


def _format_expected(expected: list[dict]) -> str:
    """把期望结果格式化为 doc_id/page 列表。"""
    parts: list[str] = []
    for item in expected:
        if isinstance(item, dict):
            parts.append(f"{item.get('doc_id')}/{item.get('page')}")
    return "、".join(parts) if parts else "无"


def _format_top_results(top_results: list[dict]) -> str:
    """把检索 top 结果格式化为 doc_id/page 列表。"""
    parts: list[str] = []
    for item in top_results:
        if isinstance(item, dict):
            parts.append(f"{item.get('doc_id')}/{item.get('page')}")
    return "、".join(parts) if parts else "无"


def _format_delta(new_value: object, old_value: object) -> str:
    """格式化两个指标之间的差值。"""
    try:
        delta = float(new_value) - float(old_value)
    except (TypeError, ValueError):
        delta = 0.0
    return f"{delta:+.4f}"


def get_next_report_path() -> Path:
    """返回下一个可用的版本化报告路径。

    扫描 app/eval 目录下已有的 `retrieval_report_v{N}.md` 文件，
    取最大版本号加 1；不会修改或覆盖任何已有报告。

    返回：
        Path，例如 app/eval/retrieval_report_v1.md。
    """
    version_pattern = re.compile(
        rf"^{re.escape(REPORT_PREFIX)}(\d+){re.escape(REPORT_SUFFIX)}$"
    )
    max_version = 0
    for existing_path in EVAL_DIR.glob(f"{REPORT_PREFIX}*{REPORT_SUFFIX}"):
        match = version_pattern.match(existing_path.name)
        if match:
            max_version = max(max_version, int(match.group(1)))

    return EVAL_DIR / f"{REPORT_PREFIX}{max_version + 1}{REPORT_SUFFIX}"


def write_report(eval_result: dict, path: Path | None = None) -> Path:
    """把评测结果写入新的 Markdown 报告文件，不覆盖已有文件。

    参数：
        eval_result: evaluate_all() 的返回结果。
        path: 可选，报告输出路径；为 None 时自动生成下一个版本文件
            app/eval/retrieval_report_v{N}.md。传入的路径已存在时拒绝覆盖。

    返回：
        实际写入的 Path。

    异常：
        FileExistsError: 指定的报告路径已经存在。
        OSError: 报告写入失败。
    """
    if path is None:
        report_path = get_next_report_path()
    else:
        report_path = Path(path)
        if report_path.exists():
            raise FileExistsError(f"报告文件已存在，拒绝覆盖：{report_path}")

    report_path.parent.mkdir(parents=True, exist_ok=True)

    methods = list(eval_result.get("methods") or METHODS)
    metrics = eval_result.get("metrics") or {}
    parent_metrics = eval_result.get("parent_metrics") or {}
    parent_stats = eval_result.get("parent_stats") or {}
    details = eval_result.get("details") or []
    queries = eval_result.get("queries") or []
    query_by_id = {item.get("id"): item for item in queries if isinstance(item, dict)}
    top_k_value = eval_result.get("top_k", DEFAULT_TOP_K)

    lines: list[str] = []
    lines.append("# 检索评测报告")
    lines.append("")
    lines.append("## 1. 评测说明")
    lines.append("")
    lines.append(
        f"- 评测集：`app/eval/retrieval_set.json`，共 {eval_result.get('query_count', 0)} 条查询；"
    )
    lines.append(
        f"- 检索范围：`code=None`（全库检索，覆盖 5 家公司的年报 chunk）；"
    )
    lines.append(
        f"- 参数：`top_k={eval_result.get('top_k')}`，`candidate_k={eval_result.get('candidate_k')}`；"
    )
    lines.append("- 对比方法：dense、bm25、hybrid、rerank；")
    lines.append("- 命中判定：结果中的 `(doc_id, page)` 出现在该查询的 `expected` 页面列表中即算命中；")
    lines.append("- 指标定义：")
    lines.append("  - Top1：第 1 条结果命中的查询比例；")
    lines.append("  - Top3：前 3 条结果中至少一条命中的查询比例；")
    lines.append("  - MRR：每条查询首次命中排名的倒数（未命中记 0）的平均值。")
    lines.append("")
    lines.append("评测集覆盖：")
    lines.append("")
    lines.append("| 查询编号 | 公司代码 | 类别 | 查询 | 期望页数 |")
    lines.append("|---|---|---|---|---:|")
    for item in queries:
        expected = item.get("expected") or []
        lines.append(
            f"| {item.get('id')} | {item.get('code')} | {item.get('category')} | "
            f"{item.get('query')} | {len(expected)} |"
        )
    lines.append("")

    lines.append("## 2. 方法对比（child-only）")
    lines.append("")
    lines.append("| 方法 | Top1 | Top3 | MRR |")
    lines.append("|---|---:|---:|---:|")
    for method in methods:
        method_metrics = metrics.get(method) or {}
        lines.append(
            f"| {method} | {_format_rate(method_metrics.get('top1'))} | "
            f"{_format_rate(method_metrics.get('top3'))} | "
            f"{_format_rate(method_metrics.get('mrr'))} |"
        )
    lines.append("")

    lines.append("## 3. 父子回填对比（child-only vs parent 覆盖）")
    lines.append("")
    lines.append(
        f"说明：父子回填以命中的 child chunk 为锚点，在同一 `parent_id` 章节内选择连续的"
        f"局部父块窗口（默认最多 {DEFAULT_PARENT_MAX_PAGES} 页、正文不超过 "
        f"{DEFAULT_PARENT_MAX_CHARS} 字符），不改变检索结果排序，因此 child 精确命中的"
        "Top1/Top3/MRR 不因回填而变化。下表额外给出“父块 pages 是否覆盖期望页”的"
        "上下文覆盖指标，以及局部父块的平均规模。"
    )
    lines.append("")
    lines.append(
        "| 方法 | child Top1 | child Top3 | child MRR | "
        "parent覆盖 Top1 | parent覆盖 Top3 | parent覆盖 MRR | 平均父块页数 | 平均父块字符数 |"
    )
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for method in methods:
        child = metrics.get(method) or {}
        parent = parent_metrics.get(method) or {}
        stats = parent_stats.get(method) or {}
        lines.append(
            f"| {method} | {_format_rate(child.get('top1'))} | "
            f"{_format_rate(child.get('top3'))} | {_format_rate(child.get('mrr'))} | "
            f"{_format_rate(parent.get('top1'))} | "
            f"{_format_rate(parent.get('top3'))} | {_format_rate(parent.get('mrr'))} | "
            f"{float(stats.get('avg_parent_pages', 0.0)):.2f} | "
            f"{float(stats.get('avg_parent_chars', 0.0)):.0f} |"
        )
    lines.append("")

    # 每条查询在各方法下的首次命中排名矩阵。
    details_by_method_query: dict[tuple[str, object], dict] = {}
    for detail in details:
        if isinstance(detail, dict):
            details_by_method_query[
                (detail.get("method"), detail.get("query_id"))
            ] = detail

    lines.append("## 4. 每条查询的首次命中排名（child-only）")
    lines.append("")
    header = "| 查询 | 查询文本 | " + " | ".join(methods) + " |"
    lines.append(header)
    lines.append("|" + "---|" * (len(methods) + 2))
    for query_item in queries:
        query_id = query_item.get("id")
        row = [str(query_id), str(query_item.get("query") or "")]
        for method in methods:
            detail = details_by_method_query.get((method, query_id)) or {}
            row.append(_format_rank(detail.get("first_hit_rank")))
        lines.append("| " + " | ".join(row) + " |")
    lines.append("")

    # 父子回填后的父块覆盖首次命中排名矩阵。
    parent_details_by_method_query: dict[tuple[str, object], dict] = {}
    for detail in eval_result.get("parent_details") or []:
        if isinstance(detail, dict):
            parent_details_by_method_query[
                (detail.get("method"), detail.get("query_id"))
            ] = detail

    lines.append("## 5. 每条查询的首次命中排名（parent 覆盖口径）")
    lines.append("")
    lines.append(header)
    lines.append("|" + "---|" * (len(methods) + 2))
    for query_item in queries:
        query_id = query_item.get("id")
        row = [str(query_id), str(query_item.get("query") or "")]
        for method in methods:
            detail = parent_details_by_method_query.get((method, query_id)) or {}
            row.append(_format_rank(detail.get("first_hit_rank")))
        lines.append("| " + " | ".join(row) + " |")
    lines.append("")

    lines.append("## 6. 失败案例分析（child-only）")
    lines.append("")
    for method in methods:
        failures = [
            detail
            for detail in details
            if isinstance(detail, dict)
            and detail.get("method") == method
            and detail.get("first_hit_rank") is None
        ]
        if not failures:
            lines.append(f"- **{method}**：无失败案例。")
            continue
        lines.append(f"- **{method}**：{len(failures)} 条未命中：")
        for detail in failures:
            query_id = detail.get("query_id")
            query_item = query_by_id.get(query_id) or {}
            expected = query_item.get("expected") or []
            lines.append(
                f"  - {query_id}「{detail.get('query')}」：期望 "
                f"{_format_expected(expected)}；实际前{top_k_value}条返回 "
                f"{_format_top_results(detail.get('top_results') or [])}"
            )
    lines.append("")

    lines.append("## 7. 结论与收益来源分析")
    lines.append("")
    ranking = sorted(
        methods,
        key=lambda method: (
            -float((metrics.get(method) or {}).get("mrr", 0.0)),
            -float((metrics.get(method) or {}).get("top1", 0.0)),
            -float((metrics.get(method) or {}).get("top3", 0.0)),
        ),
    )
    lines.append(
        "按 MRR 从高到低排序："
        + " > ".join(
            f"{method} ({_format_rate((metrics.get(method) or {}).get('mrr'))})"
            for method in ranking
        )
        + "。"
    )
    lines.append("")
    lines.append("子块检索对比：")
    for method in ("bm25", "hybrid", "rerank"):
        if method not in methods:
            continue
        baseline = "dense" if method == "bm25" else ("dense" if method == "hybrid" else "hybrid")
        if baseline not in methods:
            continue
        current_metrics = metrics.get(method) or {}
        baseline_metrics = metrics.get(baseline) or {}
        lines.append(
            f"- {method} 相对 {baseline}：Top1 {_format_delta(current_metrics.get('top1'), baseline_metrics.get('top1'))}，"
            f"Top3 {_format_delta(current_metrics.get('top3'), baseline_metrics.get('top3'))}，"
            f"MRR {_format_delta(current_metrics.get('mrr'), baseline_metrics.get('mrr'))}。"
        )
    lines.append("")
    lines.append(
        "收益来源说明：dense 负责语义相似召回，BM25 负责精确词项匹配，"
        "hybrid 用 RRF 融合两路排名，rerank 在候选集上用模型重新计算 query 与正文的相关性；"
        "具体收益以表中的实际差值为准，且本次评测仅基于 10 条查询，结论用于方向判断。"
    )
    lines.append("")

    if methods:
        top1_max = max(
            float((metrics.get(method) or {}).get("top1", 0.0))
            for method in methods
        )
        top1_leaders = [
            method
            for method in methods
            if abs(
                float((metrics.get(method) or {}).get("top1", 0.0)) - top1_max
            ) < 1e-9
        ]
        lines.append(
            f"Top1 最高：{'、'.join(top1_leaders)}（{_format_rate(top1_max)}）；"
            "Top1 更关注第一条是否直接命中，Top3 更关注前三条上下文是否包含正确页面，"
            "MRR 同时反映命中率和命中位置。"
        )
        lines.append("")

    if "hybrid" in methods and "dense" in methods:
        hybrid_mrr = float((metrics.get("hybrid") or {}).get("mrr", 0.0))
        dense_mrr = float((metrics.get("dense") or {}).get("mrr", 0.0))
        bm25_mrr = float((metrics.get("bm25") or {}).get("mrr", 0.0)) if "bm25" in methods else None
        single_best = max(dense_mrr, bm25_mrr) if bm25_mrr is not None else dense_mrr
        if hybrid_mrr >= single_best:
            lines.append(
                "本次评测中 hybrid 的 MRR 不低于单路方法，说明 RRF 融合两路排名对该评测集有收益。"
            )
        else:
            lines.append(
                "本次评测中 hybrid 的 MRR 未超过单路方法：等权 RRF 下同时出现在两路的候选会获得排名累加优势，"
                "可能把“单路排名第一、另一路未召回”的页面挤出前几名；"
                "后续可调整 dense_weight / bm25_weight 或 candidate_k 再评估。"
            )
        lines.append("")

    if "rerank" in methods and "hybrid" in methods:
        rerank_mrr = float((metrics.get("rerank") or {}).get("mrr", 0.0))
        hybrid_mrr = float((metrics.get("hybrid") or {}).get("mrr", 0.0))
        if rerank_mrr >= hybrid_mrr:
            lines.append(
                "rerank 相对 hybrid 的 MRR 有正收益，说明模型重排能改善候选顺序；"
                "但 rerank 只能重排 hybrid 给出的候选集，无法找回候选集之外的页面。"
            )
        else:
            lines.append(
                "rerank 相对 hybrid 的 MRR 无提升；rerank 只能重排 hybrid 给出的候选集，"
                "如果正确页面没有被前置召回进入候选集，重排阶段无法补回。"
            )
        lines.append("")

    lines.append("父子回填结论：")
    lines.append(
        "- 排序指标：父块回填只扩展上下文，不改变 child 排序，"
        "因此 child 精确命中口径下父子回填无提升。"
    )
    for method in methods:
        child = metrics.get(method) or {}
        parent = parent_metrics.get(method) or {}
        stats = parent_stats.get(method) or {}
        lines.append(
            f"- {method}：父块覆盖口径 MRR 相对 child 为 "
            f"{_format_delta(parent.get('mrr'), child.get('mrr'))}，"
            f"Top1 为 {_format_delta(parent.get('top1'), child.get('top1'))}，"
            f"Top3 为 {_format_delta(parent.get('top3'), child.get('top3'))}；"
            f"平均父块 {float(stats.get('avg_parent_pages', 0.0)):.2f} 页、"
            f"{float(stats.get('avg_parent_chars', 0.0)):.0f} 字符。"
        )
    lines.append(
        f"- 口径提醒：当前父块按 `parent_id` 章节内局部窗口回填，"
        f"默认最多 {DEFAULT_PARENT_MAX_PAGES} 页、正文不超过 {DEFAULT_PARENT_MAX_CHARS} 字符；"
        "覆盖指标按父块 pages 是否包含期望页计算，比 child 精确命中更宽松，"
        "实际接入时可按上下文预算继续调整窗口上限。"
    )
    if parent_stats:
        avg_pages_values = [
            float((parent_stats.get(method) or {}).get("avg_parent_pages", 0.0))
            for method in methods
        ]
        avg_chars_values = [
            float((parent_stats.get(method) or {}).get("avg_parent_chars", 0.0))
            for method in methods
        ]
        lines.append(
            f"- 父块规模范围：平均局部父块页数 {min(avg_pages_values):.2f}~{max(avg_pages_values):.2f} 页，"
            f"平均字符数 {min(avg_chars_values):.0f}~{max(avg_chars_values):.0f}；"
            f"已按 {DEFAULT_PARENT_MAX_PAGES} 页 / {DEFAULT_PARENT_MAX_CHARS} 字符上限截取，"
            "如需更短上下文可继续调小窗口参数。"
        )
        lines.append(
            "- 小样本提醒：评测集只有 10 条查询，一条查询的命中/未命中就会让 Top1 或 Top3 变化 0.1，"
            "结论应结合失败案例和后续扩充评测集一起看。"
        )
    lines.append("")

    try:
        # 使用独占创建模式，确保并发或重复执行时也不会覆盖已有报告。
        with report_path.open("x", encoding="utf-8") as handle:
            handle.write("\n".join(lines) + "\n")
    except FileExistsError as exc:
        raise FileExistsError(
            f"报告文件已存在，拒绝覆盖：{report_path}"
        ) from exc

    return report_path


def main() -> None:
    """评测入口：串联读取评测集、构建父块、运行评测、输出报告。"""
    gold_set = load_set()
    parent_map = build_parent_map()
    eval_result = evaluate_all(
        gold_set=gold_set,
        top_k=DEFAULT_TOP_K,
        candidate_k=DEFAULT_CANDIDATE_K,
        parent_map=parent_map,
    )
    report_path = write_report(eval_result)

    print(f"评测完成：{eval_result['query_count']} 条查询，报告已写入：{report_path}")
    for method in eval_result["methods"]:
        method_metrics = eval_result["metrics"].get(method) or {}
        print(
            f"{method}: Top1={_format_rate(method_metrics.get('top1'))}, "
            f"Top3={_format_rate(method_metrics.get('top3'))}, "
            f"MRR={_format_rate(method_metrics.get('mrr'))}"
        )


if __name__ == "__main__":
    main()
