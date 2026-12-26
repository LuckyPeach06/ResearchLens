"""查询改写检索对比评测：改写前 / 改写后 / 多查询合并。

本模块用模糊问法评测集 ``fuzzy_set.json`` 对比三种检索口径：

1. **baseline**：原问题直接走 rerank 检索 Top-K；
2. **rewritten**：主改写 query 走 rerank 检索 Top-K；
3. **merged**：主查询 Top-K + 子查询各 Top-S 合并去重后取 Top-M
   （默认 M=8），观察子查询补充召回带来的覆盖收益。

指标口径与 ``app.eval.retrieval.runner`` 保持一致：

- 结果的 ``(doc_id, page)`` 出现在期望列表中即视为命中；
- 首次命中排名从 1 开始，前 K 条都未命中记为 None；
- Top1 = 首次命中排名为 1 的查询占比；
- Top3 = 首次命中排名 <= 3 的查询占比；
- MRR = 命中查询的倒数排名平均值（未命中贡献 0），分母为全部查询数；
- merged 口径用 Top-M 作为有效排名上限，报告里单独标注为 MRR@M。

报告按 ``retrieval_report_query_transform_v{N}.md`` 版本化写入
``app/eval/retrieval/reports/``，已存在同版本文件时递增版本号，不覆盖
历史报告。评测需要真实 DashScope Embedding / Rerank 与 Qdrant 服务；
单元测试通过注入假检索函数离线运行。
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from app.common.validation import validate_positive_int
from app.eval.retrieval.runner import (
    DEFAULT_CANDIDATE_K,
    DEFAULT_TOP_K,
    REPORTS_DIR,
    compute_metrics,
    find_first_hit_rank,
    retrieve_with_method,
)
from app.rag.query_transform import (
    DEFAULT_MAX_MERGED_DOCS,
    merge_query_results,
    rewrite_query,
)


EVAL_DIR = Path(__file__).resolve().parent

# 模糊问法评测集：与 retrieval_set.json 使用相同的期望页口径。
FUZZY_SET_PATH = EVAL_DIR / "fuzzy_set.json"

# 版本化报告文件名前缀与后缀；与常规检索报告区分，避免覆盖 v1~v4。
REPORT_PREFIX = "retrieval_report_query_transform_v"
REPORT_SUFFIX = ".md"

# 子查询单路召回数量与合并后保留数量。
DEFAULT_SUB_QUERY_TOP_K = 3
DEFAULT_MERGED_TOP_K = DEFAULT_MAX_MERGED_DOCS

# 报告中每条查询最多展示的候选片段数量，控制报告长度。
REPORT_TOP_RESULTS = 3

__all__ = [
    "DEFAULT_MERGED_TOP_K",
    "DEFAULT_SUB_QUERY_TOP_K",
    "FUZZY_SET_PATH",
    "REPORT_PREFIX",
    "REPORTS_DIR",
    "REPORT_SUFFIX",
    "evaluate_query_transform",
    "get_next_report_path",
    "load_fuzzy_set",
    "main",
    "parse_args",
    "write_report",
]


# ---------------------------------------------------------------------------
# 评测集读取
# ---------------------------------------------------------------------------

def load_fuzzy_set(path: Path = FUZZY_SET_PATH) -> list[dict[str, Any]]:
    """读取模糊问法检索评测集。

    参数
    ----
    path:
        评测集 JSON 文件路径，默认 ``app/eval/retrieval/fuzzy_set.json``。

    返回
    ----
    list[dict[str, Any]]
        评测项列表；每项至少包含 ``id / query / code / expected``，
        可选 ``year / category / source_query_id / note``。

    异常
    ----
    OSError
        文件读取失败。
    ValueError
        JSON 解析失败、顶层不是列表，或评测项缺少关键字段时抛出。
    """
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, list):
        raise ValueError("模糊问法评测集顶层必须是 JSON 列表")
    for index, item in enumerate(data):
        if not isinstance(item, dict):
            raise ValueError(f"评测项 #{index} 必须是 JSON 对象")
        for field in ("id", "query", "code", "expected"):
            if field not in item:
                raise ValueError(f"评测项 #{index} 缺少字段：{field}")
    return data


# ---------------------------------------------------------------------------
# 评测执行
# ---------------------------------------------------------------------------

def _compact_results(
    results: Sequence[Mapping[str, Any]],
    limit: int = REPORT_TOP_RESULTS,
) -> list[dict[str, Any]]:
    """提取检索结果摘要，供报告展示失败案例与命中位置。

    参数
    ----
    results:
        检索结果序列。
    limit:
        最多保留前几条。

    返回
    ----
    list[dict[str, Any]]
        每项包含 ``doc_id / page / section / score`` 的摘要列表。
    """
    compact: list[dict[str, Any]] = []
    for item in list(results)[:limit]:
        if not isinstance(item, Mapping):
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


def _as_result_list(value: object) -> list[dict[str, Any]]:
    """把检索函数返回值规整为字典列表，非序列返回空列表。

    参数
    ----
    value:
        假检索函数或真实检索函数返回的结果对象。

    返回
    ----
    list[dict[str, Any]]
        仅保留字典元素的列表。
    """
    if not isinstance(value, (list, tuple)):
        return []
    return [dict(item) for item in value if isinstance(item, Mapping)]


def evaluate_query_transform(
    items: Sequence[Mapping[str, Any]],
    *,
    use_llm: bool = False,
    top_k: int = DEFAULT_TOP_K,
    candidate_k: int = DEFAULT_CANDIDATE_K,
    sub_query_top_k: int = DEFAULT_SUB_QUERY_TOP_K,
    merged_top_k: int = DEFAULT_MERGED_TOP_K,
    retrieve_fn: Callable[..., Any] | None = None,
    rewrite_fn: Callable[..., Any] | None = None,
) -> dict[str, Any]:
    """对评测集执行改写前/改写后/多查询合并对比并返回结构化结果。

    参数
    ----
    items:
        评测项序列，每项包含 query、code、expected 等字段。
    use_llm:
        是否启用 LLM 改写；默认 False，仅使用规则改写。
    top_k:
        基线与主改写查询的 rerank Top-K，默认 5。
    candidate_k:
        rerank 候选召回数量，默认 20。
    sub_query_top_k:
        每条子查询的 rerank Top-S，默认 3。
    merged_top_k:
        主查询与子查询合并去重后的保留上限，默认 8。
    retrieve_fn:
        可选检索函数，签名与 ``retrieve_with_method`` 一致；测试可注入
        假检索以避免网络调用。
    rewrite_fn:
        可选改写函数，签名与 ``rewrite_query`` 一致；测试可注入假改写。

    返回
    ----
    dict[str, Any]
        包含评测设置、汇总指标与逐条明细的结果字典：

        - ``query_count``：查询数量；
        - ``top_k / candidate_k / sub_query_top_k / merged_top_k``；
        - ``use_llm``：是否启用 LLM；
        - ``metrics``：``baseline / rewritten / merged`` 三组
          ``top1 / top3 / mrr``；
        - ``details``：逐条查询的改写信息、首次命中排名与候选摘要。

    异常
    ----
    ValueError
        查询数量参数不是正整数，或 ``items`` 不是列表/元组时抛出；
        检索/改写函数自身的异常原样向上抛出。
    """
    if not isinstance(items, (list, tuple)):
        raise ValueError("items 必须是列表或元组")
    top_k = validate_positive_int(top_k, "top_k")
    candidate_k = validate_positive_int(candidate_k, "candidate_k")
    sub_query_top_k = validate_positive_int(
        sub_query_top_k,
        "sub_query_top_k",
    )
    merged_top_k = validate_positive_int(merged_top_k, "merged_top_k")

    search = retrieve_fn if retrieve_fn is not None else retrieve_with_method
    transform = rewrite_fn if rewrite_fn is not None else rewrite_query

    details: list[dict[str, Any]] = []
    baseline_records: list[dict[str, Any]] = []
    rewritten_records: list[dict[str, Any]] = []
    merged_records: list[dict[str, Any]] = []

    for item in items:
        if not isinstance(item, Mapping):
            continue
        query = item.get("query")
        if not isinstance(query, str) or not query.strip():
            continue
        code = item.get("code")
        year = item.get("year")
        expected = item.get("expected") or []

        # 1. 改写：规则或 LLM 改写；同一评测项只改写一次。
        rewrite = transform(
            query,
            code=code,
            year=year,
            use_llm=use_llm,
        )

        # 2. 基线：原问题 rerank 检索。
        baseline_results = _as_result_list(
            search(
                method_name="rerank",
                query=query,
                top_k=top_k,
                code=code,
                candidate_k=candidate_k,
            )
        )
        baseline_rank = find_first_hit_rank(
            baseline_results,
            expected,
            top_k=top_k,
        )

        # 3. 改写后：主改写 query rerank 检索。
        rewritten_results = _as_result_list(
            search(
                method_name="rerank",
                query=rewrite.rewritten,
                top_k=top_k,
                code=code,
                candidate_k=candidate_k,
            )
        )
        rewritten_rank = find_first_hit_rank(
            rewritten_results,
            expected,
            top_k=top_k,
        )

        # 4. 多查询合并：主查询结果在前，子查询结果依次补充并去重截断。
        result_lists: list[list[dict[str, Any]]] = [rewritten_results]
        for sub_query in rewrite.sub_queries:
            sub_results = _as_result_list(
                search(
                    method_name="rerank",
                    query=sub_query,
                    top_k=sub_query_top_k,
                    code=code,
                    candidate_k=candidate_k,
                )
            )
            result_lists.append(sub_results)
        merged_results = merge_query_results(
            result_lists,
            max_docs=merged_top_k,
        )
        merged_rank = find_first_hit_rank(
            merged_results,
            expected,
            top_k=merged_top_k,
        )

        detail = {
            "id": item.get("id"),
            "query": query,
            "code": code,
            "year": year,
            "expected": expected,
            "rewrite": {
                "original": rewrite.original,
                "rewritten": rewrite.rewritten,
                "sub_queries": list(rewrite.sub_queries),
                "applied_rules": list(rewrite.applied_rules),
                "used_llm": rewrite.used_llm,
                "cache_hit": rewrite.cache_hit,
            },
            "baseline_rank": baseline_rank,
            "rewritten_rank": rewritten_rank,
            "merged_rank": merged_rank,
            "baseline_top": _compact_results(baseline_results),
            "rewritten_top": _compact_results(rewritten_results),
            "merged_top": _compact_results(merged_results),
        }
        details.append(detail)
        baseline_records.append({"first_hit_rank": baseline_rank})
        rewritten_records.append({"first_hit_rank": rewritten_rank})
        merged_records.append({"first_hit_rank": merged_rank})

    return {
        "query_count": len(details),
        "use_llm": use_llm,
        "top_k": top_k,
        "candidate_k": candidate_k,
        "sub_query_top_k": sub_query_top_k,
        "merged_top_k": merged_top_k,
        "metrics": {
            "baseline": compute_metrics(baseline_records, top_k=top_k),
            "rewritten": compute_metrics(rewritten_records, top_k=top_k),
            "merged": compute_metrics(merged_records, top_k=merged_top_k),
        },
        "details": details,
    }


# ---------------------------------------------------------------------------
# 报告输出
# ---------------------------------------------------------------------------

def get_next_report_path(reports_dir: Path = REPORTS_DIR) -> Path:
    """返回下一个可用的版本化报告路径。

    参数
    ----
    reports_dir:
        报告目录，默认 ``app/eval/retrieval/reports``。

    返回
    ----
    Path
        ``retrieval_report_query_transform_v{N}.md``；已有版本最大编号
        加 1，没有历史报告时为 v1。
    """
    directory = Path(reports_dir)
    max_version = 0
    if directory.is_dir():
        pattern = f"{REPORT_PREFIX}*{REPORT_SUFFIX}"
        for existing_path in directory.glob(pattern):
            suffix = existing_path.stem[len(REPORT_PREFIX):]
            if suffix.isdigit():
                max_version = max(max_version, int(suffix))
    return directory / f"{REPORT_PREFIX}{max_version + 1}{REPORT_SUFFIX}"


def _format_rate(value: object) -> str:
    """把 0~1 比率格式化为百分比文本；非法值显示 ``-``。"""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return "-"
    return f"{float(value) * 100:.1f}%"


def _format_rank(rank: object) -> str:
    """把首次命中排名格式化为文本；未命中显示 ``未命中``。"""
    if isinstance(rank, int) and not isinstance(rank, bool) and rank > 0:
        return f"第 {rank} 名"
    return "未命中"


def _format_delta(new_value: object, old_value: object) -> str:
    """计算并格式化两个比率之间的百分点差（new - old）。"""
    if (
        isinstance(new_value, bool)
        or isinstance(old_value, bool)
        or not isinstance(new_value, (int, float))
        or not isinstance(old_value, (int, float))
    ):
        return "-"
    delta = (float(new_value) - float(old_value)) * 100.0
    sign = "+" if delta >= 0 else ""
    return f"{sign}{delta:.1f} 个百分点"


def _format_top_results(results: Sequence[Mapping[str, Any]]) -> str:
    """把候选摘要格式化为单行文本。"""
    parts: list[str] = []
    for item in results:
        doc_id = item.get("doc_id")
        page = item.get("page")
        section = item.get("section") or ""
        parts.append(f"{doc_id} p{page} {section}".strip())
    return "；".join(parts) if parts else "无"


def _build_report_lines(result: Mapping[str, Any]) -> list[str]:
    """根据评测结果构造 Markdown 报告行列表。

    参数
    ----
    result:
        ``evaluate_query_transform`` 返回的结果字典。

    返回
    ----
    list[str]
        不含换行符的 Markdown 行；由 ``write_report`` 写入文件。
    """
    metrics = result.get("metrics") or {}
    baseline = metrics.get("baseline") or {}
    rewritten = metrics.get("rewritten") or {}
    merged = metrics.get("merged") or {}
    details = list(result.get("details") or [])
    top_k = result.get("top_k")
    merged_top_k = result.get("merged_top_k")
    sub_top_k = result.get("sub_query_top_k")
    use_llm = bool(result.get("use_llm"))

    lines: list[str] = [
        "# 查询改写检索对比报告",
        "",
        "## 评测设置",
        "",
        f"- 评测集：`app/eval/retrieval/fuzzy_set.json`（{result.get('query_count', 0)} 条模糊问法）",
        "- 公司过滤：使用评测项 `code`（与 Agent 运行时已解析公司代码的过滤口径一致）",
        f"- 基线：原问题直接 rerank 检索 Top{top_k}",
        f"- 改写后：主改写 query 直接 rerank 检索 Top{top_k}",
        f"- 多查询合并：主查询 Top{top_k} + 每条子查询 Top{sub_top_k}，"
        f"合并去重后保留 Top{merged_top_k}",
        f"- 改写模式：{'LLM 改写（失败回退规则）' if use_llm else '规则改写'}",
        f"- rerank 候选数：{result.get('candidate_k')}",
        "",
        "## 指标汇总",
        "",
        "| 方法 | Top1 | Top3 | MRR |",
        "|---|---:|---:|---:|",
        f"| baseline（原问题，Top{top_k}） | {_format_rate(baseline.get('top1'))} | "
        f"{_format_rate(baseline.get('top3'))} | {_format_rate(baseline.get('mrr'))} |",
        f"| rewritten（主改写查询，Top{top_k}） | {_format_rate(rewritten.get('top1'))} | "
        f"{_format_rate(rewritten.get('top3'))} | {_format_rate(rewritten.get('mrr'))} |",
        f"| merged（多查询合并，Top{merged_top_k}） | {_format_rate(merged.get('top1'))} | "
        f"{_format_rate(merged.get('top3'))} | {_format_rate(merged.get('mrr'))} |",
        "",
        "改写后相对基线：",
        "",
        f"- Top1：{_format_delta(rewritten.get('top1'), baseline.get('top1'))}",
        f"- Top3：{_format_delta(rewritten.get('top3'), baseline.get('top3'))}",
        f"- MRR：{_format_delta(rewritten.get('mrr'), baseline.get('mrr'))}",
        "",
        "## 逐条明细",
        "",
        "| ID | 原问题 | 命中规则 | 改写后主查询 | 子查询 | 基线首次命中 | 改写后首次命中 | 合并首次命中 |",
        "|---|---|---|---|---|---|---|---|",
    ]

    for detail in details:
        rewrite_info = detail.get("rewrite") or {}
        sub_queries = rewrite_info.get("sub_queries") or []
        rules = rewrite_info.get("applied_rules") or []
        lines.append(
            "| {id} | {query} | {rules} | {rewritten} | {subs} | {base} | {new} | {merged} |".format(
                id=detail.get("id"),
                query=str(detail.get("query", "")).replace("|", "\\|"),
                rules=", ".join(str(rule) for rule in rules) or "-",
                rewritten=str(rewrite_info.get("rewritten", "")).replace("|", "\\|"),
                subs="<br>".join(
                    str(sub).replace("|", "\\|") for sub in sub_queries
                )
                or "-",
                base=_format_rank(detail.get("baseline_rank")),
                new=_format_rank(detail.get("rewritten_rank")),
                merged=_format_rank(detail.get("merged_rank")),
            )
        )

    lines.extend(["", "## 候选片段摘要（前 3 条）", ""])
    for detail in details:
        rewrite_info = detail.get("rewrite") or {}
        lines.append(
            f"### {detail.get('id')}：{detail.get('query')}"
        )
        lines.append("")
        lines.append(
            f"- 改写后：`{rewrite_info.get('rewritten', '')}`"
        )
        sub_queries = rewrite_info.get("sub_queries") or []
        if sub_queries:
            lines.append("- 子查询：")
            for sub in sub_queries:
                lines.append(f"  - `{sub}`")
        lines.append(
            f"- baseline：{_format_top_results(detail.get('baseline_top') or [])}"
        )
        lines.append(
            f"- rewritten：{_format_top_results(detail.get('rewritten_top') or [])}"
        )
        lines.append(
            f"- merged：{_format_top_results(detail.get('merged_top') or [])}"
        )
        lines.append("")

    return lines


def write_report(
    result: Mapping[str, Any],
    path: Path | None = None,
    *,
    reports_dir: Path = REPORTS_DIR,
) -> Path:
    """把评测结果写入版本化 Markdown 报告，不覆盖已有文件。

    参数
    ----
    result:
        ``evaluate_query_transform`` 返回的结果字典。
    path:
        可选明确输出路径；为 None 时自动取下一个版本号路径。
    reports_dir:
        自动选择路径时使用的报告目录。

    返回
    ----
    Path
        实际写入的报告路径。

    异常
    ----
    FileExistsError
        指定路径已存在（或并发写入时文件已存在）时抛出，拒绝覆盖。
    OSError
        目录创建或文件写入失败。
    """
    if path is not None:
        report_path = Path(path)
        if report_path.exists():
            raise FileExistsError(f"报告文件已存在，拒绝覆盖：{report_path}")
    else:
        report_path = get_next_report_path(reports_dir)

    report_path.parent.mkdir(parents=True, exist_ok=True)
    lines = _build_report_lines(result)
    try:
        with report_path.open("x", encoding="utf-8") as handle:
            handle.write("\n".join(lines) + "\n")
    except FileExistsError as exc:
        raise FileExistsError(
            f"报告文件已存在，拒绝覆盖：{report_path}"
        ) from exc
    return report_path


# ---------------------------------------------------------------------------
# 命令行入口
# ---------------------------------------------------------------------------

def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """解析查询改写对比评测命令行参数。

    参数
    ----
    argv:
        可选参数序列；为 None 时读取 ``sys.argv[1:]``。

    返回
    ----
    argparse.Namespace
        包含 ``use_llm / top_k / candidate_k / sub_query_top_k /
        merged_top_k`` 的命名空间；非法数值由 argparse 报错退出。
    """
    parser = argparse.ArgumentParser(
        description="模糊问法查询改写检索对比评测（需要 DashScope/Qdrant）",
    )
    parser.add_argument(
        "--use-llm",
        action="store_true",
        help="对模糊问题启用 LLM 改写对比（默认仅规则改写）",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=DEFAULT_TOP_K,
        help=f"基线与改写后检索 Top-K，默认 {DEFAULT_TOP_K}",
    )
    parser.add_argument(
        "--candidate-k",
        type=int,
        default=DEFAULT_CANDIDATE_K,
        help=f"rerank 候选召回数，默认 {DEFAULT_CANDIDATE_K}",
    )
    parser.add_argument(
        "--sub-query-top-k",
        type=int,
        default=DEFAULT_SUB_QUERY_TOP_K,
        help=f"每条子查询召回数，默认 {DEFAULT_SUB_QUERY_TOP_K}",
    )
    parser.add_argument(
        "--merged-top-k",
        type=int,
        default=DEFAULT_MERGED_TOP_K,
        help=f"多查询合并保留数，默认 {DEFAULT_MERGED_TOP_K}",
    )
    args = parser.parse_args(argv)
    for name in ("top_k", "candidate_k", "sub_query_top_k", "merged_top_k"):
        try:
            validate_positive_int(getattr(args, name), name)
        except ValueError as exc:
            parser.error(str(exc))
    return args


def main(argv: Sequence[str] | None = None) -> int:
    """评测入口：读取评测集、执行对比、写入新版本报告并打印摘要。

    参数
    ----
    argv:
        可选命令行参数序列。

    返回
    ----
    int
        进程退出码，成功为 0。
    """
    args = parse_args(argv)
    items = load_fuzzy_set()
    result = evaluate_query_transform(
        items,
        use_llm=args.use_llm,
        top_k=args.top_k,
        candidate_k=args.candidate_k,
        sub_query_top_k=args.sub_query_top_k,
        merged_top_k=args.merged_top_k,
    )
    report_path = write_report(result)
    metrics = result["metrics"]
    print(
        f"评测完成：{result['query_count']} 条查询，报告已写入：{report_path}"
    )
    for name in ("baseline", "rewritten", "merged"):
        item = metrics[name]
        print(
            f"{name}: Top1={_format_rate(item['top1'])}, "
            f"Top3={_format_rate(item['top3'])}, "
            f"MRR={_format_rate(item['mrr'])}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
