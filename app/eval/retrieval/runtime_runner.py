"""运行口径检索评测 runner：按 Agent 实际链路评测检索效果。

与 ``runner.py`` 的全库开放检索压力测试不同，本模块模拟用户真实提问时
经过的检索链路：

    用户问题
      -> parse_params 解析公司代码与年份（确定性规则，不调用 LLM）
      -> retrieve 执行真实检索（公司/年份过滤、查询改写、多年度/多公司分支、
         Rerank 与相关性阈值）
      -> 得到 docs / citations / notices

评测集位于 ``app/eval/retrieval/runtime_set.json``，版本化报告写入
``app/eval/retrieval/reports/retrieval_report_runtime_v{N}.md``。报告使用
独立命名，避免与全库压测的 ``retrieval_report_v{N}.md`` 混淆。

指标口径：
    - 解析正确率：parse_params 解析出的公司代码集合、年份集合是否与评测集
      期望一致；
    - 单公司单年题：按 retrieve 返回结果顺序计算 Top1 / Top3 / MRR；
    - 多年度题：逐年份检查该年期望页是否出现在同年度检索结果中，统计逐年
      平均命中率与全部年份通过率；
    - 多公司题：逐家公司检查该公司期望页是否出现在该公司的检索结果中，
      统计逐公司平均命中率与全部公司通过率；
    - 检索通过率：仅看检索结果是否覆盖题目要求的范围；
    - 完整通过率：解析正确且检索通过；
    - 评测需要真实 DashScope Embedding / Rerank 与 Qdrant 服务；单元测试
      通过注入假 parse_fn / retrieve_fn 离线运行。
"""

from __future__ import annotations

import argparse
import json
import re
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from app.agent.nodes.params import parse_params
from app.agent.nodes.retrieve import retrieve
from app.config import settings
from app.eval.retrieval.runner import (
    DEFAULT_CHUNKS_DIR,
    DEFAULT_TOP_K,
    REPORTS_DIR,
    collect_corpus_stats,
    compute_metrics,
    find_first_hit_rank,
)


EVAL_DIR = Path(__file__).resolve().parent

# 运行口径评测集：题目文本不包含公司代码字段，由 parse_params 从自然语言
# 中解析公司与年份；每题补充 expected_codes / expected_years 作为解析金标。
RUNTIME_SET_PATH = EVAL_DIR / "runtime_set.json"

# 版本化报告命名：retrieval_report_runtime_v1.md、v2 ...
# 与全库压测报告 retrieval_report_v{N}.md 区分，避免覆盖或混淆。
REPORT_PREFIX = "retrieval_report_runtime_v"
REPORT_SUFFIX = ".md"

# 评测时固定使用投研分析意图：解析规则中 analyze / fact / compare 对
# 公司、时间范围的处理一致，不会触发筛选或回测的特殊分支。
DEFAULT_INTENT = "analyze"

__all__ = [
    "DEFAULT_INTENT",
    "EVAL_DIR",
    "REPORT_PREFIX",
    "REPORT_SUFFIX",
    "REPORTS_DIR",
    "RUNTIME_SET_PATH",
    "compute_runtime_metrics",
    "evaluate_runtime",
    "get_next_report_path",
    "load_doc_meta",
    "load_runtime_set",
    "main",
    "parse_args",
    "run_runtime_case",
    "write_report",
]


# ---------------------------------------------------------------------------
# 评测集与文档元数据读取
# ---------------------------------------------------------------------------

def _normalize_code_list(value: object) -> list[str]:
    """把公司代码列表规范化为去空、去重且保持首次出现顺序的字符串列表。

    参数
    ----
    value:
        待规范化的对象；通常是 list/tuple，元素为股票代码字符串。

    返回
    ----
    list[str]
        合法的非空代码字符串列表；非列表/元组或非法元素被忽略。
    """
    if not isinstance(value, (list, tuple)):
        return []
    normalized: list[str] = []
    for item in value:
        if not isinstance(item, str):
            continue
        code = item.strip()
        if code and code not in normalized:
            normalized.append(code)
    return normalized


def _normalize_year_list(value: object) -> list[int]:
    """把年份列表规范化为去重并升序排列的整数列表。

    参数
    ----
    value:
        待规范化的对象；元素必须是整数（布尔值不视为年份）。

    返回
    ----
    list[int]
        去重升序后的年份列表；非法输入返回空列表。
    """
    if not isinstance(value, (list, tuple)):
        return []
    years: set[int] = set()
    for item in value:
        if isinstance(item, bool) or not isinstance(item, int):
            continue
        years.add(item)
    return sorted(years)


def _normalize_expected(value: object) -> list[dict[str, Any]]:
    """规范化期望页列表为 ``[{"doc_id": str, "page": int}]``。

    参数
    ----
    value:
        评测项中的 expected 字段，通常是字典列表。

    返回
    ----
    list[dict[str, Any]]
        每条包含 doc_id 字符串和 page 整数；缺少关键字段或页码非法的条目被忽略。
    """
    if not isinstance(value, (list, tuple)):
        return []
    entries: list[dict[str, Any]] = []
    for item in value:
        if not isinstance(item, dict):
            continue
        doc_id = item.get("doc_id")
        page = item.get("page")
        if doc_id is None or page is None:
            continue
        try:
            page_number = int(page)
        except (TypeError, ValueError):
            continue
        if page_number <= 0:
            continue
        entries.append({"doc_id": str(doc_id), "page": page_number})
    return entries


def load_doc_meta(
    chunks_dir: Path = DEFAULT_CHUNKS_DIR,
) -> dict[str, dict[str, Any]]:
    """读取年报文档元数据映射：doc_id -> {code, report_year}。

    参数
    ----
    chunks_dir:
        年报切块 JSONL 目录，默认 ``data/chunks``。

    返回
    ----
    dict[str, dict[str, Any]]
        doc_id 到公司代码和年报年份的映射；每个 JSONL 文件读取首个合法
        非空行即可拿到文档级字段，避免加载全部 chunk 正文。

    说明
    ----
    - 文件不存在或单行解析失败时跳过该文件，不抛异常；
    - 该映射用于把 expected 页面按年份/公司分组，以及兼容未显式填写
      expected_years 的旧评测集。
    """
    meta: dict[str, dict[str, Any]] = {}
    directory = Path(chunks_dir)
    if not directory.is_dir():
        return meta
    for path in sorted(directory.glob("*.jsonl")):
        try:
            handle = path.open("r", encoding="utf-8")
        except OSError:
            continue
        with handle:
            for line in handle:
                if not line.strip():
                    continue
                try:
                    item = json.loads(line)
                except (TypeError, ValueError):
                    continue
                if not isinstance(item, dict):
                    continue
                doc_id = item.get("doc_id")
                if doc_id is None or not str(doc_id).strip():
                    continue
                meta[str(doc_id).strip()] = {
                    "code": item.get("code"),
                    "report_year": item.get("report_year"),
                }
                break
    return meta


def load_runtime_set(path: Path = RUNTIME_SET_PATH) -> list[dict[str, Any]]:
    """读取并校验运行口径检索评测集。

    参数
    ----
    path:
        评测集 JSON 路径，默认 ``app/eval/retrieval/runtime_set.json``；
        也可以传入旧的 ``retrieval_set.json`` 做运行口径快速对照。

    返回
    ----
    list[dict[str, Any]]
        评测项列表，每项至少包含 id、query、expected；expected_codes /
        expected_years 可缺省，后续由 code 字段或文档元数据补齐。

    异常
    ----
    OSError
        文件读取失败。
    ValueError
        JSON 解析失败、顶层不是列表、评测项缺少关键字段或 ID 重复。
    """
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, list):
        raise ValueError("运行口径评测集顶层必须是 JSON 列表")
    seen_ids: set[str] = set()
    normalized: list[dict[str, Any]] = []
    for index, item in enumerate(data):
        if not isinstance(item, dict):
            raise ValueError(f"评测项 #{index} 必须是 JSON 对象")
        for field in ("id", "query", "expected"):
            if field not in item:
                raise ValueError(f"评测项 #{index} 缺少字段：{field}")
        query_id = str(item.get("id") or "").strip()
        query = item.get("query")
        if not query_id:
            raise ValueError(f"评测项 #{index} 缺少有效 id")
        if query_id in seen_ids:
            raise ValueError(f"评测项 id 重复：{query_id}")
        if not isinstance(query, str) or not query.strip():
            raise ValueError(f"评测项 {query_id} 的 query 必须是非空字符串")
        expected = _normalize_expected(item.get("expected"))
        if not expected:
            raise ValueError(f"评测项 {query_id} 的 expected 不能为空")
        copy_item = dict(item)
        copy_item["id"] = query_id
        copy_item["query"] = query.strip()
        copy_item["expected"] = expected
        if "expected_codes" in item:
            copy_item["expected_codes"] = _normalize_code_list(
                item.get("expected_codes")
            )
        elif item.get("code"):
            copy_item["expected_codes"] = _normalize_code_list([item.get("code")])
        else:
            copy_item.pop("expected_codes", None)
        if "expected_years" in item:
            copy_item["expected_years"] = _normalize_year_list(
                item.get("expected_years")
            )
        else:
            copy_item.pop("expected_years", None)
        normalized.append(copy_item)
        seen_ids.add(query_id)
    return normalized


# ---------------------------------------------------------------------------
# 单题执行
# ---------------------------------------------------------------------------

def _expected_years_for_item(
    item: Mapping[str, Any],
    expected: list[dict[str, Any]],
    doc_meta: Mapping[str, dict[str, Any]],
) -> list[int]:
    """确定评测项的期望年份列表。

    优先使用评测项显式填写的 expected_years；缺省时根据 expected 页面所属
    文档（doc_meta）推导并按年份升序返回，兼容旧的 retrieval_set.json。
    """
    explicit = _normalize_year_list(item.get("expected_years"))
    if explicit:
        return explicit
    years: set[int] = set()
    for entry in expected:
        meta = doc_meta.get(entry["doc_id"])
        if not meta:
            continue
        year = meta.get("report_year")
        if isinstance(year, int) and not isinstance(year, bool):
            years.add(year)
    return sorted(years)


def _expected_codes_for_item(
    item: Mapping[str, Any],
    expected: list[dict[str, Any]],
    doc_meta: Mapping[str, dict[str, Any]],
) -> list[str]:
    """确定评测项的期望公司代码列表。

    优先使用 expected_codes，其次兼容旧评测集的 code 字段，最后根据期望页
    所属文档推导。
    """
    explicit = _normalize_code_list(item.get("expected_codes"))
    if explicit:
        return explicit
    legacy_code = item.get("code")
    if isinstance(legacy_code, str) and legacy_code.strip():
        return [legacy_code.strip()]
    derived: list[str] = []
    for entry in expected:
        meta = doc_meta.get(entry["doc_id"])
        if not meta:
            continue
        code = meta.get("code")
        if isinstance(code, str) and code.strip() and code.strip() not in derived:
            derived.append(code.strip())
    return derived


def _parsed_codes_from_state(parse_state: Mapping[str, Any]) -> list[str]:
    """从 parse_params 返回值中提取规范化后的公司代码列表。"""
    codes = _normalize_code_list(parse_state.get("codes"))
    if codes:
        return codes
    raw_code = parse_state.get("code")
    if isinstance(raw_code, str) and raw_code.strip():
        return [raw_code.strip()]
    return []


def _parsed_years_from_state(parse_state: Mapping[str, Any]) -> list[int]:
    """从 parse_params 返回值的 time_scope 中提取年份列表。"""
    time_scope = parse_state.get("time_scope")
    if not isinstance(time_scope, dict):
        return []
    return _normalize_year_list(time_scope.get("years"))


def _compact_docs(docs: object) -> list[dict[str, Any]]:
    """把 retrieve 返回的 docs 压缩为报告中需要的字段。

    保留 doc_id / page / code / report_year / score，避免报告写入大段正文。
    """
    if not isinstance(docs, (list, tuple)):
        return []
    compact: list[dict[str, Any]] = []
    for doc in docs:
        if not isinstance(doc, dict):
            continue
        compact.append(
            {
                "doc_id": doc.get("doc_id"),
                "page": doc.get("page"),
                "code": doc.get("code"),
                "report_year": doc.get("report_year"),
                "score": doc.get("score"),
            }
        )
    return compact


def _expected_key_set(expected: list[dict[str, Any]]) -> set[tuple[str, int]]:
    """把期望页列表转换为 (doc_id, page) 集合，便于 O(1) 命中判断。"""
    keys: set[tuple[str, int]] = set()
    for entry in expected:
        try:
            keys.add((entry["doc_id"], int(entry["page"])))
        except (KeyError, TypeError, ValueError):
            continue
    return keys


def _doc_key(doc: Mapping[str, Any]) -> tuple[str, int] | None:
    """从检索结果中提取可比较的 (doc_id, page) 键。"""
    doc_id = doc.get("doc_id")
    page = doc.get("page")
    if doc_id is None or page is None:
        return None
    try:
        return str(doc_id), int(page)
    except (TypeError, ValueError):
        return None


def _group_expected(
    expected: list[dict[str, Any]],
    doc_meta: Mapping[str, dict[str, Any]],
    *,
    by: str,
) -> dict[Any, list[dict[str, Any]]]:
    """按文档元数据中的公司代码或年份对期望页分组。

    参数
    ----
    expected:
        规范化后的期望页列表。
    doc_meta:
        doc_id -> {code, report_year} 映射。
    by:
        "code" 按公司代码分组，或 "year" 按年报年份分组。
    """
    grouped: dict[Any, list[dict[str, Any]]] = {}
    for entry in expected:
        meta = doc_meta.get(entry["doc_id"]) or {}
        key = meta.get("code") if by == "code" else meta.get("report_year")
        if key is None:
            continue
        grouped.setdefault(key, []).append(entry)
    return grouped


def _evaluate_single_hit(
    docs: list[dict[str, Any]],
    expected: list[dict[str, Any]],
) -> int | None:
    """单公司单年题：按运行返回顺序计算首次命中排名。"""
    return find_first_hit_rank(docs, expected, top_k=DEFAULT_TOP_K)


def _evaluate_multi_year_hits(
    docs: list[dict[str, Any]],
    expected: list[dict[str, Any]],
    expected_years: list[int],
    doc_meta: Mapping[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    """多年度题：逐年检查该年期望页是否出现在同年度的检索结果中。"""
    grouped = _group_expected(expected, doc_meta, by="year")
    year_results: list[dict[str, Any]] = []
    for year in expected_years:
        expected_set = _expected_key_set(grouped.get(year, []))
        hit_pages: list[dict[str, Any]] = []
        seen: set[tuple[str, int]] = set()
        for doc in docs:
            if doc.get("report_year") != year:
                continue
            key = _doc_key(doc)
            if key is None or key not in expected_set or key in seen:
                continue
            seen.add(key)
            hit_pages.append({"doc_id": key[0], "page": key[1]})
        year_results.append(
            {
                "year": year,
                "hit": bool(hit_pages),
                "hit_pages": hit_pages,
                "expected_count": len(expected_set),
            }
        )
    return year_results


def _evaluate_multi_company_hits(
    docs: list[dict[str, Any]],
    expected: list[dict[str, Any]],
    expected_codes: list[str],
    doc_meta: Mapping[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    """多公司题：逐家公司检查该公司期望页是否出现在该公司的检索结果中。"""
    grouped = _group_expected(expected, doc_meta, by="code")
    company_results: list[dict[str, Any]] = []
    for code in expected_codes:
        code_expected = grouped.get(code, [])
        code_docs = [doc for doc in docs if str(doc.get("code")) == code]
        rank = (
            find_first_hit_rank(code_docs, code_expected, top_k=DEFAULT_TOP_K)
            if code_expected
            else None
        )
        company_results.append(
            {
                "code": code,
                "hit": rank is not None,
                "first_hit_rank": rank,
                "expected_count": len(code_expected),
            }
        )
    return company_results


def run_runtime_case(
    item: Mapping[str, Any],
    *,
    parse_fn: Callable[[Mapping[str, Any]], Mapping[str, Any]] = parse_params,
    retrieve_fn: Callable[[Mapping[str, Any]], Mapping[str, Any]] = retrieve,
    doc_meta: Mapping[str, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """执行一道运行口径检索评测题并返回明细记录。

    参数
    ----
    item:
        评测项，至少包含 id、query、expected；可带 category、
        expected_codes、expected_years。
    parse_fn:
        参数解析函数，默认 ``parse_params``；测试可注入假函数。
    retrieve_fn:
        检索函数，默认 ``retrieve``；测试可注入假函数。
    doc_meta:
        doc_id -> {code, report_year} 映射；为 None 时从 data/chunks 读取。

    返回
    ----
    dict[str, Any]
        包含解析结果、解析是否正确、检索 docs 摘要、命中明细以及
        retrieval_pass / case_pass 等字段的评测记录。

    说明
    ----
    - 评测必须使用 parse_fn 实际解析出的公司代码和年份调用 retrieve，
      不能把金标代码/年份强行注入，否则无法发现真实解析缺口；
    - 单公司单年题按返回顺序计算首次命中排名；多年度题按年份覆盖；
      多公司题按公司覆盖；
    - 检索函数抛出的外部服务异常向上传递，不生成伪造结果。
    """
    if doc_meta is None:
        doc_meta = load_doc_meta()

    query_id = str(item.get("id") or "")
    query = str(item.get("query") or "").strip()
    category = str(item.get("category") or "未分类")
    expected = _normalize_expected(item.get("expected"))
    expected_codes = _expected_codes_for_item(item, expected, doc_meta)
    expected_years = _expected_years_for_item(item, expected, doc_meta)

    # 1. 只解析一次：把解析结果同时用于解析正确率判断和真实检索调用。
    parse_state = parse_fn({"question": query, "intent": DEFAULT_INTENT})
    if not isinstance(parse_state, Mapping):
        parse_state = {}
    parsed_codes = _parsed_codes_from_state(parse_state)
    parsed_years = _parsed_years_from_state(parse_state)
    company_parse_ok = bool(expected_codes) and set(parsed_codes) == set(
        expected_codes
    )
    year_parse_ok = bool(expected_years) and parsed_years == expected_years
    parse_ok = company_parse_ok and year_parse_ok

    parse_errors: list[str] = []
    if not company_parse_ok:
        parse_errors.append(
            "公司代码解析不一致：期望 "
            f"{'、'.join(expected_codes) if expected_codes else '无'}，实际 "
            f"{'、'.join(parsed_codes) if parsed_codes else '未解析'}"
        )
    if not year_parse_ok:
        parse_errors.append(
            "年份解析不一致：期望 "
            f"{'、'.join(str(y) for y in expected_years) if expected_years else '无'}，实际 "
            f"{'、'.join(str(y) for y in parsed_years) if parsed_years else '未解析'}"
        )

    # 2. 用实际解析结果调用 retrieve；额外字段不会影响 retrieve 读取的
    #    question / code / codes / time_scope。
    retrieve_state: dict[str, Any] = {"question": query}
    retrieve_state.update(dict(parse_state))
    retrieve_result = retrieve_fn(retrieve_state)
    if not isinstance(retrieve_result, Mapping):
        retrieve_result = {}
    raw_docs = retrieve_result.get("docs")
    docs = [doc for doc in raw_docs if isinstance(doc, dict)] if isinstance(
        raw_docs, (list, tuple)
    ) else []
    compact_docs = _compact_docs(docs)

    # 3. 按题目形态计算命中明细：多公司优先，其次多年度，最后单公司单年。
    mode = "single"
    first_hit_rank: int | None = None
    year_hits: list[dict[str, Any]] = []
    company_hits: list[dict[str, Any]] = []
    retrieval_pass = False

    if len(expected_codes) > 1:
        mode = "multi_company"
        company_hits = _evaluate_multi_company_hits(
            docs, expected, expected_codes, doc_meta
        )
        retrieval_pass = bool(company_hits) and all(
            bool(entry.get("hit")) for entry in company_hits
        )
    elif len(expected_years) > 1:
        mode = "multi_year"
        year_hits = _evaluate_multi_year_hits(
            docs, expected, expected_years, doc_meta
        )
        retrieval_pass = bool(year_hits) and all(
            bool(entry.get("hit")) for entry in year_hits
        )
    else:
        first_hit_rank = _evaluate_single_hit(docs, expected)
        retrieval_pass = first_hit_rank is not None

    return {
        "id": query_id,
        "query": query,
        "category": category,
        "expected": expected,
        "expected_codes": expected_codes,
        "expected_years": expected_years,
        "parsed_codes": parsed_codes,
        "parsed_years": parsed_years,
        "company_parse_ok": company_parse_ok,
        "year_parse_ok": year_parse_ok,
        "parse_ok": parse_ok,
        "parse_errors": parse_errors,
        "mode": mode,
        "first_hit_rank": first_hit_rank,
        "year_hits": year_hits,
        "company_hits": company_hits,
        "docs": compact_docs,
        "citations": retrieve_result.get("citations") or [],
        "notices": retrieve_result.get("notices") or [],
        "query_rewrite": retrieve_result.get("query_rewrite"),
        "retrieval_pass": retrieval_pass,
        "case_pass": parse_ok and retrieval_pass,
    }


# ---------------------------------------------------------------------------
# 指标汇总
# ---------------------------------------------------------------------------

def _safe_rate(numerator: int, denominator: int) -> float:
    """计算比例；分母为 0 时返回 0.0，避免除零异常。"""
    if denominator <= 0:
        return 0.0
    return numerator / denominator


def _safe_mean(values: list[float]) -> float:
    """计算平均值；空列表返回 0.0。"""
    if not values:
        return 0.0
    return sum(values) / len(values)


def _category_metrics(records: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """按类别汇总解析正确率与检索通过率，保持类别首次出现顺序。"""
    grouped: dict[str, list[dict[str, Any]]] = {}
    for record in records:
        category = str(record.get("category") or "未分类")
        grouped.setdefault(category, []).append(record)
    result: dict[str, dict[str, Any]] = {}
    for category, items in grouped.items():
        total = len(items)
        result[category] = {
            "count": total,
            "parse_accuracy": _safe_rate(
                sum(1 for item in items if item.get("parse_ok")), total
            ),
            "retrieval_pass_rate": _safe_rate(
                sum(1 for item in items if item.get("retrieval_pass")), total
            ),
            "full_pass_rate": _safe_rate(
                sum(1 for item in items if item.get("case_pass")), total
            ),
        }
    return result


def compute_runtime_metrics(records: list[dict[str, Any]]) -> dict[str, Any]:
    """根据逐题记录汇总运行口径指标。

    参数
    ----
    records:
        run_runtime_case 返回的记录列表。

    返回
    ----
    dict[str, Any]
        包含 parse、single_year、multi_year、multi_company、overall、
        by_category 六部分指标的字典。

    说明
    ----
    - 单公司单年题复用全库压测 runner 的 compute_metrics（Top1/Top3/MRR@5）；
    - 多年度题使用逐年命中覆盖率与全部年份通过率；
    - 多公司题使用逐公司命中覆盖率与全部公司通过率；
    - 解析指标与检索指标分开统计，避免解析失败被误归为检索失败。
    """
    valid = [record for record in records if isinstance(record, dict)]
    total = len(valid)

    parse_metrics = {
        "company_accuracy": _safe_rate(
            sum(1 for record in valid if record.get("company_parse_ok")), total
        ),
        "year_accuracy": _safe_rate(
            sum(1 for record in valid if record.get("year_parse_ok")), total
        ),
        "both_accuracy": _safe_rate(
            sum(1 for record in valid if record.get("parse_ok")), total
        ),
    }

    single_records = [r for r in valid if r.get("mode") == "single"]
    single_metrics = compute_metrics(single_records, top_k=DEFAULT_TOP_K)
    single_metrics["count"] = len(single_records)
    single_metrics["pass_rate"] = _safe_rate(
        sum(1 for r in single_records if r.get("retrieval_pass")),
        len(single_records),
    )

    multi_year_records = [r for r in valid if r.get("mode") == "multi_year"]
    multi_year_coverages: list[float] = []
    multi_year_all_hits = 0
    for record in multi_year_records:
        year_hits = record.get("year_hits") or []
        total_years = len(year_hits)
        hit_years = sum(1 for entry in year_hits if entry.get("hit"))
        multi_year_coverages.append(_safe_rate(hit_years, total_years))
        if total_years > 0 and hit_years == total_years:
            multi_year_all_hits += 1
    multi_year_metrics = {
        "count": len(multi_year_records),
        "year_hit_rate": _safe_mean(multi_year_coverages),
        "all_years_pass_rate": _safe_rate(
            multi_year_all_hits, len(multi_year_records)
        ),
    }

    multi_company_records = [
        r for r in valid if r.get("mode") == "multi_company"
    ]
    multi_company_coverages: list[float] = []
    multi_company_all_hits = 0
    for record in multi_company_records:
        company_hits = record.get("company_hits") or []
        total_companies = len(company_hits)
        hit_companies = sum(1 for entry in company_hits if entry.get("hit"))
        multi_company_coverages.append(
            _safe_rate(hit_companies, total_companies)
        )
        if total_companies > 0 and hit_companies == total_companies:
            multi_company_all_hits += 1
    multi_company_metrics = {
        "count": len(multi_company_records),
        "company_hit_rate": _safe_mean(multi_company_coverages),
        "all_companies_pass_rate": _safe_rate(
            multi_company_all_hits, len(multi_company_records)
        ),
    }

    overall_metrics = {
        "retrieval_pass_rate": _safe_rate(
            sum(1 for record in valid if record.get("retrieval_pass")), total
        ),
        "full_pass_rate": _safe_rate(
            sum(1 for record in valid if record.get("case_pass")), total
        ),
    }

    return {
        "query_count": total,
        "parse": parse_metrics,
        "single_year": single_metrics,
        "multi_year": multi_year_metrics,
        "multi_company": multi_company_metrics,
        "overall": overall_metrics,
        "by_category": _category_metrics(valid),
    }


# ---------------------------------------------------------------------------
# 评测执行与报告生成
# ---------------------------------------------------------------------------

def evaluate_runtime(
    gold_set: list[dict[str, Any]],
    *,
    parse_fn: Callable[[Mapping[str, Any]], Mapping[str, Any]] = parse_params,
    retrieve_fn: Callable[[Mapping[str, Any]], Mapping[str, Any]] = retrieve,
    doc_meta: Mapping[str, dict[str, Any]] | None = None,
    dataset_path: str | None = None,
) -> dict[str, Any]:
    """运行整套运行口径检索评测并返回结果字典。

    参数
    ----
    gold_set:
        load_runtime_set 返回的评测项列表。
    parse_fn / retrieve_fn:
        可注入的解析与检索函数，默认使用真实 parse_params / retrieve。
    doc_meta:
        可选的文档元数据映射；为 None 时从 data/chunks 读取。
    dataset_path:
        报告展示用的评测集路径文本。

    返回
    ----
    dict[str, Any]
        包含 query_count、metrics、records、dataset_path、runtime_config
        等字段的评测结果。

    异常
    ----
    ValueError
        gold_set 不是列表。
    """
    if not isinstance(gold_set, list):
        raise ValueError("gold_set 必须是列表")
    if doc_meta is None:
        doc_meta = load_doc_meta()

    records: list[dict[str, Any]] = []
    for item in gold_set:
        if not isinstance(item, dict):
            continue
        records.append(
            run_runtime_case(
                item,
                parse_fn=parse_fn,
                retrieve_fn=retrieve_fn,
                doc_meta=doc_meta,
            )
        )

    return {
        "query_count": len(records),
        "dataset_path": dataset_path or str(RUNTIME_SET_PATH),
        "records": records,
        "metrics": compute_runtime_metrics(records),
        "runtime_config": {
            "query_transform_enabled": bool(settings.query_transform_enabled),
            "query_transform_llm_enabled": bool(
                settings.query_transform_llm_enabled
            ),
        },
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


def _format_expected(expected: list[dict[str, Any]]) -> str:
    """把期望页格式化为 doc_id/page 列表。"""
    parts = [
        f"{item.get('doc_id')}/{item.get('page')}"
        for item in expected
        if isinstance(item, dict)
    ]
    return "、".join(parts) if parts else "无"


def _format_docs(docs: list[dict[str, Any]], limit: int = 8) -> str:
    """把返回结果格式化为 doc_id/page 列表，限制展示数量避免报告过长。"""
    parts: list[str] = []
    for item in docs[:limit]:
        if not isinstance(item, dict):
            continue
        parts.append(f"{item.get('doc_id')}/{item.get('page')}")
    if len(docs) > limit:
        parts.append(f"...（共 {len(docs)} 条）")
    return "、".join(parts) if parts else "无"


def _format_hit_summary(record: dict[str, Any]) -> str:
    """生成逐题明细表中的命中情况文本。"""
    mode = record.get("mode")
    if mode == "multi_year":
        year_hits = record.get("year_hits") or []
        hit_years = [str(entry.get("year")) for entry in year_hits if entry.get("hit")]
        missed_years = [
            str(entry.get("year")) for entry in year_hits if not entry.get("hit")
        ]
        summary = f"年份命中 {len(hit_years)}/{len(year_hits)}"
        if missed_years:
            summary += f"（未命中：{'、'.join(missed_years)}）"
        return summary
    if mode == "multi_company":
        company_hits = record.get("company_hits") or []
        hit_codes = [str(entry.get("code")) for entry in company_hits if entry.get("hit")]
        missed_codes = [
            str(entry.get("code")) for entry in company_hits if not entry.get("hit")
        ]
        summary = f"公司命中 {len(hit_codes)}/{len(company_hits)}"
        if missed_codes:
            summary += f"（未命中：{'、'.join(missed_codes)}）"
        return summary
    return f"首次命中排名：{_format_rank(record.get('first_hit_rank'))}"


def _format_corpus_for_runtime(corpus: dict[str, object]) -> str:
    """把语料统计格式化为运行口径报告说明。"""
    company_count = corpus.get("company_count", 0)
    report_count = corpus.get("report_count", 0)
    chunk_count = corpus.get("chunk_count", 0)
    year_min = corpus.get("year_min")
    year_max = corpus.get("year_max")
    if year_min is not None and year_max is not None:
        year_scope = f"{year_min}~{year_max} 年"
    else:
        year_scope = "年份未知"
    return (
        f"覆盖 {company_count} 家公司、{year_scope}、{report_count} 份年报、"
        f"{chunk_count} 个 chunk（公司/年份过滤由 parse_params 解析后在检索层下推）"
    )


def get_next_report_path(reports_dir: Path | None = None) -> Path:
    """返回下一个可用的运行口径版本化报告路径。

    扫描 reports 目录下已有的 ``retrieval_report_runtime_v{N}.md``，取最大
    版本号加 1；不会覆盖历史报告。

    参数
    ----
    reports_dir:
        可选报告目录；为 None 时使用模块级 ``REPORTS_DIR``（默认
        ``app/eval/retrieval/reports``）。
    """
    directory = Path(reports_dir) if reports_dir is not None else Path(REPORTS_DIR)
    pattern = re.compile(
        rf"^{re.escape(REPORT_PREFIX)}(\d+){re.escape(REPORT_SUFFIX)}$"
    )
    max_version = 0
    if directory.is_dir():
        for existing in directory.glob(f"{REPORT_PREFIX}*{REPORT_SUFFIX}"):
            match = pattern.match(existing.name)
            if match:
                max_version = max(max_version, int(match.group(1)))
    return directory / f"{REPORT_PREFIX}{max_version + 1}{REPORT_SUFFIX}"


def write_report(
    result: dict[str, Any],
    path: Path | None = None,
) -> Path:
    """把运行口径评测结果写入新的 Markdown 报告，不覆盖已有文件。

    参数
    ----
    result:
        evaluate_runtime 返回的结果字典；可带 corpus 语料统计。
    path:
        可选输出路径；为 None 时自动生成
        ``retrieval_report_runtime_v{N}.md``。路径已存在时拒绝覆盖。

    返回
    ----
    Path
        实际写入的报告路径。

    异常
    ----
    FileExistsError
        指定报告路径已存在。
    OSError
        报告写入失败。
    """
    if path is None:
        report_path = get_next_report_path()
    else:
        report_path = Path(path)
        if report_path.exists():
            raise FileExistsError(f"报告文件已存在，拒绝覆盖：{report_path}")
    report_path.parent.mkdir(parents=True, exist_ok=True)

    records = result.get("records") or []
    metrics = result.get("metrics") or {}
    parse_metrics = metrics.get("parse") or {}
    single_metrics = metrics.get("single_year") or {}
    multi_year_metrics = metrics.get("multi_year") or {}
    multi_company_metrics = metrics.get("multi_company") or {}
    overall_metrics = metrics.get("overall") or {}
    by_category = metrics.get("by_category") or {}
    corpus = result.get("corpus")
    if not isinstance(corpus, dict):
        corpus = collect_corpus_stats()
    runtime_config = result.get("runtime_config") or {}
    dataset_path = result.get("dataset_path") or str(RUNTIME_SET_PATH)

    lines: list[str] = []
    lines.append("# 检索评测报告（运行口径）")
    lines.append("")
    lines.append("## 1. 评测说明")
    lines.append("")
    lines.append(f"- 评测集：`{dataset_path}`，共 {result.get('query_count', len(records))} 条查询；")
    lines.append(f"- 语料范围：{_format_corpus_for_runtime(corpus)}；")
    lines.append(
        "- 检索链路：`parse_params` 解析公司与年份 → `retrieve` 执行真实检索"
        "（公司/年份过滤、查询改写、多年度/多公司分支、Rerank 与相关性阈值）；"
    )
    lines.append(
        "- 查询改写配置：规则改写 "
        f"{'开启' if runtime_config.get('query_transform_enabled', True) else '关闭'}，"
        "LLM 改写 "
        f"{'开启' if runtime_config.get('query_transform_llm_enabled', False) else '关闭'}；"
    )
    lines.append(
        "- 口径说明：本报告反映 Agent 实际运行口径下的检索效果，与全库开放检索"
        "压力测试报告（`retrieval_report_v*.md`）的 `code=None`、`year=None` 口径"
        "不可直接比较；解析结果与检索结果分开统计。"
    )
    lines.append("")
    lines.append("## 2. 指标汇总")
    lines.append("")
    lines.append("### 2.1 解析正确率")
    lines.append("")
    lines.append("| 指标 | 数值 |")
    lines.append("|---|---:|")
    lines.append(f"| 公司代码解析正确率 | {_format_rate(parse_metrics.get('company_accuracy'))} |")
    lines.append(f"| 年份解析正确率 | {_format_rate(parse_metrics.get('year_accuracy'))} |")
    lines.append(f"| 公司+年份均正确率 | {_format_rate(parse_metrics.get('both_accuracy'))} |")
    lines.append("")
    lines.append("### 2.2 单公司单年题（Top1 / Top3 / MRR@5）")
    lines.append("")
    lines.append("| 题数 | Top1 | Top3 | MRR | 检索通过率 |")
    lines.append("|---:|---:|---:|---:|---:|")
    lines.append(
        f"| {single_metrics.get('count', 0)} | "
        f"{_format_rate(single_metrics.get('top1'))} | "
        f"{_format_rate(single_metrics.get('top3'))} | "
        f"{_format_rate(single_metrics.get('mrr'))} | "
        f"{_format_rate(single_metrics.get('pass_rate'))} |"
    )
    lines.append("")
    lines.append("### 2.3 多年度题（逐年覆盖）")
    lines.append("")
    lines.append("| 题数 | 逐年平均命中率 | 全部年份通过率 |")
    lines.append("|---:|---:|---:|")
    lines.append(
        f"| {multi_year_metrics.get('count', 0)} | "
        f"{_format_rate(multi_year_metrics.get('year_hit_rate'))} | "
        f"{_format_rate(multi_year_metrics.get('all_years_pass_rate'))} |"
    )
    lines.append("")
    lines.append("### 2.4 多公司题（逐公司覆盖）")
    lines.append("")
    lines.append("| 题数 | 逐公司平均命中率 | 全部公司通过率 |")
    lines.append("|---:|---:|---:|")
    lines.append(
        f"| {multi_company_metrics.get('count', 0)} | "
        f"{_format_rate(multi_company_metrics.get('company_hit_rate'))} | "
        f"{_format_rate(multi_company_metrics.get('all_companies_pass_rate'))} |"
    )
    lines.append("")
    lines.append("### 2.5 总体")
    lines.append("")
    lines.append("| 指标 | 数值 |")
    lines.append("|---|---:|")
    lines.append(f"| 检索通过率 | {_format_rate(overall_metrics.get('retrieval_pass_rate'))} |")
    lines.append(f"| 完整通过率（解析正确且检索通过） | {_format_rate(overall_metrics.get('full_pass_rate'))} |")
    lines.append("")
    if by_category:
        lines.append("### 2.6 分类汇总")
        lines.append("")
        lines.append("| 类别 | 题数 | 解析正确率 | 检索通过率 | 完整通过率 |")
        lines.append("|---|---:|---:|---:|---:|")
        for category, item in by_category.items():
            lines.append(
                f"| {category} | {item.get('count', 0)} | "
                f"{_format_rate(item.get('parse_accuracy'))} | "
                f"{_format_rate(item.get('retrieval_pass_rate'))} | "
                f"{_format_rate(item.get('full_pass_rate'))} |"
            )
        lines.append("")

    lines.append("## 3. 逐题明细")
    lines.append("")
    lines.append(
        "| 题目 | 类别 | 解析公司 | 解析年份 | 解析 | 命中情况 | 结果 |"
    )
    lines.append("|---|---|---|---|---|---|---|")
    for record in records:
        parsed_codes = record.get("parsed_codes") or []
        parsed_years = record.get("parsed_years") or []
        parse_status = "正确" if record.get("parse_ok") else "错误"
        if not record.get("parse_ok"):
            parsed_codes_text = "、".join(parsed_codes) if parsed_codes else "未解析"
            parsed_years_text = (
                "、".join(str(year) for year in parsed_years)
                if parsed_years
                else "未解析"
            )
        else:
            parsed_codes_text = "、".join(parsed_codes)
            parsed_years_text = "、".join(str(year) for year in parsed_years)
        if record.get("case_pass"):
            outcome = "通过"
        elif record.get("retrieval_pass"):
            outcome = "检索命中但解析失败"
        else:
            outcome = "未通过"
        lines.append(
            f"| {record.get('id')}「{record.get('query')}」 | "
            f"{record.get('category')} | {parsed_codes_text} | "
            f"{parsed_years_text} | {parse_status} | "
            f"{_format_hit_summary(record)} | {outcome} |"
        )
    lines.append("")

    lines.append("## 4. 失败案例")
    lines.append("")
    parse_failures = [record for record in records if not record.get("parse_ok")]
    lines.append("### 4.1 解析失败")
    lines.append("")
    if not parse_failures:
        lines.append("- 无。")
    else:
        for record in parse_failures:
            errors = "；".join(record.get("parse_errors") or [])
            lines.append(
                f"- {record.get('id')}「{record.get('query')}」：{errors}"
            )
    lines.append("")
    retrieval_failures = [record for record in records if not record.get("retrieval_pass")]
    lines.append("### 4.2 检索未通过")
    lines.append("")
    if not retrieval_failures:
        lines.append("- 无。")
    else:
        for record in retrieval_failures:
            lines.append(
                f"- {record.get('id')}「{record.get('query')}」："
                f"期望 {_format_expected(record.get('expected') or [])}；"
                f"返回 {_format_docs(record.get('docs') or [])}；"
                f"命中情况 {_format_hit_summary(record)}"
            )
    lines.append("")
    lines.append("## 5. 口径与使用说明")
    lines.append("")
    lines.append(
        "- 本报告使用真实 `parse_params` 与 `retrieve` 链路，题目中的公司与年份必须由"
        "解析规则自行识别，不能注入金标代码或年份；"
    )
    lines.append(
        "- 单公司单年题按 `retrieve` 返回顺序计算 Top1 / Top3 / MRR@5；多年度题按年份"
        "分别检查覆盖，多公司题按公司分别检查覆盖；"
    )
    lines.append(
        "- 全库开放检索压力测试仍使用原有 `runner.py` 与 `retrieval_report_v*.md`，"
        "用于观察检索算法在跨公司、跨年份干扰下的排序能力，两组报告分开维护。"
    )
    lines.append("")

    try:
        with report_path.open("x", encoding="utf-8") as handle:
            handle.write("\n".join(lines) + "\n")
    except FileExistsError as exc:
        raise FileExistsError(f"报告文件已存在，拒绝覆盖：{report_path}") from exc
    return report_path


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """解析运行口径评测命令行参数。

    参数
    ----
    argv:
        可选参数列表；默认读取 sys.argv。

    返回
    ----
    argparse.Namespace
        包含 set_path 与 output_path 的命名空间。
    """
    parser = argparse.ArgumentParser(
        description="运行口径检索评测：parse_params -> retrieve"
    )
    parser.add_argument(
        "--set",
        dest="set_path",
        default=str(RUNTIME_SET_PATH),
        help="评测集 JSON 路径，默认 app/eval/retrieval/runtime_set.json",
    )
    parser.add_argument(
        "--output",
        dest="output_path",
        default=None,
        help="报告输出路径；默认自动生成下一个 retrieval_report_runtime_v{N}.md",
    )
    return parser.parse_args(argv)


def _display_dataset_path(path: Path) -> str:
    """尽量把评测集路径显示为相对项目根的 POSIX 路径。"""
    try:
        resolved = path.resolve()
        root = Path(__file__).resolve().parents[3]
        return resolved.relative_to(root).as_posix()
    except (OSError, ValueError):
        return path.as_posix()


def main(argv: Sequence[str] | None = None) -> int:
    """运行口径评测入口：读取评测集、执行解析与检索、写入版本化报告。"""
    args = parse_args(argv)
    dataset_path = Path(args.set_path)
    gold_set = load_runtime_set(dataset_path)
    result = evaluate_runtime(
        gold_set,
        dataset_path=_display_dataset_path(dataset_path),
    )
    result["corpus"] = collect_corpus_stats()
    output_path = Path(args.output_path) if args.output_path else None
    report_path = write_report(result, output_path)

    metrics = result["metrics"]
    print(
        f"评测完成：{result['query_count']} 条查询，报告已写入：{report_path}"
    )
    print(
        "解析正确率："
        f"公司={_format_rate(metrics['parse']['company_accuracy'])}, "
        f"年份={_format_rate(metrics['parse']['year_accuracy'])}, "
        f"两者={_format_rate(metrics['parse']['both_accuracy'])}"
    )
    print(
        "单公司单年："
        f"Top1={_format_rate(metrics['single_year']['top1'])}, "
        f"Top3={_format_rate(metrics['single_year']['top3'])}, "
        f"MRR={_format_rate(metrics['single_year']['mrr'])}"
    )
    print(
        "多年度："
        f"逐年平均命中率={_format_rate(metrics['multi_year']['year_hit_rate'])}, "
        f"全部年份通过率={_format_rate(metrics['multi_year']['all_years_pass_rate'])}"
    )
    print(
        "多公司："
        f"逐公司平均命中率={_format_rate(metrics['multi_company']['company_hit_rate'])}, "
        f"全部公司通过率={_format_rate(metrics['multi_company']['all_companies_pass_rate'])}"
    )
    print(
        "总体："
        f"检索通过率={_format_rate(metrics['overall']['retrieval_pass_rate'])}, "
        f"完整通过率={_format_rate(metrics['overall']['full_pass_rate'])}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
