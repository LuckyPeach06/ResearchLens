"""端到端评测金标集结构校验测试。

纯离线结构与本地数据一致性检查，不访问网络、不调用 LLM：

1. 40 条记录、ID 唯一且为 e01~e40（原 23 题 + 新增 17 题）；
2. 必需字段类型、枚举值、数值有限性与容差合法性；多轮题支持
   ``follow_up_questions``；
3. 公司代码属于股票池、引用元数据格式合法；
4. 公告题必须要求引用，选股/回测题不要求引用；known_gap 当前为 0 条（若出现必须属于对比题）；
5. 本地 data/chunks 存在时校验所有 reference_citations 都能在 chunk 元数据定位；
6. 非回测题的 expected_periods 必须存在于本地 financial_report；
7. 回测/因子题经 planner + parse_params 得到预期工具与参数。
"""

from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Any

import pytest

from app.agent.nodes.params import parse_params
from app.agent.nodes.planner import plan
from app.data.pool import POOL_BY_CODE

ROOT = Path(__file__).resolve().parents[2]
GOLD_SET_PATH = ROOT / "app" / "eval" / "e2e" / "gold_set.json"
CHUNKS_DIR = ROOT / "data" / "chunks"

CATEGORIES = ("诊股", "选股", "公告", "对比", "回测")
EXPECTED_CATEGORY_COUNTS = {
    "诊股": 14,
    "选股": 8,
    "公告": 7,
    "对比": 8,
    "回测": 3,
}
INTENTS = {"fact", "analyze", "screen", "compare", "backtest"}
DIFFICULTIES = {"easy", "medium", "hard"}
BEHAVIORS = {"answer", "degrade"}
CATEGORY_INTENTS = {
    "诊股": "analyze",
    "选股": "screen",
    "公告": "fact",
    "对比": "compare",
    "回测": "backtest",
}
REQUIRED_FIELDS = (
    "id",
    "category",
    "subcategory",
    "difficulty",
    "question",
    "expected_intent",
    "expected_codes",
    "expected_periods",
    "reference_answer",
    "key_points",
    "expected_numbers",
    "reference_citations",
    "citation_required",
    "known_gap",
    "expected_behavior",
    "notes",
)
CODE_PATTERN = re.compile(r"^[0-9]{6}$")
PERIOD_PATTERN = re.compile(r"^[0-9]{4}-[0-9]{2}-[0-9]{2}$")


def load_gold_set() -> list[dict[str, Any]]:
    """读取金标集 JSON 并确认顶层是列表。"""
    data = json.loads(GOLD_SET_PATH.read_text(encoding="utf-8"))
    assert isinstance(data, list), "gold_set.json 顶层必须是 JSON 列表"
    return data


@pytest.fixture(scope="module")
def gold_set() -> list[dict[str, Any]]:
    """模块级复用金标集数据。"""
    return load_gold_set()


def test_gold_set_has_40_entries_with_balanced_categories(gold_set):
    """金标集恰好 40 条，ID 为 e01~e40，类别分布 14/8/7/8/3。"""
    assert len(gold_set) == 40

    ids = sorted(item.get("id") for item in gold_set)
    assert ids == [f"e{index:02d}" for index in range(1, 41)]

    counts = {category: 0 for category in CATEGORIES}
    for item in gold_set:
        counts[item.get("category")] = counts.get(item.get("category"), 0) + 1
    assert counts == EXPECTED_CATEGORY_COUNTS


def test_multi_turn_entries_have_valid_follow_up_questions(gold_set):
    """仅 e39/e40 为多轮题，follow_up_questions 必须是非空字符串列表。"""
    multi_turn_ids: list[str] = []
    for item in gold_set:
        if "follow_up_questions" not in item:
            continue
        multi_turn_ids.append(item["id"])
        follow_ups = item["follow_up_questions"]
        assert isinstance(follow_ups, list) and follow_ups, item["id"]
        assert all(
            isinstance(text, str) and text.strip() for text in follow_ups
        ), item["id"]

    assert multi_turn_ids == ["e39", "e40"]


def test_entries_have_required_fields_and_valid_types(gold_set):
    """每条记录包含全部必需字段且类型、枚举、数值、引用格式合法。"""
    for item in gold_set:
        item_id = item.get("id", "<missing>")
        for field in REQUIRED_FIELDS:
            assert field in item, f"{item_id} 缺少字段 {field}"

        for field in ("id", "category", "subcategory", "difficulty", "question",
                      "expected_intent", "reference_answer", "expected_behavior",
                      "notes"):
            assert isinstance(item[field], str), f"{item_id}.{field} 必须是字符串"
            assert item[field].strip(), f"{item_id}.{field} 不能为空"

        assert item["difficulty"] in DIFFICULTIES, item_id
        assert item["expected_intent"] in INTENTS, item_id
        assert item["expected_behavior"] in BEHAVIORS, item_id
        assert isinstance(item["citation_required"], bool), item_id
        assert isinstance(item["known_gap"], bool), item_id

        expected_codes = item["expected_codes"]
        assert isinstance(expected_codes, list) and expected_codes, item_id
        assert len(expected_codes) == len(set(expected_codes)), item_id
        for code in expected_codes:
            assert isinstance(code, str) and CODE_PATTERN.fullmatch(code), item_id
            assert code in POOL_BY_CODE, f"{item_id} 代码 {code} 不在股票池"

        periods = item["expected_periods"]
        assert isinstance(periods, list) and periods, item_id
        for period in periods:
            assert isinstance(period, str) and PERIOD_PATTERN.fullmatch(period), item_id

        key_points = item["key_points"]
        assert isinstance(key_points, list) and key_points, item_id
        assert all(isinstance(point, str) and point.strip() for point in key_points)

        numbers = item["expected_numbers"]
        assert isinstance(numbers, list), item_id
        for number in numbers:
            assert isinstance(number, dict), item_id
            assert isinstance(number.get("label"), str) and number["label"].strip()
            assert isinstance(number.get("unit"), str) and number["unit"].strip()
            value = number.get("value")
            assert isinstance(value, (int, float)) and not isinstance(value, bool), item_id
            assert math.isfinite(value), f"{item_id} 数值必须是有限数"
            tolerance = number.get("tolerance_relative")
            assert isinstance(tolerance, (int, float)) and not isinstance(tolerance, bool)
            assert tolerance > 0, item_id

        citations = item["reference_citations"]
        assert isinstance(citations, list), item_id
        for citation in citations:
            assert isinstance(citation, dict), item_id
            assert isinstance(citation.get("doc_id"), str) and citation["doc_id"].strip()
            page = citation.get("page")
            assert isinstance(page, int) and not isinstance(page, bool) and page > 0

    # 同时确保可严格 JSON 序列化（无 NaN/Infinity）。
    json.dumps(gold_set, ensure_ascii=False, allow_nan=False)


def test_category_contracts_and_citation_rules(gold_set):
    """按类别校验期望意图、引用要求与 known_gap 约束。"""
    known_gap_ids = []
    for item in gold_set:
        item_id = item["id"]
        category = item["category"]
        assert category in CATEGORIES, item_id
        assert item["expected_intent"] == CATEGORY_INTENTS[category], item_id

        if item["citation_required"]:
            assert item["reference_citations"], f"{item_id} 要求引用但未给标准引用"
        else:
            assert item["reference_citations"] == [], f"{item_id} 不要求引用但给了引用"

        if category == "公告":
            assert item["citation_required"] is True, item_id
            assert item["reference_citations"], item_id
        if category == "选股":
            assert item["citation_required"] is False, item_id
            assert item["expected_codes"], item_id
        if category == "回测":
            assert item["citation_required"] is False, item_id
            assert item["expected_codes"], item_id
        if item["known_gap"]:
            known_gap_ids.append(item_id)
            assert category == "对比", item_id
            assert item["expected_behavior"] == "answer", item_id

    assert known_gap_ids == []


def test_reference_citations_exist_in_local_chunks(gold_set):
    """本地 chunk 数据存在时，所有标准引用页都能在对应 doc_id 中定位。"""
    jsonl_files = sorted(CHUNKS_DIR.glob("*.jsonl")) if CHUNKS_DIR.is_dir() else []
    if not jsonl_files:
        pytest.skip("本地 data/chunks 不存在，跳过引用页码一致性检查")

    available: set[tuple[str, int]] = set()
    for path in jsonl_files:
        with path.open(encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                record = json.loads(line)
                doc_id = record.get("doc_id")
                page = record.get("page")
                if isinstance(doc_id, str) and isinstance(page, int):
                    available.add((doc_id, page))

    missing: list[tuple[str, str, int]] = []
    for item in gold_set:
        for citation in item["reference_citations"]:
            key = (citation["doc_id"], citation["page"])
            if key not in available:
                missing.append((item["id"], citation["doc_id"], citation["page"]))

    assert missing == [], f"以下引用页在本地 chunks 中不存在：{missing}"


def test_expected_periods_exist_in_local_financial_report(gold_set):
    """非回测题的 expected_periods 均存在于本地 financial_report 表。"""
    db_path = ROOT / "data" / "research_lens.duckdb"
    if not db_path.is_file():
        pytest.skip("本地 DuckDB 不存在，跳过报告期一致性检查")

    import duckdb

    conn = duckdb.connect(str(db_path), read_only=True)
    try:
        available = {
            str(row[0])
            for row in conn.execute(
                "SELECT DISTINCT period FROM financial_report"
            ).fetchall()
        }
    finally:
        conn.close()

    missing: list[tuple[str, str]] = []
    for item in gold_set:
        if item["category"] == "回测":
            continue
        for period in item["expected_periods"]:
            if period not in available:
                missing.append((item["id"], period))

    assert missing == [], f"以下期望报告期不在本地财务表中：{missing}"


@pytest.mark.parametrize(
    ("case_id", "expected_tool", "expected_args"),
    [
        (
            "e21",
            "run_factor_backtest",
            {
                "factor": "momentum",
                "top_n": 3,
                "start_date": "2023-01-01",
                "end_date": "2026-12-31",
            },
        ),
        (
            "e22",
            "run_factor_backtest",
            {"factor": "value", "top_n": 3},
        ),
        (
            "e23",
            "calc_factors",
            {
                "code": "600519",
                "factors": ["momentum", "value", "quality"],
                "as_of": "2025-12-31",
            },
        ),
    ],
)
def test_backtest_cases_parse_expected_tool_args(
    gold_set,
    case_id,
    expected_tool,
    expected_args,
):
    """回测/因子题经 planner + parse_params 得到预期工具与参数。"""
    case = next(item for item in gold_set if item["id"] == case_id)
    planned = plan(
        {"intent": "backtest", "question": case["question"]}
    )["plan"]
    parsed = parse_params(
        {
            "intent": "backtest",
            "question": case["question"],
            "plan": planned,
        }
    )["plan"]

    act_steps = [step for step in parsed if step.get("step") == "act"]
    assert len(act_steps) == 1
    assert act_steps[0]["tool"] == expected_tool
    assert act_steps[0]["args"] == expected_args
    assert all(step.get("step") != "retrieve" for step in parsed)
