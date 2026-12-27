"""端到端评测 runner 的离线单元测试。

全部使用假图与假图工厂，不访问真实 LLM、数据库或检索服务。覆盖：

1. 金标集读取与最小校验；
2. 题目子集过滤与顺序保持；
3. 单题执行结果的字段提取、默认兜底与异常捕获；
4. 批量执行的图实例隔离、进度回调与汇总统计；
5. 版本化结果路径生成、不覆盖写入与中文保留；
6. 命令行参数解析，以及用假工厂跑通命令行入口。
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

import app.eval.e2e.runner as runner
from app.eval.e2e.runner import (
    DEFAULT_GOLD_SET_LABEL,
    GOLD_SET_PATH,
    get_next_results_path,
    load_gold_set,
    main,
    parse_args,
    run_case,
    run_eval,
    select_cases,
    summarize_results,
    write_results,
)


FULL_STATE: dict[str, Any] = {
    "intent": "fact",
    "answer": "中国神华 2025 年营业收入为 2,949.16 亿元。",
    "citations": [
        {
            "doc_id": "1225064293",
            "page": 9,
            "company_name": "中国神华",
            "report_year": 2025,
        }
    ],
    "verify_passed": True,
    "verify_errors": [],
    "retry_count": 1,
    "notices": ["检索结果有限"],
    "usage": {
        "prompt_tokens": 100,
        "completion_tokens": 20,
        "total_tokens": 120,
    },
}


class FakeGraph:
    """假图：记录 invoke 入参并返回预置状态或抛出预置异常。"""

    def __init__(
        self,
        *,
        state: dict[str, Any] | None = None,
        error: Exception | None = None,
    ) -> None:
        self.state = state if state is not None else {}
        self.error = error
        self.calls: list[tuple[dict[str, Any], dict[str, Any]]] = []

    def invoke(
        self,
        payload: dict[str, Any],
        config: dict[str, Any],
    ) -> dict[str, Any]:
        """记录入参后返回状态或抛出异常。"""
        self.calls.append((payload, config))
        if self.error is not None:
            raise self.error
        return self.state


class FakeFactory:
    """按创建顺序返回预置假图的图工厂。

    每个元素可以是状态字典（图执行成功并返回该状态）或 Exception 实例
    （图执行时抛出该异常）；超出预置数量的调用返回空状态。
    """

    def __init__(self, responses: list[dict[str, Any] | Exception]) -> None:
        self.responses = list(responses)
        self.graphs: list[FakeGraph] = []

    def __call__(self) -> FakeGraph:
        """创建并记录一个新的假图实例。"""
        index = len(self.graphs)
        if index < len(self.responses):
            response = self.responses[index]
        else:
            response = {}

        if isinstance(response, Exception):
            graph = FakeGraph(error=response)
        else:
            graph = FakeGraph(state=response)
        self.graphs.append(graph)
        return graph


def make_case(
    case_id: str = "e01",
    *,
    question: str = "中国神华 2025 年营业收入是多少？",
    category: str | None = "公告",
) -> dict[str, Any]:
    """构造一条最小金标题目。"""
    case: dict[str, Any] = {"id": case_id, "question": question}
    if category is not None:
        case["category"] = category
    return case


def write_gold_set(path: Path, cases: list[Any]) -> Path:
    """把题目列表写入临时金标集文件并返回路径。"""
    path.write_text(json.dumps(cases, ensure_ascii=False), encoding="utf-8")
    return path


# ---------------------------------------------------------------------------
# load_gold_set
# ---------------------------------------------------------------------------


def test_load_gold_set_reads_default_40_cases() -> None:
    """默认金标集可读取，包含 40 条且首条为 e01、末条为 e40。"""
    cases = load_gold_set()

    assert len(cases) == 40
    assert cases[0]["id"] == "e01"
    assert cases[-1]["id"] == "e40"
    assert all(isinstance(case["question"], str) and case["question"] for case in cases)


@pytest.mark.parametrize(
    ("payload", "message"),
    [
        ({"id": "e01"}, "顶层必须是 JSON 列表"),
        (["not-a-dict"], "必须是对象"),
        ([{"question": "缺少 id"}], "缺少非空字符串 id"),
        ([{"id": "  ", "question": "空白 id"}], "缺少非空字符串 id"),
        ([{"id": "e01", "question": ""}], "缺少非空字符串 question"),
        (
            [
                {"id": "e01", "question": "第一题"},
                {"id": "e01", "question": "重复题"},
            ],
            "id 重复",
        ),
    ],
)
def test_load_gold_set_rejects_invalid_payload(
    tmp_path: Path,
    payload: object,
    message: str,
) -> None:
    """非法金标集结构抛出带原因的 ValueError。"""
    path = tmp_path / "gold_set.json"
    path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")

    with pytest.raises(ValueError, match=message):
        load_gold_set(path)


# ---------------------------------------------------------------------------
# select_cases
# ---------------------------------------------------------------------------


def test_select_cases_returns_copy_without_filter() -> None:
    """ids 为 None 时返回全部题目的新列表，不共享原列表。"""
    cases = [make_case("e01"), make_case("e02")]

    selected = select_cases(cases, None)

    assert selected == cases
    assert selected is not cases


def test_select_cases_filters_in_gold_order_and_deduplicates() -> None:
    """按金标集顺序过滤，忽略 ids 书写顺序与重复编号。"""
    cases = [make_case("e01"), make_case("e02"), make_case("e03")]

    selected = select_cases(cases, " e03, e01 ,e03 ")

    assert [case["id"] for case in selected] == ["e01", "e03"]


@pytest.mark.parametrize("ids", ["", "   ", ",,", " , "])
def test_select_cases_rejects_blank_ids(ids: str) -> None:
    """空字符串或只有逗号/空白的过滤条件抛出 ValueError。"""
    with pytest.raises(ValueError, match="至少需要包含一个题目编号"):
        select_cases([make_case("e01")], ids)


def test_select_cases_rejects_unknown_ids() -> None:
    """包含未知题目编号时抛出 ValueError 并列出未知编号。"""
    with pytest.raises(ValueError, match="e99"):
        select_cases([make_case("e01")], "e01,e99,e99,e98")


def test_select_cases_rejects_non_string_ids() -> None:
    """ids 既不是字符串也不是 None 时抛出 ValueError。"""
    with pytest.raises(ValueError, match="逗号分隔字符串或 None"):
        select_cases([make_case("e01")], 123)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# run_case
# ---------------------------------------------------------------------------


def test_run_case_extracts_all_fields_and_invokes_isolated_thread() -> None:
    """成功路径完整提取字段，并用 e2e-{id} 作为 thread_id 执行单轮。"""
    factory = FakeFactory([FULL_STATE])
    case = make_case("e01", question="中国神华 2025 年营业收入是多少？")

    record = run_case(case, graph_factory=factory)

    assert len(factory.graphs) == 1
    graph = factory.graphs[0]
    assert graph.calls == [
        (
            {"question": "中国神华 2025 年营业收入是多少？"},
            {"configurable": {"thread_id": "e2e-e01"}},
        )
    ]
    assert record["id"] == "e01"
    assert record["category"] == "公告"
    assert record["question"] == "中国神华 2025 年营业收入是多少？"
    assert record["status"] == "ok"
    assert record["error"] is None
    assert record["intent"] == "fact"
    assert record["answer"] == FULL_STATE["answer"]
    assert record["citations"] == FULL_STATE["citations"]
    assert record["verify_passed"] is True
    assert record["verify_errors"] == []
    assert record["retry_count"] == 1
    assert record["notices"] == ["检索结果有限"]
    assert record["usage"] == FULL_STATE["usage"]
    assert isinstance(record["elapsed_ms"], float)
    assert record["elapsed_ms"] >= 0.0

    # citations 与 usage 是浅拷贝，结果记录不会反向修改图返回的状态对象。
    record["citations"][0]["page"] = 999
    record["usage"]["prompt_tokens"] = 999
    assert FULL_STATE["citations"][0]["page"] == 9
    assert FULL_STATE["usage"]["prompt_tokens"] == 100


def test_run_case_safely_defaults_missing_and_invalid_fields() -> None:
    """状态缺字段或字段类型异常时使用安全默认值，不抛异常。"""
    state = {
        "intent": None,
        "answer": 123,
        "citations": ["bad", {"doc_id": "doc-1", "page": 1}],
        "verify_passed": "yes",
        "verify_errors": "not-a-list",
        "retry_count": True,
        "notices": [None, "提示"],
        "usage": "not-a-dict",
    }
    factory = FakeFactory([state])
    case = make_case("e02", category=None)

    record = run_case(case, graph_factory=factory)

    assert record["status"] == "ok"
    assert record["category"] == ""
    assert record["intent"] == ""
    assert record["answer"] == ""
    assert record["citations"] == [{"doc_id": "doc-1", "page": 1}]
    assert record["verify_passed"] is True
    assert record["verify_errors"] == []
    assert record["retry_count"] == 0
    assert record["notices"] == ["提示"]
    assert record["usage"] == {}


def test_run_case_captures_graph_exception_without_raising() -> None:
    """图执行异常被记录为 status=error，不向上抛出。"""
    factory = FakeFactory([RuntimeError("boom")])

    record = run_case(make_case("e01"), graph_factory=factory)

    assert record["status"] == "error"
    assert record["error"] == "RuntimeError: boom"
    assert record["intent"] == ""
    assert record["answer"] == ""
    assert record["citations"] == []
    assert record["verify_passed"] is False
    assert record["verify_errors"] == []
    assert record["retry_count"] == 0
    assert record["notices"] == []
    assert record["usage"] == {}
    assert isinstance(record["elapsed_ms"], float)
    assert record["elapsed_ms"] >= 0.0


def test_run_case_rejects_invalid_case() -> None:
    """题目不是字典或缺少 id/question 时抛出 ValueError。"""
    with pytest.raises(ValueError, match="必须是字典"):
        run_case("not-a-case")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="缺少非空字符串 id"):
        run_case({"question": "缺少 id"})
    with pytest.raises(ValueError, match="缺少非空字符串 question"):
        run_case({"id": "e01", "question": ""})


class SequentialFakeGraph:
    """按调用顺序返回不同状态的多轮假图，并记录每次 invoke。"""

    def __init__(self, responses: list[dict[str, Any] | Exception]) -> None:
        self.responses = list(responses)
        self.calls: list[tuple[dict[str, Any], dict[str, Any]]] = []

    def invoke(
        self,
        payload: dict[str, Any],
        config: dict[str, Any],
    ) -> dict[str, Any]:
        """记录入参并返回下一次预置状态或抛出异常。"""
        self.calls.append((payload, config))
        index = len(self.calls) - 1
        response = self.responses[index]
        if isinstance(response, Exception):
            raise response
        return response


def test_run_case_multi_turn_reuses_graph_and_thread_and_records_turns() -> None:
    """多轮题只建一个图、同一 thread 顺序 invoke，记录每轮与最终结果。"""
    first_state = {
        "intent": "analyze",
        "answer": "第一轮答案：2025 年 ROE 10.32%，毛利率 35.08%。",
        "citations": [{"doc_id": "doc-1", "page": 9}],
        "verify_passed": True,
        "verify_errors": [],
        "retry_count": 1,
        "notices": [],
        "usage": {"prompt_tokens": 100, "completion_tokens": 20, "total_tokens": 120},
    }
    second_state = {
        "intent": "analyze",
        "answer": "第二轮答案：2020-2025 年 ROE 分别为 10.87%、13.30%、17.68%、14.61%、13.30%、10.32%。",
        "citations": [{"doc_id": "doc-2", "page": 12}],
        "verify_passed": True,
        "verify_errors": [],
        "retry_count": 2,
        "notices": ["提示A"],
        "usage": {"prompt_tokens": 260, "completion_tokens": 60, "total_tokens": 320},
    }
    graph = SequentialFakeGraph([first_state, second_state])
    factory_calls: list[int] = []

    def factory() -> SequentialFakeGraph:
        factory_calls.append(1)
        return graph

    case = make_case("e39", category="诊股")
    case["follow_up_questions"] = ["那它 2020-2025 年的 ROE 趋势呢？"]

    record = run_case(case, graph_factory=factory)

    assert len(factory_calls) == 1
    assert [call[0]["question"] for call in graph.calls] == [
        case["question"],
        "那它 2020-2025 年的 ROE 趋势呢？",
    ]
    assert all(
        call[1] == {"configurable": {"thread_id": "e2e-e39"}}
        for call in graph.calls
    )
    assert record["status"] == "ok"
    assert record["turn_count"] == 2
    assert record["answer"] == second_state["answer"]
    assert record["citations"] == second_state["citations"]
    assert record["usage"] == second_state["usage"]
    assert record["retry_count"] == 3
    assert record["notices"] == ["提示A"]
    assert [turn["turn"] for turn in record["turns"]] == [1, 2]
    assert record["turns"][0]["answer"] == first_state["answer"]
    assert record["turns"][0]["usage"] == first_state["usage"]
    assert record["turns"][1]["answer"] == second_state["answer"]
    assert record["turns"][1]["usage"] == second_state["usage"]
    assert all(turn["status"] == "ok" for turn in record["turns"])


def test_run_case_multi_turn_error_records_failed_turn_without_raising() -> None:
    """多轮中间某轮异常时记录该轮错误并返回整体 error，不向上抛出。"""
    graph = SequentialFakeGraph(
        [{**FULL_STATE, "answer": "第一轮答案"}, RuntimeError("second boom")]
    )
    case = make_case("e40", category="对比")
    case["follow_up_questions"] = ["那毛利率呢？"]

    record = run_case(case, graph_factory=lambda: graph)

    assert record["status"] == "error"
    assert record["error"] == "RuntimeError: second boom"
    assert record["turn_count"] == 2
    assert record["answer"] == ""
    assert len(record["turns"]) == 2
    assert record["turns"][0]["status"] == "ok"
    assert record["turns"][0]["answer"] == "第一轮答案"
    assert record["turns"][1]["status"] == "error"
    assert record["turns"][1]["error"] == "RuntimeError: second boom"
    assert record["usage"] == FULL_STATE["usage"]


def test_run_case_multi_turn_accepts_turns_alias_and_rejects_invalid() -> None:
    """turns 作为完整轮次别名可用；非法 follow_up_questions/turns 抛 ValueError。"""
    graph = SequentialFakeGraph([FULL_STATE, {**FULL_STATE, "answer": "第二轮"}])
    case = make_case("e41")
    case["turns"] = [case["question"], "第二轮问题"]

    record = run_case(case, graph_factory=lambda: graph)

    assert record["status"] == "ok"
    assert record["turn_count"] == 2
    assert [call[0]["question"] for call in graph.calls] == [
        case["question"],
        "第二轮问题",
    ]

    bad_follow = make_case("e42")
    bad_follow["follow_up_questions"] = ["", "有效"]
    with pytest.raises(ValueError, match="follow_up_questions"):
        run_case(bad_follow, graph_factory=FakeFactory([FULL_STATE]))

    bad_turns = make_case("e43")
    bad_turns["turns"] = ["问题", "第二轮"]
    with pytest.raises(ValueError, match="首项必须与 question 一致"):
        run_case(bad_turns, graph_factory=FakeFactory([FULL_STATE]))


# ---------------------------------------------------------------------------
# summarize_results
# ---------------------------------------------------------------------------


def test_summarize_results_empty_list() -> None:
    """空列表返回各项为 0 的完整统计结构。"""
    assert summarize_results([]) == {
        "total": 0,
        "succeeded": 0,
        "failed": 0,
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "total_tokens": 0,
        "total_elapsed_ms": 0.0,
    }


def test_summarize_results_handles_token_fallback_and_invalid_values() -> None:
    """total_tokens 缺失时用 prompt+completion 兜底，非法值按 0 处理。"""
    results = [
        {
            "status": "ok",
            "usage": {
                "prompt_tokens": 10,
                "completion_tokens": 5,
                "total_tokens": 30,
            },
            "elapsed_ms": 100.1234,
        },
        {
            "status": "ok",
            "usage": {"prompt_tokens": 4, "completion_tokens": 6},
            "elapsed_ms": 50.2,
        },
        {
            "status": "error",
            "usage": {
                "prompt_tokens": True,
                "completion_tokens": -3,
                "total_tokens": "100",
            },
            "elapsed_ms": "bad",
        },
        {
            "status": "ok",
            "usage": "not-a-dict",
            "elapsed_ms": -5,
        },
    ]

    summary = summarize_results(results)

    assert summary == {
        "total": 4,
        "succeeded": 3,
        "failed": 1,
        "prompt_tokens": 14,
        "completion_tokens": 11,
        "total_tokens": 40,
        "total_elapsed_ms": 150.323,
    }


def test_summarize_results_rejects_non_list() -> None:
    """results 不是列表时抛出 ValueError。"""
    with pytest.raises(ValueError, match="results 必须是列表"):
        summarize_results({"status": "ok"})  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# run_eval
# ---------------------------------------------------------------------------


def test_run_eval_isolates_cases_and_continues_after_failure() -> None:
    """每题独立建图与线程，单题失败不中断，汇总与进度回调正确。"""
    cases = [make_case("e01"), make_case("e02"), make_case("e03")]
    factory = FakeFactory(
        [
            FULL_STATE,
            RuntimeError("bad"),
            {
                "intent": "analyze",
                "answer": "第三题答案",
                "citations": [],
                "verify_passed": False,
                "verify_errors": ["数字未通过"],
                "retry_count": 2,
                "notices": [],
                "usage": {"prompt_tokens": 50, "completion_tokens": 10},
            },
        ]
    )
    progress_ids: list[str] = []

    result = run_eval(cases, graph_factory=factory, progress=lambda r: progress_ids.append(r["id"]))

    assert result["gold_set"] == DEFAULT_GOLD_SET_LABEL
    assert isinstance(result["created_at"], str) and result["created_at"]

    assert len(factory.graphs) == 3
    assert len({id(graph) for graph in factory.graphs}) == 3
    thread_ids = [graph.calls[0][1]["configurable"]["thread_id"] for graph in factory.graphs]
    assert thread_ids == ["e2e-e01", "e2e-e02", "e2e-e03"]
    assert all(len(graph.calls) == 1 for graph in factory.graphs)

    records = result["results"]
    assert [record["id"] for record in records] == ["e01", "e02", "e03"]
    assert [record["status"] for record in records] == ["ok", "error", "ok"]
    assert records[1]["error"] == "RuntimeError: bad"
    assert records[2]["verify_passed"] is False
    assert records[2]["verify_errors"] == ["数字未通过"]
    assert records[2]["retry_count"] == 2
    assert progress_ids == ["e01", "e02", "e03"]

    summary = result["summary"]
    assert summary["total"] == 3
    assert summary["succeeded"] == 2
    assert summary["failed"] == 1
    assert summary["prompt_tokens"] == 150
    assert summary["completion_tokens"] == 30
    assert summary["total_tokens"] == 180
    expected_elapsed = round(sum(r["elapsed_ms"] for r in records), 3)
    assert summary["total_elapsed_ms"] == expected_elapsed


def test_run_eval_rejects_non_list_gold_set() -> None:
    """gold_set 不是列表时抛出 ValueError。"""
    with pytest.raises(ValueError, match="gold_set 必须是列表"):
        run_eval({"id": "e01"})  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# get_next_results_path / write_results
# ---------------------------------------------------------------------------


def test_get_next_results_path_increments_version(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """扫描已有版本号取最大值加 1，不创建目录。"""
    results_dir = tmp_path / "results"
    monkeypatch.setattr(runner, "RESULTS_DIR", results_dir)

    first_path = get_next_results_path()
    assert first_path == results_dir / "e2e_results_v1.json"
    assert not results_dir.exists()

    results_dir.mkdir()
    (results_dir / "e2e_results_v1.json").write_text("{}", encoding="utf-8")
    (results_dir / "e2e_results_v2.json").write_text("{}", encoding="utf-8")
    (results_dir / "e2e_results_v10.txt").write_text("ignore", encoding="utf-8")
    (results_dir / "notes.json").write_text("ignore", encoding="utf-8")

    assert get_next_results_path() == results_dir / "e2e_results_v3.json"

    (results_dir / "e2e_results_v3.json").write_text("{}", encoding="utf-8")
    assert get_next_results_path() == results_dir / "e2e_results_v4.json"


def test_write_results_uses_default_versioned_path_and_preserves_chinese(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """默认路径版本化写入，中文不转义，JSON 可回读且不覆盖旧文件。"""
    results_dir = tmp_path / "results"
    monkeypatch.setattr(runner, "RESULTS_DIR", results_dir)
    eval_result = {
        "gold_set": "app/eval/e2e/gold_set.json",
        "created_at": "2026-12-25T00:00:00+00:00",
        "summary": summarize_results([]),
        "results": [{"id": "e01", "question": "中国神华 2025 年营业收入是多少？"}],
    }

    first_path = write_results(eval_result)

    assert first_path == results_dir / "e2e_results_v1.json"
    text = first_path.read_text(encoding="utf-8")
    assert "中国神华" in text
    assert "\\u4e2d" not in text
    assert text.endswith("\n")
    assert json.loads(text) == eval_result

    second_path = write_results(eval_result)
    assert second_path == results_dir / "e2e_results_v2.json"


def test_write_results_rejects_existing_explicit_path(tmp_path: Path) -> None:
    """显式指定的结果路径已存在时拒绝覆盖，原文件保持不变。"""
    target = tmp_path / "existing.json"
    target.write_text("keep", encoding="utf-8")

    with pytest.raises(FileExistsError, match="拒绝覆盖"):
        write_results({"results": []}, target)

    assert target.read_text(encoding="utf-8") == "keep"


def test_write_results_creates_parent_directories_for_explicit_path(
    tmp_path: Path,
) -> None:
    """显式路径的父目录不存在时自动创建并写入。"""
    target = tmp_path / "nested" / "dir" / "result.json"
    eval_result = {"results": []}

    saved_path = write_results(eval_result, target)

    assert saved_path == target
    assert json.loads(target.read_text(encoding="utf-8")) == eval_result


def test_write_results_rejects_non_dict() -> None:
    """eval_result 不是字典时抛出 ValueError。"""
    with pytest.raises(ValueError, match="eval_result 必须是字典"):
        write_results([], None)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# parse_args / main
# ---------------------------------------------------------------------------


def test_parse_args_defaults_to_none() -> None:
    """默认不传参数时三个可选参数均为 None。"""
    args = parse_args([])

    assert args.gold_set is None
    assert args.ids is None
    assert args.output is None


def test_parse_args_reads_custom_options() -> None:
    """解析 --gold-set / --ids / --output 三个可选参数。"""
    args = parse_args(
        [
            "--gold-set",
            "custom.json",
            "--ids",
            "e01,e03",
            "--output",
            "out/results.json",
        ]
    )

    assert args.gold_set == "custom.json"
    assert args.ids == "e01,e03"
    assert args.output == "out/results.json"


def test_main_runs_subset_writes_output_and_prints_summary(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """命令行入口用假工厂跑子集：写结果文件、打印进度与汇总、返回 0。"""
    gold_path = write_gold_set(
        tmp_path / "gold_set.json",
        [make_case("e01"), make_case("e02"), make_case("e03")],
    )
    output_path = tmp_path / "out" / "e2e.json"
    factory = FakeFactory(
        [
            {
                **FULL_STATE,
                "intent": "fact",
                "answer": "e01 的答案",
                "citations": [{"doc_id": "doc-1", "page": 1}],
            },
            {
                **FULL_STATE,
                "intent": "analyze",
                "answer": "e03 的答案",
                "citations": [],
                "verify_passed": False,
                "verify_errors": ["引用缺失"],
                "retry_count": 2,
            },
        ]
    )

    exit_code = main(
        [
            "--gold-set",
            str(gold_path),
            "--ids",
            "e03,e01",
            "--output",
            str(output_path),
        ],
        graph_factory=factory,
    )

    assert exit_code == 0
    assert output_path.exists()
    payload = json.loads(output_path.read_text(encoding="utf-8"))
    assert payload["gold_set"] == str(gold_path)
    assert payload["summary"]["total"] == 2
    assert payload["summary"]["succeeded"] == 2
    assert payload["summary"]["failed"] == 0
    assert payload["summary"]["total_tokens"] == 240
    assert [result["id"] for result in payload["results"]] == ["e01", "e03"]
    assert [result["intent"] for result in payload["results"]] == ["fact", "analyze"]
    assert len(factory.graphs) == 2

    captured = capsys.readouterr().out
    assert "[e01] ok intent=fact" in captured
    assert "[e03] ok intent=analyze" in captured
    assert "citations=0" in captured
    assert "verify=False" in captured
    assert "评测完成：2 题，成功 2，失败 0" in captured
    assert "总 token 240" in captured
    assert f"结果已写入：{output_path}" in captured


def test_main_returns_non_zero_when_any_case_errors(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """存在执行失败题时仍写结果文件，但返回退出码 1。"""
    gold_path = write_gold_set(tmp_path / "gold_set.json", [make_case("e01")])
    output_path = tmp_path / "out.json"
    factory = FakeFactory([RuntimeError("boom")])

    exit_code = main(
        ["--gold-set", str(gold_path), "--output", str(output_path)],
        graph_factory=factory,
    )

    assert exit_code == 1
    payload = json.loads(output_path.read_text(encoding="utf-8"))
    assert payload["summary"]["failed"] == 1
    assert payload["results"][0]["status"] == "error"
    assert payload["results"][0]["error"] == "RuntimeError: boom"

    captured = capsys.readouterr().out
    assert "[e01] error" in captured
    assert "error=RuntimeError: boom" in captured
    assert "评测完成：1 题，成功 0，失败 1" in captured


def test_main_checks_explicit_output_before_running_cases(
    tmp_path: Path,
) -> None:
    """显式输出文件已存在时在调用图工厂之前失败，不消耗 LLM。"""
    gold_path = write_gold_set(tmp_path / "gold_set.json", [make_case("e01")])
    existing_output = tmp_path / "existing.json"
    existing_output.write_text("keep", encoding="utf-8")
    factory = FakeFactory([FULL_STATE])

    with pytest.raises(FileExistsError, match="拒绝覆盖"):
        main(
            [
                "--gold-set",
                str(gold_path),
                "--output",
                str(existing_output),
            ],
            graph_factory=factory,
        )

    assert factory.graphs == []
    assert existing_output.read_text(encoding="utf-8") == "keep"


def test_main_default_output_uses_next_versioned_path(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """不传 --output 时默认写入 RESULTS_DIR 下下一个版本文件。"""
    results_dir = tmp_path / "results"
    results_dir.mkdir()
    (results_dir / "e2e_results_v1.json").write_text("{}", encoding="utf-8")
    monkeypatch.setattr(runner, "RESULTS_DIR", results_dir)

    gold_path = write_gold_set(tmp_path / "gold_set.json", [make_case("e01")])
    factory = FakeFactory([FULL_STATE])

    exit_code = main(
        ["--gold-set", str(gold_path)],
        graph_factory=factory,
    )

    assert exit_code == 0
    saved_path = results_dir / "e2e_results_v2.json"
    assert saved_path.exists()
    payload = json.loads(saved_path.read_text(encoding="utf-8"))
    assert payload["summary"]["succeeded"] == 1
    assert f"结果已写入：{saved_path}" in capsys.readouterr().out


def test_main_with_real_gold_set_path_records_default_label(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """参数等价于默认金标集路径时，元数据记录标准展示路径。"""
    results_dir = tmp_path / "results"
    monkeypatch.setattr(runner, "RESULTS_DIR", results_dir)
    factory = FakeFactory([FULL_STATE])
    output_path = tmp_path / "result.json"

    exit_code = main(
        [
            "--gold-set",
            str(GOLD_SET_PATH),
            "--ids",
            "e01",
            "--output",
            str(output_path),
        ],
        graph_factory=factory,
    )

    assert exit_code == 0
    payload = json.loads(output_path.read_text(encoding="utf-8"))
    assert payload["gold_set"] == DEFAULT_GOLD_SET_LABEL
    assert len(factory.graphs) == 1
