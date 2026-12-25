"""LLM Token / 成本统计测试。

测试目标：
1. 建表：init_schema 创建 logs.llm_usage，reset_schema 保留表与历史行；
2. 费用：单价读取、公式精度、默认 0、非法单价 / token 报错；
3. 记录：无 Trace 会话不写库；Trace 会话内经节点记录归属、token、费用与耗时；
4. 集成：invoke_llm 在 Trace 会话中自动记录实际模型用量，记忆摘要归属
   prepare_turn，非 Trace 调用不落库；
5. 查询聚合：单次请求按节点 / 模型统计、最近 N 条请求的均值成本与均值 token；
6. 命令行：show / summary 输出、空库与未找到返回码、参数解析。

全部使用 tmp_path 创建临时 DuckDB，不读取也不修改主库。
"""

from __future__ import annotations

import logging
from datetime import datetime
from types import SimpleNamespace
from typing import Any

import pytest

import app.agent.memory as memory_module
import app.data.db as db_module
import app.llm as llm_module
import app.observe.trace as trace_module
from app.config import Settings
from app.data.db import connect, init_schema, reset_schema
from app.llm import invoke_llm, reset_llm_cache
from app.observe import usage as usage_module
from app.observe.trace import (
    TraceSession,
    load_trace,
    persist_trace,
    trace_node,
    trace_session,
)
from app.observe.usage import (
    DEFAULT_USAGE_LIMIT,
    ModelPricing,
    calculate_cost,
    get_model_pricing,
    get_trace_usage,
    load_usage_records,
    main as usage_main,
    parse_args as usage_parse_args,
    record_llm_usage,
    summarize_usage,
)


# ---------------------------------------------------------------------------
# 测试辅助与夹具
# ---------------------------------------------------------------------------


def _set_usage_settings(
    monkeypatch: pytest.MonkeyPatch,
    input_price: Any,
    output_price: Any,
) -> None:
    """替换 usage 模块读取的 settings，避免依赖本机 .env 中的单价。"""
    monkeypatch.setattr(
        usage_module,
        "settings",
        SimpleNamespace(
            llm_input_price_per_1m=input_price,
            llm_output_price_per_1m=output_price,
        ),
    )


@pytest.fixture(autouse=True)
def _default_zero_pricing(monkeypatch):
    """测试默认使用 0 单价，保证结果与本机环境变量 / .env 无关。"""
    _set_usage_settings(monkeypatch, 0.0, 0.0)


@pytest.fixture(autouse=True)
def _clear_llm_cache():
    """每个测试前后清空 LLM 客户端缓存，避免测试间相互影响。"""
    reset_llm_cache()
    yield
    reset_llm_cache()


@pytest.fixture
def usage_db_path(tmp_path):
    """创建已初始化全部表（含 logs.llm_usage）的临时 DuckDB 文件。"""
    path = tmp_path / "usage.duckdb"
    conn = connect(path)
    try:
        init_schema(conn)
    finally:
        conn.close()
    return path


def _install_fake_chat(
    monkeypatch: pytest.MonkeyPatch,
    response: Any,
) -> type:
    """安装假 ChatOpenAI 与假 llm settings，返回假类便于断言调用。"""

    class FakeChatOpenAI:
        instances: list = []
        next_response = response

        def __init__(self, **kwargs: Any) -> None:
            self.kwargs = kwargs
            self.calls: list[str] = []
            type(self).instances.append(self)

        def invoke(self, prompt: str) -> Any:
            self.calls.append(prompt)
            return type(self).next_response

    monkeypatch.setattr(llm_module, "ChatOpenAI", FakeChatOpenAI)
    monkeypatch.setattr(
        llm_module,
        "settings",
        SimpleNamespace(
            llm_api_key="test-key-secret",
            llm_base_url="https://example.test/v1",
            llm_model_id="test-model",
        ),
    )
    return FakeChatOpenAI


def _add_usage_trace(
    db_path: Any,
    trace_id: str,
    events: list[dict[str, Any]],
) -> None:
    """写入一条带用量事件的 Trace（直接调用会话 API，便于构造聚合数据）。"""
    with trace_session(
        trace_id=trace_id,
        thread_id="th-agg",
        question=f"问题 {trace_id}",
        db_path=db_path,
    ) as session:
        session.record_result(
            {"intent": "fact", "verify_passed": True, "retry_count": 0}
        )
        for event in events:
            session.add_usage_event(event)


# ---------------------------------------------------------------------------
# 建表与 reset 保留
# ---------------------------------------------------------------------------


def test_init_schema_creates_llm_usage_table(tmp_path):
    """init_schema 创建 logs.llm_usage 及预期字段。"""
    conn = connect(tmp_path / "schema.duckdb")
    try:
        init_schema(conn)
        columns = {
            row[0]
            for row in conn.execute(
                "SELECT column_name "
                "FROM information_schema.columns "
                "WHERE table_schema = 'logs' AND table_name = 'llm_usage'"
            ).fetchall()
        }
    finally:
        conn.close()

    assert {
        "usage_id",
        "trace_id",
        "seq",
        "span_id",
        "node",
        "model",
        "prompt_tokens",
        "completion_tokens",
        "total_tokens",
        "cost",
        "latency_ms",
        "created_at",
    } <= columns


def test_reset_schema_preserves_llm_usage_rows(tmp_path):
    """reset_schema 只重建业务表，logs.llm_usage 的表与行保留。"""
    db_path = tmp_path / "reset.duckdb"
    conn = connect(db_path)
    try:
        init_schema(conn)
    finally:
        conn.close()

    _add_usage_trace(
        db_path,
        "keep-usage",
        [
            {
                "model": "m",
                "prompt_tokens": 10,
                "completion_tokens": 5,
                "total_tokens": 15,
                "cost": 0.0001,
                "latency_ms": 1.0,
            }
        ],
    )

    conn = connect(db_path)
    try:
        reset_schema(conn)
        assert (
            conn.execute("SELECT count(*) FROM logs.llm_usage").fetchone()[0]
            == 1
        )
        assert conn.execute("SELECT count(*) FROM stock").fetchone()[0] == 0
    finally:
        conn.close()


# ---------------------------------------------------------------------------
# 单价与费用计算
# ---------------------------------------------------------------------------


def test_settings_reads_price_from_env(monkeypatch):
    """LLM_INPUT_PRICE_PER_1M / LLM_OUTPUT_PRICE_PER_1M 能映射到 Settings 字段。"""
    monkeypatch.setenv("LLM_INPUT_PRICE_PER_1M", "2.5")
    monkeypatch.setenv("LLM_OUTPUT_PRICE_PER_1M", "8")
    parsed = Settings(_env_file=None)
    assert parsed.llm_input_price_per_1m == 2.5
    assert parsed.llm_output_price_per_1m == 8.0


def test_get_model_pricing_defaults_to_zero():
    """默认单价为 0（未配置单价时 cost 记 0）。"""
    assert get_model_pricing() == ModelPricing(0.0, 0.0)


def test_get_model_pricing_reads_settings(monkeypatch):
    """get_model_pricing 动态读取 settings 中的单价。"""
    _set_usage_settings(monkeypatch, 2.0, 8.0)
    assert get_model_pricing() == ModelPricing(2.0, 8.0)


def test_calculate_cost_formula_and_rounding(monkeypatch):
    """费用按 (prompt*输入单价 + completion*输出单价)/1e6 计算并保留 6 位。"""
    _set_usage_settings(monkeypatch, 2.0, 8.0)
    # (1000 * 2 + 500 * 8) / 1e6 = 0.006
    assert calculate_cost(1000, 500) == pytest.approx(0.006)
    assert calculate_cost(0, 0) == 0.0
    # (1 * 1.234567 + 1 * 2.345678) / 1e6 = 0.000003580245 -> 0.000004
    assert calculate_cost(
        1,
        1,
        pricing=ModelPricing(1.234567, 2.345678),
    ) == pytest.approx(0.000004)


def test_calculate_cost_zero_price(monkeypatch):
    """单价为 0 时费用恒为 0.0，但 token 仍参与计算校验。"""
    _set_usage_settings(monkeypatch, 0.0, 0.0)
    assert calculate_cost(1_000_000, 2_000_000) == 0.0


@pytest.mark.parametrize(
    "bad_value",
    [-1.0, float("nan"), float("inf"), True, "2", None],
)
def test_get_model_pricing_rejects_invalid_prices(monkeypatch, bad_value):
    """单价为负数、非有限、bool 或非数值时抛 ValueError。"""
    _set_usage_settings(monkeypatch, bad_value, 0.0)
    with pytest.raises(ValueError, match="llm_input_price_per_1m"):
        get_model_pricing()


@pytest.mark.parametrize(
    "prompt_tokens,completion_tokens",
    [
        (-1, 0),
        (0, -1),
        (True, 0),
        (0, 1.5),
        ("1", 0),
        (0, None),
    ],
)
def test_calculate_cost_rejects_invalid_tokens(prompt_tokens, completion_tokens):
    """token 数必须是非负整数（拒绝 bool / 浮点 / 字符串 / 负数）。"""
    with pytest.raises(ValueError):
        calculate_cost(
            prompt_tokens,
            completion_tokens,
            pricing=ModelPricing(1.0, 1.0),
        )


def test_calculate_cost_rejects_invalid_pricing():
    """显式传入包含非法单价的 ModelPricing 时抛 ValueError。"""
    with pytest.raises(ValueError, match="input_price_per_1m"):
        calculate_cost(1, 1, pricing=ModelPricing(-1.0, 0.0))
    with pytest.raises(ValueError, match="output_price_per_1m"):
        calculate_cost(1, 1, pricing=ModelPricing(0.0, float("nan")))


# ---------------------------------------------------------------------------
# record_llm_usage
# ---------------------------------------------------------------------------


def test_record_llm_usage_without_session_returns_none(tmp_path, monkeypatch):
    """没有 Trace 会话时不记录、不读单价、也不创建数据库文件。"""
    missing_db = tmp_path / "should_not_exist.duckdb"
    monkeypatch.setattr(db_module, "DEFAULT_DB_PATH", missing_db)

    assert (
        record_llm_usage(
            model="deepseek-flash",
            usage={
                "prompt_tokens": 5,
                "completion_tokens": 2,
                "total_tokens": 7,
            },
            latency_ms=1.0,
        )
        is None
    )
    assert not missing_db.exists()


def test_record_llm_usage_records_events_under_trace_node(
    tmp_path,
    monkeypatch,
):
    """在 trace_node 内记录的用量事件包含节点归属、token、费用与耗时。"""
    _set_usage_settings(monkeypatch, 2.0, 8.0)
    db_path = tmp_path / "usage.duckdb"

    def compose_node(state):
        first = record_llm_usage(
            model="deepseek-flash",
            usage={
                "prompt_tokens": 100,
                "completion_tokens": 50,
                "total_tokens": 150,
            },
            latency_ms=12.3456,
        )
        second = record_llm_usage(
            model="deepseek-flash",
            usage={"prompt_tokens": 20, "completion_tokens": 10},
            latency_ms=5.0,
        )
        skipped = record_llm_usage(
            model="deepseek-flash",
            usage={},
            latency_ms=1.0,
        )
        assert first is not None and second is not None
        assert skipped is None
        return {"answer": "ok"}

    wrapped = trace_node("compose", compose_node)
    with trace_session(
        trace_id="usage-trace-1",
        question="用量归属测试",
        db_path=db_path,
    ):
        wrapped({"question": "用量归属测试"})

    records = load_usage_records("usage-trace-1", db_path=db_path)
    assert len(records) == 2
    first, second = records

    assert first["trace_id"] == "usage-trace-1"
    assert first["seq"] == 1
    assert second["seq"] == 2
    assert first["usage_id"] != second["usage_id"]
    assert first["node"] == "compose"
    assert first["model"] == "deepseek-flash"
    assert first["prompt_tokens"] == 100
    assert first["completion_tokens"] == 50
    assert first["total_tokens"] == 150
    # (100 * 2 + 50 * 8) / 1e6 = 0.0006
    assert first["cost"] == pytest.approx(0.0006)
    assert first["latency_ms"] == pytest.approx(12.346)

    # 上游缺 total_tokens 时用 prompt + completion 兜底
    assert second["total_tokens"] == 30
    # (20 * 2 + 10 * 8) / 1e6 = 0.00012
    assert second["cost"] == pytest.approx(0.00012)

    # 用量行的 span_id 与 trace_span 节点 span 一致
    loaded_trace = load_trace("usage-trace-1", db_path=db_path)
    node_span = loaded_trace["spans"][0]
    assert first["span_id"] == node_span["span_id"]
    assert second["span_id"] == node_span["span_id"]


def test_record_llm_usage_outside_node_has_no_node_attribution(
    tmp_path,
    monkeypatch,
):
    """在 Trace 会话内但不在节点 span 内记录时，node / span_id 为空。"""
    _set_usage_settings(monkeypatch, 2.0, 8.0)
    db_path = tmp_path / "outside_node.duckdb"

    with trace_session(trace_id="usage-outside", db_path=db_path):
        usage_id = record_llm_usage(
            model="deepseek-flash",
            usage={
                "prompt_tokens": 10,
                "completion_tokens": 5,
                "total_tokens": 15,
            },
            latency_ms=1.0,
        )
        assert usage_id is not None

    records = load_usage_records("usage-outside", db_path=db_path)
    assert len(records) == 1
    assert records[0]["node"] is None
    assert records[0]["span_id"] is None


def test_record_llm_usage_invalid_pricing_records_zero_cost(
    tmp_path,
    monkeypatch,
    caplog,
):
    """单价配置非法时写 warning、费用按 0 记录，但 token 仍正常落库。"""
    _set_usage_settings(monkeypatch, -1.0, 0.0)
    db_path = tmp_path / "invalid_price.duckdb"

    with caplog.at_level(logging.WARNING, logger=usage_module.__name__):
        with trace_session(trace_id="usage-invalid-price", db_path=db_path):
            record_llm_usage(
                model="deepseek-flash",
                usage={
                    "prompt_tokens": 10,
                    "completion_tokens": 5,
                    "total_tokens": 15,
                },
                latency_ms=1.0,
            )

    records = load_usage_records("usage-invalid-price", db_path=db_path)
    assert len(records) == 1
    assert records[0]["cost"] == 0.0
    assert records[0]["total_tokens"] == 15
    assert "单价配置非法" in caplog.text


def test_record_llm_usage_swallows_unexpected_errors(monkeypatch, caplog):
    """记录过程抛异常时只写 warning 并返回 None，不向上抛出。"""

    class BrokenSession:
        def add_usage_event(self, event):
            raise RuntimeError("事件追加失败")

    monkeypatch.setattr(usage_module, "get_current_session", lambda: BrokenSession())
    monkeypatch.setattr(
        usage_module,
        "get_current_trace_context",
        lambda: None,
    )

    with caplog.at_level(logging.WARNING, logger=usage_module.__name__):
        result = record_llm_usage(
            model="m",
            usage={
                "prompt_tokens": 1,
                "completion_tokens": 1,
                "total_tokens": 2,
            },
            latency_ms=1.0,
        )

    assert result is None
    assert "LLM 用量记录失败" in caplog.text


def test_record_llm_usage_ignores_usage_with_only_zero_values(tmp_path):
    """三项 token 均为 0 的调用不落行。"""
    db_path = tmp_path / "zero_usage.duckdb"
    with trace_session(trace_id="usage-zero", db_path=db_path):
        assert (
            record_llm_usage(
                model="m",
                usage={
                    "prompt_tokens": 0,
                    "completion_tokens": 0,
                    "total_tokens": 0,
                },
                latency_ms=1.0,
            )
            is None
        )
        assert (
            record_llm_usage(model="m", usage=None, latency_ms=1.0) is None
        )
    assert load_usage_records("usage-zero", db_path=db_path) == []


def test_trace_session_add_usage_event_assigns_ids_and_persists(tmp_path):
    """TraceSession.add_usage_event 自动写入 trace_id、seq 与兜底 usage_id。"""
    db_path = tmp_path / "session_api.duckdb"
    session = TraceSession(trace_id="session-api", db_path=db_path)
    seq1 = session.add_usage_event(
        {
            "model": "m",
            "prompt_tokens": 10,
            "completion_tokens": 5,
            "total_tokens": 15,
            "cost": 0.0001,
        }
    )
    seq2 = session.add_usage_event(
        {
            "usage_id": "fixed-usage-id",
            "model": "m",
            "prompt_tokens": 1,
            "completion_tokens": 1,
            "total_tokens": 2,
            "cost": 0.00001,
        }
    )
    assert seq1 == 1
    assert seq2 == 2

    persist_trace(session)

    records = load_usage_records("session-api", db_path=db_path)
    assert len(records) == 2
    assert records[0]["trace_id"] == "session-api"
    assert records[0]["seq"] == 1
    assert len(records[0]["usage_id"]) == 32
    assert records[1]["usage_id"] == "fixed-usage-id"
    assert records[1]["seq"] == 2


def test_usage_persistence_failure_does_not_break_trace_session(
    monkeypatch,
    tmp_path,
    caplog,
):
    """Trace 持久化失败只记 warning，不影响带用量事件的会话退出。"""
    _set_usage_settings(monkeypatch, 2.0, 8.0)

    def broken_persist(session, *, db_path=None):
        raise RuntimeError("写库失败")

    monkeypatch.setattr(trace_module, "persist_trace", broken_persist)

    with caplog.at_level(logging.WARNING, logger=trace_module.__name__):
        with trace_session(
            trace_id="usage-persist-fail",
            db_path=tmp_path / "broken.duckdb",
        ):
            record_llm_usage(
                model="m",
                usage={
                    "prompt_tokens": 1,
                    "completion_tokens": 1,
                    "total_tokens": 2,
                },
                latency_ms=1.0,
            )

    assert "Trace 持久化失败" in caplog.text


# ---------------------------------------------------------------------------
# invoke_llm / 记忆摘要集成
# ---------------------------------------------------------------------------


def test_invoke_llm_records_usage_inside_trace_session(
    tmp_path,
    monkeypatch,
):
    """在 Trace 会话中调用 invoke_llm 会自动记录实际模型、token、耗时与费用。"""
    _set_usage_settings(monkeypatch, 2.0, 8.0)
    db_path = tmp_path / "llm_hook.duckdb"
    fake_response = SimpleNamespace(
        content="分析结果",
        usage_metadata={
            "input_tokens": 100,
            "output_tokens": 50,
            "total_tokens": 150,
        },
        response_metadata={"model_name": "deepseek-flash-actual"},
    )
    _install_fake_chat(monkeypatch, fake_response)

    def compose_node(state):
        response = invoke_llm("生成答案")
        assert response.content == "分析结果"
        return {"answer": response.content}

    wrapped = trace_node("compose", compose_node)
    with trace_session(
        trace_id="usage-llm-hook",
        question="LLM 调用接入",
        db_path=db_path,
    ):
        wrapped({"question": "LLM 调用接入"})

    records = load_usage_records("usage-llm-hook", db_path=db_path)
    assert len(records) == 1
    record = records[0]
    assert record["trace_id"] == "usage-llm-hook"
    assert record["node"] == "compose"
    assert record["model"] == "deepseek-flash-actual"
    assert record["prompt_tokens"] == 100
    assert record["completion_tokens"] == 50
    assert record["total_tokens"] == 150
    assert record["cost"] == pytest.approx(0.0006)
    assert record["latency_ms"] is not None
    assert record["latency_ms"] >= 0

    loaded_trace = load_trace("usage-llm-hook", db_path=db_path)
    assert record["span_id"] == loaded_trace["spans"][0]["span_id"]


def test_invoke_llm_outside_trace_session_does_not_write_usage(
    tmp_path,
    monkeypatch,
):
    """未开启 Trace 时 invoke_llm 正常返回，但不写用量库、不创建文件。"""
    missing_db = tmp_path / "no_write.duckdb"
    monkeypatch.setattr(db_module, "DEFAULT_DB_PATH", missing_db)
    fake_response = SimpleNamespace(
        content="ok",
        usage_metadata={
            "input_tokens": 10,
            "output_tokens": 5,
            "total_tokens": 15,
        },
        response_metadata={"model_name": "deepseek-flash"},
    )
    _install_fake_chat(monkeypatch, fake_response)

    response = invoke_llm("hello")

    assert response.content == "ok"
    assert response.usage["total_tokens"] == 15
    assert not missing_db.exists()


def test_memory_summary_usage_attributed_to_prepare_turn(
    tmp_path,
    monkeypatch,
):
    """记忆摘要的 LLM 调用用量在 prepare_turn 节点上下文内正确归属。"""
    _set_usage_settings(monkeypatch, 2.0, 8.0)
    db_path = tmp_path / "memory_usage.duckdb"
    fake_response = SimpleNamespace(
        content="压缩后的历史摘要",
        usage_metadata={
            "input_tokens": 40,
            "output_tokens": 10,
            "total_tokens": 50,
        },
        response_metadata={"model_name": "deepseek-flash-actual"},
    )
    _install_fake_chat(monkeypatch, fake_response)

    def prepare_turn_node(state):
        summary = memory_module.summarize_messages_with_llm(
            "已有摘要",
            "更早的对话内容",
        )
        return {"memory_summary": summary}

    wrapped = trace_node("prepare_turn", prepare_turn_node)
    with trace_session(
        trace_id="usage-memory",
        question="记忆摘要归因",
        db_path=db_path,
    ):
        update = wrapped({"question": "记忆摘要归因"})

    assert update["memory_summary"] == "压缩后的历史摘要"
    records = load_usage_records("usage-memory", db_path=db_path)
    assert len(records) == 1
    record = records[0]
    assert record["node"] == "prepare_turn"
    assert record["model"] == "deepseek-flash-actual"
    assert record["prompt_tokens"] == 40
    assert record["completion_tokens"] == 10
    assert record["total_tokens"] == 50
    # (40 * 2 + 10 * 8) / 1e6 = 0.00016
    assert record["cost"] == pytest.approx(0.00016)

    loaded_trace = load_trace("usage-memory", db_path=db_path)
    node_span = loaded_trace["spans"][0]
    assert node_span["name"] == "prepare_turn"
    assert record["span_id"] == node_span["span_id"]


# ---------------------------------------------------------------------------
# 单次请求查询
# ---------------------------------------------------------------------------


def test_get_trace_usage_single_request_aggregates_by_node_and_model(
    usage_db_path,
):
    """单次请求按节点 / 模型聚合 token 与费用，明细按 seq 排序。"""
    _add_usage_trace(
        usage_db_path,
        "agg-1",
        [
            {
                "usage_id": "u1",
                "span_id": "span-1",
                "node": "router",
                "model": "m-a",
                "prompt_tokens": 100,
                "completion_tokens": 20,
                "total_tokens": 120,
                "cost": 0.0004,
                "latency_ms": 10.0,
            },
            {
                "usage_id": "u2",
                "span_id": "span-2",
                "node": "compose",
                "model": "m-a",
                "prompt_tokens": 200,
                "completion_tokens": 80,
                "total_tokens": 280,
                "cost": 0.0010,
                "latency_ms": 20.0,
            },
            {
                "usage_id": "u3",
                "span_id": "span-2",
                "node": "compose",
                "model": "m-b",
                "prompt_tokens": 50,
                "completion_tokens": 10,
                "total_tokens": 60,
                "cost": 0.0003,
                "latency_ms": 5.0,
            },
        ],
    )

    detail = get_trace_usage("agg-1", db_path=usage_db_path)
    assert detail is not None
    assert detail["trace_id"] == "agg-1"
    assert detail["llm_calls"] == 3
    assert detail["prompt_tokens"] == 350
    assert detail["completion_tokens"] == 110
    assert detail["total_tokens"] == 460
    assert detail["cost"] == pytest.approx(0.0017)

    assert [record["usage_id"] for record in detail["records"]] == [
        "u1",
        "u2",
        "u3",
    ]
    assert [record["seq"] for record in detail["records"]] == [1, 2, 3]

    by_node = detail["by_node"]
    assert [item["node"] for item in by_node] == ["compose", "router"]
    assert by_node[0] == {
        "node": "compose",
        "llm_calls": 2,
        "prompt_tokens": 250,
        "completion_tokens": 90,
        "total_tokens": 340,
        "cost": pytest.approx(0.0013),
    }
    assert by_node[1] == {
        "node": "router",
        "llm_calls": 1,
        "prompt_tokens": 100,
        "completion_tokens": 20,
        "total_tokens": 120,
        "cost": pytest.approx(0.0004),
    }

    by_model = detail["by_model"]
    assert [item["model"] for item in by_model] == ["m-a", "m-b"]
    assert by_model[0]["llm_calls"] == 2
    assert by_model[0]["total_tokens"] == 400
    assert by_model[0]["cost"] == pytest.approx(0.0014)
    assert by_model[1]["llm_calls"] == 1
    assert by_model[1]["total_tokens"] == 60
    assert by_model[1]["cost"] == pytest.approx(0.0003)


def test_get_trace_usage_existing_trace_without_usage_returns_zeros(
    usage_db_path,
):
    """请求存在但没有 LLM 用量时返回全 0 汇总，而不是 None。"""
    with trace_session(trace_id="no-usage", db_path=usage_db_path):
        pass

    detail = get_trace_usage("no-usage", db_path=usage_db_path)
    assert detail is not None
    assert detail["trace_id"] == "no-usage"
    assert detail["llm_calls"] == 0
    assert detail["prompt_tokens"] == 0
    assert detail["completion_tokens"] == 0
    assert detail["total_tokens"] == 0
    assert detail["cost"] == 0.0
    assert detail["by_node"] == []
    assert detail["by_model"] == []
    assert detail["records"] == []


def test_get_trace_usage_returns_none_for_missing_trace(usage_db_path):
    """请求与用量都不存在时返回 None。"""
    assert get_trace_usage("not-exist", db_path=usage_db_path) is None


def test_queries_do_not_create_missing_database(tmp_path):
    """数据库文件不存在时查询返回空结果，不创建文件。"""
    missing = tmp_path / "missing.duckdb"
    assert get_trace_usage("x", db_path=missing) is None
    assert load_usage_records("x", db_path=missing) == []
    assert not missing.exists()


def test_queries_on_empty_existing_database_return_empty(tmp_path):
    """数据库文件存在但没有任何表时，查询不报错也不返回数据。"""
    empty_db = tmp_path / "empty.duckdb"
    conn = connect(empty_db)
    conn.close()

    assert get_trace_usage("x", db_path=empty_db) is None
    assert load_usage_records("x", db_path=empty_db) == []


def test_load_and_get_trace_usage_reject_blank_trace_id(tmp_path):
    """trace_id 为空或全是空白时抛 ValueError。"""
    for blank in ("", "   ", None):
        with pytest.raises(ValueError, match="trace_id"):
            load_usage_records(blank, db_path=tmp_path / "x.duckdb")
        with pytest.raises(ValueError, match="trace_id"):
            get_trace_usage(blank, db_path=tmp_path / "x.duckdb")


# ---------------------------------------------------------------------------
# 最近请求汇总
# ---------------------------------------------------------------------------


def _seed_summary_traces(db_path) -> None:
    """写入 4 条请求：sum-1/2/4 有用量，sum-3 无用量。"""
    _add_usage_trace(
        db_path,
        "sum-1",
        [
            {
                "node": "router",
                "model": "m-a",
                "prompt_tokens": 80,
                "completion_tokens": 20,
                "total_tokens": 100,
                "cost": 0.001,
                "latency_ms": 2.0,
            }
        ],
    )
    _add_usage_trace(
        db_path,
        "sum-2",
        [
            {
                "node": "compose",
                "model": "m-a",
                "prompt_tokens": 240,
                "completion_tokens": 60,
                "total_tokens": 300,
                "cost": 0.003,
                "latency_ms": 8.0,
            }
        ],
    )
    # sum-3：只有 run，没有 LLM 用量
    with trace_session(trace_id="sum-3", db_path=db_path):
        pass
    _add_usage_trace(
        db_path,
        "sum-4",
        [
            {
                "node": "compose",
                "model": "m-a",
                "prompt_tokens": 150,
                "completion_tokens": 50,
                "total_tokens": 200,
                "cost": 0.002,
                "latency_ms": 4.0,
            }
        ],
    )


def test_summarize_usage_respects_limit_and_counts_zero_usage_requests(
    usage_db_path,
):
    """最近 N 条请求中无用量请求计入分母；均值成本与均值 token 口径正确。"""
    _seed_summary_traces(usage_db_path)

    # 最近 2 条：sum-4（有用量）+ sum-3（无用量）
    recent_two = summarize_usage(2, db_path=usage_db_path)
    assert recent_two["request_count"] == 2
    assert recent_two["requests_with_usage"] == 1
    assert recent_two["llm_calls"] == 1
    assert recent_two["prompt_tokens"] == 150
    assert recent_two["completion_tokens"] == 50
    assert recent_two["total_tokens"] == 200
    assert recent_two["cost"] == pytest.approx(0.002)
    assert recent_two["average_cost_per_request"] == pytest.approx(0.001)
    assert recent_two["average_cost_per_call"] == pytest.approx(0.002)
    assert recent_two["average_tokens_per_request"] == pytest.approx(100.0)
    assert recent_two["by_node"] == [
        {
            "node": "compose",
            "llm_calls": 1,
            "prompt_tokens": 150,
            "completion_tokens": 50,
            "total_tokens": 200,
            "cost": pytest.approx(0.002),
        }
    ]

    # 最近 4 条：sum-4/3/2/1，3 条有用量
    all_four = summarize_usage(4, db_path=usage_db_path)
    assert all_four["request_count"] == 4
    assert all_four["requests_with_usage"] == 3
    assert all_four["llm_calls"] == 3
    assert all_four["total_tokens"] == 600
    assert all_four["cost"] == pytest.approx(0.006)
    assert all_four["average_cost_per_request"] == pytest.approx(0.0015)
    assert all_four["average_cost_per_call"] == pytest.approx(0.002)
    assert all_four["average_tokens_per_request"] == pytest.approx(150.0)

    by_node = all_four["by_node"]
    assert [item["node"] for item in by_node] == ["compose", "router"]
    assert by_node[0]["llm_calls"] == 2
    assert by_node[0]["total_tokens"] == 500
    assert by_node[0]["cost"] == pytest.approx(0.005)
    assert by_node[1]["llm_calls"] == 1
    assert by_node[1]["total_tokens"] == 100
    assert by_node[1]["cost"] == pytest.approx(0.001)

    by_model = all_four["by_model"]
    assert len(by_model) == 1
    assert by_model[0]["model"] == "m-a"
    assert by_model[0]["llm_calls"] == 3
    assert by_model[0]["cost"] == pytest.approx(0.006)

    # limit 大于请求数时与全部请求一致
    default_summary = summarize_usage(
        DEFAULT_USAGE_LIMIT,
        db_path=usage_db_path,
    )
    assert default_summary["request_count"] == 4
    assert default_summary["cost"] == pytest.approx(0.006)


def test_summarize_usage_empty_database_returns_empty_summary(tmp_path):
    """缺库 / 空库 / 无 trace_run 行时返回空汇总且不创建文件。"""
    missing = tmp_path / "missing.duckdb"
    empty = summarize_usage(db_path=missing)
    assert empty == {
        "request_count": 0,
        "requests_with_usage": 0,
        "llm_calls": 0,
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "total_tokens": 0,
        "cost": 0.0,
        "average_cost_per_request": None,
        "average_cost_per_call": None,
        "average_tokens_per_request": None,
        "by_node": [],
        "by_model": [],
    }
    assert not missing.exists()

    empty_db_path = tmp_path / "empty.duckdb"
    conn = connect(empty_db_path)
    try:
        init_schema(conn)
    finally:
        conn.close()
    assert summarize_usage(db_path=empty_db_path)["request_count"] == 0


def test_summarize_usage_without_llm_usage_table_returns_empty(tmp_path):
    """旧库只有 trace_run 表、没有 llm_usage 表时按无用量数据返回空汇总。"""
    db_path = tmp_path / "old_trace.duckdb"
    conn = connect(db_path)
    try:
        init_schema(conn)
        conn.execute("DROP TABLE logs.llm_usage")
        conn.execute(
            """
            INSERT INTO logs.trace_run (
                trace_id, thread_id, question, status, started_at, finished_at
            )
            VALUES ('old-1', 'th', 'q', 'ok', ?, ?)
            """,
            [
                datetime.now(),
                datetime.now(),
            ],
        )
    finally:
        conn.close()

    summary = summarize_usage(db_path=db_path)
    assert summary["request_count"] == 0
    assert summary["llm_calls"] == 0
    assert summary["average_cost_per_request"] is None


@pytest.mark.parametrize("limit", [0, -1, True, "1", 1.5])
def test_summarize_usage_rejects_invalid_limit(tmp_path, limit):
    """limit 非正整数（含 bool）时抛 ValueError。"""
    with pytest.raises(ValueError, match="limit"):
        summarize_usage(limit, db_path=tmp_path / "invalid.duckdb")


# ---------------------------------------------------------------------------
# 命令行
# ---------------------------------------------------------------------------


def test_cli_show_prints_trace_usage_detail(usage_db_path, capsys):
    """usage show 打印单次请求汇总、按节点/模型拆分与调用明细。"""
    _add_usage_trace(
        usage_db_path,
        "cli-usage-1",
        [
            {
                "node": "compose",
                "model": "deepseek-flash",
                "prompt_tokens": 1000,
                "completion_tokens": 500,
                "total_tokens": 1500,
                "cost": 0.006,
                "latency_ms": 12.5,
            }
        ],
    )

    exit_code = usage_main(
        ["show", "cli-usage-1", "--db", str(usage_db_path)]
    )

    output = capsys.readouterr().out
    assert exit_code == 0
    assert "Trace: cli-usage-1" in output
    assert "LLM 调用: 1 次" in output
    assert "total_tokens: 1500" in output
    assert "费用: 0.006000 元" in output
    assert "按节点：" in output
    assert "compose" in output
    assert "按模型：" in output
    assert "deepseek-flash" in output
    assert "调用明细：" in output
    assert "耗时=12.50ms" in output


def test_cli_summary_prints_aggregated_usage(usage_db_path, capsys):
    """usage summary 打印最近请求的总量、单次平均成本与按节点统计。"""
    _seed_summary_traces(usage_db_path)

    exit_code = usage_main(
        ["summary", "--limit", "4", "--db", str(usage_db_path)]
    )

    output = capsys.readouterr().out
    assert exit_code == 0
    assert "Token/成本汇总（最近 4 次请求）" in output
    assert "请求数: 4" in output
    assert "有用量请求: 3" in output
    assert "LLM 调用: 3" in output
    assert "总 Token: 600" in output
    assert "总成本: 0.006000 元" in output
    assert "单次平均成本: 0.001500 元" in output
    assert "单次平均 Token: 150.00" in output
    assert "LLM 调用平均成本: 0.002000 元" in output
    assert "按节点：" in output
    assert "compose" in output
    assert "router" in output


def test_cli_summary_empty_and_show_missing(tmp_path, capsys):
    """无数据时 summary 返回 0；show 找不到时打印错误并返回 1。"""
    missing = tmp_path / "missing.duckdb"

    assert usage_main(["summary", "--db", str(missing)]) == 0
    assert "暂无 Token 用量记录" in capsys.readouterr().out

    assert usage_main(["show", "nope", "--db", str(missing)]) == 1
    assert "未找到 Trace 用量：nope" in capsys.readouterr().err
    assert not missing.exists()


def test_cli_summary_invalid_limit_returns_2(tmp_path, capsys):
    """summary --limit 非正整数时打印参数错误并返回 2。"""
    exit_code = usage_main(
        ["summary", "--limit", "0", "--db", str(tmp_path / "x.duckdb")]
    )
    assert exit_code == 2
    assert "参数错误" in capsys.readouterr().err


def test_parse_args_defaults_and_subcommands():
    """parse_args 解析 summary / show 子命令与默认参数。"""
    summary_args = usage_parse_args(["summary"])
    assert summary_args.command == "summary"
    assert summary_args.limit == DEFAULT_USAGE_LIMIT
    assert summary_args.db is None

    show_args = usage_parse_args(["show", "abc", "--db", "x.duckdb"])
    assert show_args.command == "show"
    assert show_args.trace_id == "abc"
    assert show_args.db == "x.duckdb"

    with pytest.raises(SystemExit):
        usage_parse_args([])
