"""Router 意图分类节点测试。

所有测试均不访问真实 LLM：规则命中用例通过 monkeypatch 断言不调用模型；
LLM 兜底用例 monkeypatch 模块内的 ``invoke_llm`` 返回 ``LLMResponse``。
"""

from __future__ import annotations

import pytest

import app.agent.nodes.router as router_module
from app.agent.nodes.router import DEFAULT_INTENT, INTENT_LABELS, router
from app.llm import LLMResponse


def _response(content: str, usage: dict | None = None) -> LLMResponse:
    """构造测试用 LLMResponse。"""
    return LLMResponse(
        content=content,
        model="fake-model",
        usage=usage if usage is not None else {},
        latency_ms=1.0,
    )


def _block_llm(monkeypatch: pytest.MonkeyPatch) -> None:
    """让任何 LLM 调用直接失败，用于证明规则分支没有调用模型。"""

    def fail(*args: object, **kwargs: object) -> LLMResponse:
        raise AssertionError("规则命中时不应调用 LLM")

    monkeypatch.setattr(router_module, "invoke_llm", fail)


# ---------------------------------------------------------------------------
# 规则优先路径
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    ("question", "expected"),
    [
        ("中国神华 2025 年营收是多少？", "fact"),
        ("贵州茅台 2024 年 ROE 是多少？", "fact"),
        ("中国神华和陕西煤业毛利率谁高？", "compare"),
        ("分析一下中国神华的盈利能力", "analyze"),
        ("分析中国神华近 5 年 ROE 走势", "analyze"),
        ("近 3 年毛利率变化", "analyze"),
        ("对比近 5 年两家公司盈利能力", "compare"),
        ("找出 ROE 大于 10%、PE 小于 20 的股票", "screen"),
        ("给我看下 ROE 大于 10% 的股票", "screen"),
        ("按动量因子回测一下中国神华", "backtest"),
        ("回测收益对比哪家更好", "backtest"),
    ],
)
def test_router_rule_based_classification_does_not_call_llm(
    monkeypatch,
    question,
    expected,
):
    """明显问题由规则直接分类，返回 LangGraph 增量字典且不调用 LLM。"""
    _block_llm(monkeypatch)

    result = router({"question": question})

    assert result == {"intent": expected}


# ---------------------------------------------------------------------------
# LLM 兜底路径
# ---------------------------------------------------------------------------

def test_router_falls_back_to_llm_and_returns_usage(monkeypatch):
    """规则未命中时调用 LLM，Prompt 包含问题，并回传 usage 增量。"""
    calls: list[str] = []
    usage = {"prompt_tokens": 12, "completion_tokens": 2, "total_tokens": 14}

    def fake_invoke_llm(prompt: str) -> LLMResponse:
        calls.append(prompt)
        return _response("compare", usage)

    monkeypatch.setattr(router_module, "invoke_llm", fake_invoke_llm)

    result = router({"question": "聊聊贵州茅台和五粮液"})

    assert result == {"intent": "compare", "usage": usage}
    assert len(calls) == 1
    assert "聊聊贵州茅台和五粮液" in calls[0]
    assert "fact" in calls[0]
    assert "backtest" in calls[0]


@pytest.mark.parametrize(
    ("content", "expected"),
    [
        ("  FACT \n", "fact"),
        ("`Screen`.", "screen"),
        ("Backtest", "backtest"),
        ("analyze", "analyze"),
    ],
)
def test_router_normalizes_llm_label(monkeypatch, content, expected):
    """LLM 输出的空白、大小写和首尾标点会被规范化。"""
    monkeypatch.setattr(
        router_module,
        "invoke_llm",
        lambda prompt: _response(content),
    )

    result = router({"question": "聊聊贵州茅台"})

    assert result == {"intent": expected}


@pytest.mark.parametrize(
    "content",
    ["", "   ", "unknown", "fact or analyze", "我认为这是事实查询", 123],
)
def test_router_defaults_to_analyze_on_invalid_llm_label(monkeypatch, content):
    """LLM 返回非法标签时回退默认 analyze，不把自由文本写入 intent。"""
    monkeypatch.setattr(
        router_module,
        "invoke_llm",
        lambda prompt: _response(content),
    )

    result = router({"question": "聊聊贵州茅台"})

    assert result == {"intent": DEFAULT_INTENT}
    assert result["intent"] in INTENT_LABELS


def test_router_defaults_to_analyze_when_llm_fails(monkeypatch):
    """LLM 调用异常时记录降级但不让节点抛错，回退默认 analyze。"""

    def fail(prompt: str) -> LLMResponse:
        raise RuntimeError("LLM 调用失败（model=fake）：网络异常")

    monkeypatch.setattr(router_module, "invoke_llm", fail)

    assert router({"question": "聊聊贵州茅台"}) == {
        "intent": DEFAULT_INTENT
    }


@pytest.mark.parametrize(
    "state",
    [
        {},
        {"question": ""},
        {"question": "   "},
        {"question": None},
    ],
    ids=["missing", "empty", "whitespace", "none"],
)
def test_router_defaults_without_llm_when_question_is_empty(
    monkeypatch,
    state,
):
    """问题为空或缺失时直接返回默认 analyze，不调用 LLM。"""
    _block_llm(monkeypatch)

    assert router(state) == {"intent": DEFAULT_INTENT}
