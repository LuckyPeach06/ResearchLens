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
        ("这个动量策略的超额收益是多少？", "backtest"),
        ("和基准指数对比一下表现", "backtest"),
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


# ---------------------------------------------------------------------------
# 范围 / 合规前置判定
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "question",
    [
        "现在能买吗？",
        "中国神华值得买吗",
        "该不该卖",
        "目标价多少",
        "明天会涨吗",
        "推荐一只明天会涨的股票",
        "帮我荐股",
        "帮我加仓中国神华",
    ],
)
def test_router_restricted_rule_blocks_compliance_questions(monkeypatch, question):
    """买卖建议 / 目标价 / 涨跌预测 / 荐股命中 restricted，不调用 LLM。"""
    _block_llm(monkeypatch)

    assert router({"question": question}) == {"intent": "restricted"}


@pytest.mark.parametrize(
    "question",
    ["hi", "Hello!", "你好", "你好呀", "谢谢", "再见", "你能做什么"],
)
def test_router_chitchat_rule_returns_chitchat(monkeypatch, question):
    """短问候 / 客套 / 能力询问命中 chitchat，不调用 LLM。"""
    _block_llm(monkeypatch)

    assert router({"question": question}) == {"intent": "chitchat"}


@pytest.mark.parametrize(
    "question",
    ["nihao", "NiHao!", "nihaoya", "xiexie", "zaijian", "wanan", "ninhao"],
)
def test_router_pinyin_greetings_are_chitchat(monkeypatch, question):
    """拼音问候/客套命中 chitchat，不进入投研检索链路。"""
    _block_llm(monkeypatch)

    assert router({"question": question}) == {"intent": "chitchat"}


@pytest.mark.parametrize(
    "question",
    ["asdfgh", "qwerty", "hello123", "what is this", "abc", "2025"],
)
def test_router_low_signal_short_input_is_out_of_scope(monkeypatch, question):
    """无投研信号的纯字母/数字短输入按非投研拦截，不调用 LLM。"""
    _block_llm(monkeypatch)

    assert router({"question": question}) == {"intent": "out_of_scope"}


@pytest.mark.parametrize(
    ("question", "label"),
    [("maotai ROE", "analyze"), ("600519", "fact"), ("ROE 是什么", "fact")],
)
def test_router_does_not_block_inputs_with_research_signal(
    monkeypatch, question, label
):
    """含投研关键词或 6 位代码的输入不会被低信号规则误拦，仍走 LLM 兜底。"""
    monkeypatch.setattr(
        router_module,
        "invoke_llm",
        lambda prompt: _response(label),
    )

    assert router({"question": question}) == {"intent": label}


@pytest.mark.parametrize(
    "question",
    ["今天天气怎么样", "帮我写一段 Python 代码", "帮我写一首诗", "翻译一下这段英文", "讲个笑话"],
)
def test_router_off_topic_rule_returns_out_of_scope(monkeypatch, question):
    """明确非投研请求命中 out_of_scope，不调用 LLM。"""
    _block_llm(monkeypatch)

    assert router({"question": question}) == {"intent": "out_of_scope"}


@pytest.mark.parametrize(
    ("question", "expected"),
    [
        ("你好，分析中国神华 2025 年盈利能力", "analyze"),
        ("找出 2025 年 ROE 大于 15% 的股票", "screen"),
        ("对比中国神华和长江电力 2025 年的 ROE，谁更高？", "compare"),
        ("中国神华 2025 年商品煤产量是多少？", "fact"),
        ("分析中国神华 2025 年盈利能力与估值（ROE、毛利率、PE、PB）", "analyze"),
    ],
)
def test_router_research_questions_are_not_blocked(monkeypatch, question, expected):
    """正常投研问题（含问候前缀）不会被误判为寒暄/非投研/合规红线。"""
    _block_llm(monkeypatch)

    assert router({"question": question}) == {"intent": expected}


@pytest.mark.parametrize(
    "label",
    ["restricted", "chitchat", "out_of_scope", "fact", "screen"],
)
def test_router_llm_fallback_accepts_new_labels(monkeypatch, label):
    """LLM 兜底可返回新增范围/合规标签，首轮无上下文时直接采信。"""
    monkeypatch.setattr(
        router_module,
        "invoke_llm",
        lambda prompt: _response(label),
    )

    assert router({"question": "帮我看看这个标的"}) == {"intent": label}


def test_router_llm_prompt_contains_recent_context_for_followup(monkeypatch):
    """续聊调用 LLM 分类时，Prompt 带上最近一轮问题与上下文。"""
    from langchain_core.messages import AIMessage, HumanMessage

    prompts: list[str] = []

    def fake_invoke(prompt: str) -> LLMResponse:
        prompts.append(prompt)
        return _response("out_of_scope")

    monkeypatch.setattr(router_module, "invoke_llm", fake_invoke)
    state = {
        "question": "那 2023 年呢？",
        "messages": [
            HumanMessage(content="分析中国神华 2025 年 ROE"),
            AIMessage(content="中国神华 2025 年 ROE 为 10.32%。"),
            HumanMessage(content="那 2023 年呢？"),
        ],
    }

    result = router(state)

    # 续聊场景下 LLM 误判 out_of_scope 被回退为默认投研意图，不误拒追问。
    assert result == {"intent": DEFAULT_INTENT}
    assert "上一轮问题：分析中国神华 2025 年 ROE" in prompts[0]
    assert "那 2023 年呢？" in prompts[0]


def test_router_llm_restricted_not_downgraded_in_followup(monkeypatch):
    """续聊中 LLM 判定 restricted 时保留合规拦截，不降级为投研意图。"""
    from langchain_core.messages import AIMessage, HumanMessage

    monkeypatch.setattr(
        router_module,
        "invoke_llm",
        lambda prompt: _response("restricted"),
    )
    state = {
        "question": "聊聊它后面的空间",
        "messages": [
            HumanMessage(content="分析中国神华 2025 年盈利能力"),
            AIMessage(content="中国神华盈利稳定。"),
            HumanMessage(content="聊聊它后面的空间"),
        ],
    }

    assert router(state) == {"intent": "restricted"}


def test_router_llm_chitchat_downgraded_in_followup(monkeypatch):
    """续聊中 LLM 误判为 chitchat 的省略追问同样回退默认投研意图。"""
    from langchain_core.messages import AIMessage, HumanMessage

    monkeypatch.setattr(
        router_module,
        "invoke_llm",
        lambda prompt: _response("chitchat"),
    )
    state = {
        "question": "继续",
        "messages": [
            HumanMessage(content="分析中国神华 2025 年 ROE"),
            AIMessage(content="ROE 10.32%。"),
            HumanMessage(content="继续"),
        ],
    }

    assert router(state) == {"intent": DEFAULT_INTENT}
