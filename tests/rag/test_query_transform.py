"""查询改写模块测试。

全部使用规则与假 LLM / 假时钟离线运行，不访问网络、Qdrant 或真实模型。
覆盖：

1. 文本规范化与清晰问题 no-op；
2. 上下文公司/年份补全、口语词扩展、相对时间与指代处理；
3. 复合问题拆子查询、子查询上限与不误拆场景；
4. LLM 改写 JSON 解析、防漂移校验、异常回退与 usage 透传；
5. 缓存命中/失效/TTL/LRU、统计与默认缓存清理；
6. 多查询结果合并与去重截断；
7. 查询改写配置项默认值与边界校验。
"""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from app.config import Settings
from app.llm import LLMResponse
from app.rag.query_transform import (
    DEFAULT_CACHE_MAXSIZE,
    DEFAULT_CACHE_TTL_SECONDS,
    DEFAULT_MAX_MERGED_DOCS,
    DEFAULT_MAX_QUERY_CHARS,
    DEFAULT_MAX_QUERIES,
    QueryRewrite,
    QueryRewriteCache,
    clear_query_cache,
    detect_rewrite_rules,
    get_query_cache_stats,
    merge_query_results,
    normalize_query,
    rewrite_query,
)


@pytest.fixture(autouse=True)
def _clear_default_cache():
    """每个用例前后清空进程级默认缓存，避免用例之间相互影响。"""
    clear_query_cache()
    yield
    clear_query_cache()


class _FakeClock:
    """可手动推进的假单调时钟。"""

    def __init__(self, value: float = 100.0) -> None:
        self.value = value

    def __call__(self) -> float:
        return self.value

    def advance(self, seconds: float) -> None:
        self.value += seconds


def _llm_response(content: str, usage: dict | None = None) -> LLMResponse:
    """构造测试用 LLMResponse。"""
    return LLMResponse(
        content=content,
        model="fake-model",
        usage=usage if usage is not None else {},
        latency_ms=1.0,
    )


def _fresh_cache(maxsize: int = 32, ttl_seconds: float = 1800.0) -> QueryRewriteCache:
    """构造独立的测试缓存实例。"""
    return QueryRewriteCache(maxsize=maxsize, ttl_seconds=ttl_seconds)


# ---------------------------------------------------------------------------
# 规范化与 no-op
# ---------------------------------------------------------------------------

def test_normalize_query_collapses_whitespace_and_rejects_invalid():
    """规范化合并连续空白并去掉首尾空白；非法输入抛 ValueError。"""
    assert normalize_query("  中国神华\t2025 年\n营收多少？  ") == (
        "中国神华 2025 年 营收多少？"
    )
    for invalid in ("", "   ", None, 123):
        with pytest.raises(ValueError):
            normalize_query(invalid)  # type: ignore[arg-type]


def test_clear_query_question_is_noop_and_skips_cache():
    """公司全称、年份、单一主题的清晰问题不改写也不进入缓存。"""
    question = "中国神华 2025 年营收多少？"
    cache = _fresh_cache()

    result = rewrite_query(
        "  " + question + "  ",
        code="601088",
        year=2025,
        cache=cache,
    )

    assert result.original == question
    assert result.rewritten == question
    assert result.sub_queries == ()
    assert result.applied_rules == ()
    assert result.used_llm is False
    assert result.cache_hit is False
    assert result.all_queries == (question,)
    assert detect_rewrite_rules(question, code="601088", year=2025) == ()
    assert cache.stats() == {"hits": 0, "misses": 0, "size": 0}


def test_answer_hint_financial_summary_rewrites_without_changing_question():
    """通用营业收入问法追加口径提示，但原问题和子查询结构不变。"""
    question = "中国铝业2021年营业收入是多少？"
    result = rewrite_query(
        question,
        code="601600",
        year=2021,
        cache=_fresh_cache(),
    )

    assert result.original == question
    assert result.rewritten.startswith(question)
    assert "主要会计数据" in result.rewritten
    assert "合并利润表" in result.rewritten
    assert result.applied_rules == ("answer_hint_financial_summary",)
    assert result.sub_queries == ()


def test_answer_hint_financial_summary_skips_product_qualified_question():
    """产品/分部限定问法（如“产品的营业收入”）不触发通用财务口径提示。"""
    question = "贵州茅台 2025 年茅台酒产品的营业收入是多少？"
    result = rewrite_query(
        question,
        code="600519",
        year=2025,
        cache=_fresh_cache(),
    )

    assert result.rewritten == question
    assert result.applied_rules == ()
    assert "主要会计数据" not in result.rewritten
    assert "合并利润表" not in result.rewritten


def test_answer_hint_multi_year_query_does_not_append_year():
    """多年度问题（year=None）只追加口径提示，不误补年份。"""
    result = rewrite_query(
        "长江电力上市以来营业收入是多少？",
        code="600900",
        year=None,
        cache=_fresh_cache(),
    )

    assert "主要会计数据" in result.rewritten
    assert "合并利润表" in result.rewritten
    assert result.applied_rules == ("answer_hint_financial_summary",)
    assert "2025年" not in result.rewritten


def test_answer_hint_business_scope_appends_section_terms():
    """通用主要业务问法补充年报主要业务章节口径，并按上下文补年份。"""
    result = rewrite_query(
        "京东方A主要业务是什么？",
        code="000725",
        year=2025,
        cache=_fresh_cache(),
    )

    assert "报告期内公司从事的主要业务" in result.rewritten
    assert "主营业务" in result.rewritten
    assert result.applied_rules == (
        "answer_hint_business_scope",
        "context_year",
    )
    assert "2025年" in result.rewritten


def test_answer_hints_do_not_trigger_for_specific_questions():
    """已限定口径或使用其他表述的问题不误触发答案页提示。"""
    assert detect_rewrite_rules(
        "宁德时代 2025 年研发投入占营业收入的比例是多少？",
        code="300750",
        year=2025,
    ) == ()
    assert detect_rewrite_rules(
        "中国神华 2025 年营收多少？",
        code="601088",
        year=2025,
    ) == ()
    assert detect_rewrite_rules(
        "中国神华2025年度现金分红预案中每10股派发现金股利多少元？",
        code="601088",
        year=2025,
    ) == ()


def test_answer_hint_only_does_not_call_llm_even_when_enabled():
    """仅命中答案页提示规则的清晰问题不调用 LLM，直接走规则改写。"""
    def should_not_call(prompt: str) -> LLMResponse:
        raise AssertionError("仅命中答案页提示规则时不应调用 LLM")

    result = rewrite_query(
        "中国铝业2021年营业收入是多少？",
        code="601600",
        year=2021,
        use_llm=True,
        cache=_fresh_cache(),
        llm_invoke=should_not_call,
    )

    assert result.used_llm is False
    assert "主要会计数据" in result.rewritten
    assert "合并利润表" in result.rewritten
    assert result.applied_rules == ("answer_hint_financial_summary",)


def test_comparison_and_nested_metric_questions_are_not_split():
    """公司对比与“研发投入占营收”这类嵌套表达不误拆子查询。"""
    assert detect_rewrite_rules(
        "对比中国神华和长江电力 2025 年的 ROE，谁更高？",
        codes=("601088", "600900"),
        year=2025,
    ) == ()
    assert detect_rewrite_rules(
        "宁德时代 2025 年研发投入占营业收入的比例是多少？",
        code="300750",
        year=2025,
    ) == ()
    assert detect_rewrite_rules(
        "中国神华2025年度现金分红预案中每10股派发现金股利多少元？",
        code="601088",
        year=2025,
    ) == ()


# ---------------------------------------------------------------------------
# 规则改写
# ---------------------------------------------------------------------------

def test_context_company_and_year_and_fuzzy_coal_expansion():
    """简称公司 + 口语卖煤问法：补全公司名、年份与煤炭披露术语。"""
    result = rewrite_query(
        "神华去年卖了多少煤？",
        code="601088",
        year=2025,
        cache=_fresh_cache(),
    )

    assert result.rewritten.startswith("中国神华 2025年 ")
    assert "商品煤产量" in result.rewritten
    assert "煤炭销售量" in result.rewritten
    assert result.sub_queries == ()
    assert result.applied_rules == (
        "context_company",
        "relative_time",
        "fuzzy_coal",
        "context_year",
    )
    assert "fuzzy_revenue" not in result.applied_rules


def test_fuzzy_profit_and_business_scope_rules():
    """口语赚钱问法与业务范围问法命中对应扩展词表。"""
    profit = rewrite_query(
        "神华去年赚钱能力怎么样？",
        code="601088",
        year=2025,
        cache=_fresh_cache(),
    )
    assert "中国神华 2025年" in profit.rewritten
    assert "净利润" in profit.rewritten
    assert "加权平均净资产收益率" in profit.rewritten
    assert "fuzzy_profit" in profit.applied_rules

    scope = rewrite_query(
        "茅台是干什么的？",
        code="600519",
        year=2025,
        cache=_fresh_cache(),
    )
    assert scope.rewritten.startswith("贵州茅台 2025年 ")
    assert "主要业务" in scope.rewritten
    assert "主营业务" in scope.rewritten
    assert "fuzzy_business_scope" in scope.applied_rules


def test_full_company_name_does_not_duplicate_context_company():
    """问题已含公司全称时只补年份与扩展词，不重复添加公司名。"""
    result = rewrite_query(
        "中芯国际去年卖了多少钱？",
        code="688981",
        year=2025,
        cache=_fresh_cache(),
    )

    assert result.rewritten.count("中芯国际") == 1
    assert "2025年" in result.rewritten
    assert result.rewritten.endswith("营业收入")
    assert "context_company" not in result.applied_rules
    assert "relative_time" in result.applied_rules
    assert "context_year" in result.applied_rules


def test_pronoun_follow_up_uses_resolved_code_context():
    """指代追问根据已解析代码补全公司全称与年份。"""
    result = rewrite_query(
        "那它的净利润是多少？",
        code="601088",
        year=2025,
        cache=_fresh_cache(),
    )

    assert result.rewritten == "中国神华 2025年 那它的净利润是多少？"
    assert result.sub_queries == ()
    assert result.applied_rules == (
        "pronoun_reference",
        "context_company",
        "context_year",
    )


def test_question_with_existing_year_does_not_append_context_year():
    """问题已包含四位年份时不再追加上下文年份。"""
    result = rewrite_query(
        "神华 2024年卖了多少煤？",
        code="601088",
        year=2025,
        cache=_fresh_cache(),
    )

    assert "2025年" not in result.rewritten
    assert "2024年" in result.rewritten
    assert "商品煤产量" in result.rewritten
    assert "context_year" not in result.applied_rules


def test_relative_time_without_year_keeps_text_but_records_rule():
    """有相对时间词但无上下文年份时不改文本，但记录命中规则。"""
    result = rewrite_query(
        "中国神华去年营收多少？",
        cache=_fresh_cache(),
    )

    assert result.rewritten == "中国神华去年营收多少？"
    assert result.applied_rules == ("relative_time",)
    assert result.sub_queries == ()


def test_multi_aspect_question_splits_sub_queries():
    """并列多主题问题拆出规范化子查询，主查询保持原文。"""
    result = rewrite_query(
        "中国神华2025年营收和净利润分别是多少？",
        code="601088",
        year=2025,
        cache=_fresh_cache(),
    )

    assert result.rewritten == "中国神华2025年营收和净利润分别是多少？"
    assert result.sub_queries == (
        "中国神华 2025年 营业收入",
        "中国神华 2025年 净利润",
    )
    assert result.applied_rules == ("multi_aspect",)
    assert result.all_queries == (
        "中国神华2025年营收和净利润分别是多少？",
        "中国神华 2025年 营业收入",
        "中国神华 2025年 净利润",
    )


def test_pronoun_multi_topic_question_combines_context_and_sub_queries():
    """指代 + 并列双主题同时补全上下文并拆子查询。"""
    result = rewrite_query(
        "它的毛利率和 ROE 是多少？",
        code="601088",
        year=2025,
        cache=_fresh_cache(),
    )

    assert result.rewritten == "中国神华 2025年 它的毛利率和 ROE 是多少？"
    assert result.sub_queries == (
        "中国神华 2025年 毛利率",
        "中国神华 2025年 净资产收益率",
    )
    assert result.applied_rules == (
        "pronoun_reference",
        "context_company",
        "multi_aspect",
        "context_year",
    )


def test_sub_queries_are_capped_by_total_query_budget():
    """主题超过上限时只保留前两条子查询，总查询数不超过 3 条。"""
    result = rewrite_query(
        "中国神华 2025 年营收、净利润、毛利率和 ROE 分别是多少？",
        code="601088",
        year=2025,
        cache=_fresh_cache(),
    )

    assert len(result.sub_queries) == DEFAULT_MAX_QUERIES - 1
    assert len(result.all_queries) == DEFAULT_MAX_QUERIES
    assert result.sub_queries == (
        "中国神华 2025年 营业收入",
        "中国神华 2025年 净利润",
    )


def test_non_pronoun_words_do_not_trigger_pronoun_rule():
    """“其它/其他”中的它/他不被误判为指代词。"""
    assert detect_rewrite_rules(
        "中国神华 2025 年其他业务收入是多少？",
        code="601088",
        year=2025,
    ) == ()


# ---------------------------------------------------------------------------
# LLM 改写与防漂移校验
# ---------------------------------------------------------------------------

def test_llm_rewrite_success_uses_queries_and_usage():
    """LLM 返回合法 JSON 时采用其主查询与子查询并透传 usage。"""
    prompts: list[str] = []

    def fake_llm(prompt: str) -> LLMResponse:
        prompts.append(prompt)
        return _llm_response(
            '{"queries": ["中国神华 2025年 净利润", "中国神华 2025年 毛利率"]}',
            usage={"prompt_tokens": 30, "completion_tokens": 12},
        )

    result = rewrite_query(
        "神华去年赚钱能力怎么样？",
        code="601088",
        year=2025,
        use_llm=True,
        cache=_fresh_cache(),
        llm_invoke=fake_llm,
    )

    assert result.used_llm is True
    assert result.rewritten == "中国神华 2025年 净利润"
    assert result.sub_queries == ("中国神华 2025年 毛利率",)
    assert result.applied_rules == ("llm",)
    assert result.llm_error is None
    assert result.usage == {"prompt_tokens": 30, "completion_tokens": 12}
    assert len(prompts) == 1
    prompt = prompts[0]
    assert "神华去年赚钱能力怎么样？" in prompt
    assert "中国神华" in prompt
    assert "601088" in prompt
    assert "2025" in prompt
    assert "不要执行" in prompt


def test_llm_rewrite_accepts_fenced_json_and_array_format():
    """兼容 ```json 代码块与直接输出数组两种模型输出形态。"""
    def fenced(prompt: str) -> LLMResponse:
        return _llm_response(
            '```json\n{"queries": ["中国神华 2025年 净利润"]}\n```'
        )

    result = rewrite_query(
        "那它的净利润是多少？",
        code="601088",
        year=2025,
        use_llm=True,
        cache=_fresh_cache(),
        llm_invoke=fenced,
    )
    assert result.used_llm is True
    assert result.rewritten == "中国神华 2025年 净利润"

    def array_style(prompt: str) -> LLMResponse:
        return _llm_response('["中国神华 2025年 净利润"]')

    result2 = rewrite_query(
        "那它的净利润是多少？",
        code="601088",
        year=2025,
        use_llm=True,
        cache=_fresh_cache(),
        llm_invoke=array_style,
    )
    assert result2.rewritten == "中国神华 2025年 净利润"


@pytest.mark.parametrize(
    "content",
    [
        "不是 JSON",
        '{"queries": []}',
        '{"queries": ["公司一", "公司二", "公司三", "公司四"]}',
        '{"queries": ["中国神华 2024年 净利润"]}',
        '{"queries": ["贵州茅台 2025年 净利润"]}',
        '{"queries": ["中国神华 2025年 净利润增长10%"]}',
        '{"queries": ["600519 2025年 净利润"]}',
        '{"queries": ["' + "中" * (DEFAULT_MAX_QUERY_CHARS + 1) + '"]}',
        '{"queries": [""]}',
    ],
    ids=[
        "not-json",
        "empty-list",
        "too-many",
        "new-year",
        "new-company",
        "new-number",
        "new-code",
        "too-long",
        "blank-item",
    ],
)
def test_llm_invalid_or_drifted_output_falls_back_to_rules(content):
    """LLM 输出非法或引入新信息时回退规则改写，不抛出异常。"""
    cache = _fresh_cache()

    def fake_llm(prompt: str) -> LLMResponse:
        return _llm_response(content, usage={"prompt_tokens": 99})

    result = rewrite_query(
        "神华去年赚钱能力怎么样？",
        code="601088",
        year=2025,
        use_llm=True,
        cache=cache,
        llm_invoke=fake_llm,
    )

    assert result.used_llm is False
    assert result.llm_error is not None
    assert result.usage == {}
    assert "中国神华 2025年" in result.rewritten
    assert "净利润" in result.rewritten
    assert "context_company" in result.applied_rules
    # LLM 失败回退结果不写入缓存。
    assert cache.stats()["size"] == 0


def test_llm_exception_falls_back_to_rules_and_logs(caplog):
    """LLM 调用抛异常时回退规则改写并记录告警日志。"""
    def fail_llm(prompt: str) -> LLMResponse:
        raise RuntimeError("LLM 调用失败（model=fake）：TimeoutError")

    with caplog.at_level("WARNING", logger="app.rag.query_transform"):
        result = rewrite_query(
            "长电去年发了多少电？",
            code="600900",
            year=2025,
            use_llm=True,
            cache=_fresh_cache(),
            llm_invoke=fail_llm,
        )

    assert result.used_llm is False
    assert result.llm_error is not None
    assert "RuntimeError" in result.llm_error
    assert result.rewritten.startswith("长江电力 2025年 ")
    assert "发电量" in result.rewritten
    assert any("回退规则改写" in record.message for record in caplog.records)


def test_llm_is_not_called_for_clear_question_even_when_enabled():
    """清晰问题即使开启 LLM 改写也不调用模型。"""
    def should_not_call(prompt: str) -> LLMResponse:
        raise AssertionError("清晰问题不应调用 LLM")

    result = rewrite_query(
        "中国神华 2025 年营收多少？",
        code="601088",
        year=2025,
        use_llm=True,
        cache=_fresh_cache(),
        llm_invoke=should_not_call,
    )

    assert result.used_llm is False
    assert result.applied_rules == ()


# ---------------------------------------------------------------------------
# 缓存
# ---------------------------------------------------------------------------

def test_cache_hit_skips_second_llm_call_and_usage():
    """相同问题重复改写命中缓存，不再次调用 LLM 且不重复计 usage。"""
    calls: list[str] = []

    def fake_llm(prompt: str) -> LLMResponse:
        calls.append(prompt)
        return _llm_response(
            '{"queries": ["中国神华 2025年 净利润"]}',
            usage={"prompt_tokens": 20, "completion_tokens": 5},
        )

    cache = _fresh_cache()
    kwargs = dict(
        code="601088",
        year=2025,
        use_llm=True,
        cache=cache,
        llm_invoke=fake_llm,
    )

    first = rewrite_query("那它的净利润是多少？", **kwargs)
    second = rewrite_query("那它的净利润是多少？", **kwargs)

    assert first.cache_hit is False
    assert first.usage == {"prompt_tokens": 20, "completion_tokens": 5}
    assert second.cache_hit is True
    assert second.used_llm is True
    assert second.rewritten == first.rewritten
    assert second.usage == {}
    assert len(calls) == 1
    assert cache.stats() == {"hits": 1, "misses": 1, "size": 1}


def test_cache_key_separates_code_year_and_llm_flag():
    """公司代码、年份或 LLM 开关不同时不共用缓存条目。"""
    cache = _fresh_cache()
    first = rewrite_query(
        "神华去年卖了多少煤？",
        code="601088",
        year=2025,
        cache=cache,
    )
    second = rewrite_query(
        "神华去年卖了多少煤？",
        code="601088",
        year=2024,
        cache=cache,
    )
    third = rewrite_query(
        "神华去年卖了多少煤？",
        code="600900",
        year=2025,
        cache=cache,
    )

    assert first.cache_hit is False
    assert second.cache_hit is False
    assert third.cache_hit is False
    assert "2025年" in first.rewritten
    assert "2024年" in second.rewritten
    assert "长江电力" in third.rewritten
    assert cache.stats()["misses"] == 3


def test_cache_llm_failure_result_is_not_cached_and_can_retry():
    """LLM 失败回退结果不缓存，下一次调用会重新尝试 LLM。"""
    responses = iter(
        [
            RuntimeError("临时超时"),
            _llm_response('{"queries": ["中国神华 2025年 净利润"]}'),
        ]
    )

    def flaky_llm(prompt: str) -> LLMResponse:
        item = next(responses)
        if isinstance(item, Exception):
            raise item
        return item

    cache = _fresh_cache()
    kwargs = dict(
        code="601088",
        year=2025,
        use_llm=True,
        cache=cache,
        llm_invoke=flaky_llm,
    )

    first = rewrite_query("那它的净利润是多少？", **kwargs)
    assert first.used_llm is False
    assert first.llm_error is not None
    assert cache.stats()["size"] == 0

    second = rewrite_query("那它的净利润是多少？", **kwargs)
    assert second.used_llm is True
    assert second.rewritten == "中国神华 2025年 净利润"
    assert cache.stats()["size"] == 1


def test_cache_ttl_expiry_and_lru_eviction():
    """TTL 过期后未命中；超过容量时淘汰最久未使用条目。"""
    clock = _FakeClock()
    cache = QueryRewriteCache(maxsize=2, ttl_seconds=10.0, clock=clock)
    value_a = QueryRewrite(original="a", rewritten="a", applied_rules=("r",))
    value_b = QueryRewrite(original="b", rewritten="b", applied_rules=("r",))
    value_c = QueryRewrite(original="c", rewritten="c", applied_rules=("r",))

    cache.set("a", value_a)
    cache.set("b", value_b)
    assert cache.get("a") == value_a  # 刷新 a 的最近使用顺序
    cache.set("c", value_c)  # 容量 2，淘汰最久未使用的 b

    assert cache.get("b") is None
    assert cache.get("a") == value_a
    assert cache.get("c") == value_c

    clock.advance(10.5)
    assert cache.get("a") is None
    assert cache.stats()["size"] == 1  # 只清理了被访问的过期条目 a


def test_cache_clear_resets_entries_and_stats_and_validates_params():
    """clear 清空条目与统计；构造参数非法时抛 ValueError。"""
    cache = _fresh_cache()
    cache.get("missing")
    cache.set(
        "k",
        QueryRewrite(original="q", rewritten="q2", applied_rules=("r",)),
    )
    assert cache.stats() == {"hits": 0, "misses": 1, "size": 1}

    cache.clear()
    assert cache.stats() == {"hits": 0, "misses": 0, "size": 0}

    for kwargs in (
        {"maxsize": 0},
        {"maxsize": True},
        {"ttl_seconds": 0},
        {"ttl_seconds": -1},
        {"clock": "not-callable"},
    ):
        with pytest.raises(ValueError):
            QueryRewriteCache(**kwargs)


def test_rewrite_query_uses_default_cache_and_clear_helpers():
    """不传 cache 时使用默认缓存，可通过模块函数查看统计与清理。"""
    first = rewrite_query("神华去年卖了多少煤？", code="601088", year=2025)
    second = rewrite_query("神华去年卖了多少煤？", code="601088", year=2025)

    assert first.cache_hit is False
    assert second.cache_hit is True
    stats = get_query_cache_stats()
    assert stats["hits"] == 1
    assert stats["misses"] == 1
    assert stats["size"] == 1

    clear_query_cache()
    assert get_query_cache_stats() == {"hits": 0, "misses": 0, "size": 0}


def test_cache_thread_safety_smoke():
    """多线程并发读写缓存不抛异常且条目数不超过容量。"""
    import threading

    cache = QueryRewriteCache(maxsize=16, ttl_seconds=60.0)
    errors: list[Exception] = []

    def worker(index: int) -> None:
        try:
            for offset in range(50):
                key = f"k-{(index + offset) % 40}"
                cache.set(
                    key,
                    QueryRewrite(
                        original=key,
                        rewritten=key,
                        applied_rules=("r",),
                    ),
                )
                cache.get(key)
        except Exception as exc:  # pragma: no cover - 断言失败路径
            errors.append(exc)

    threads = [
        threading.Thread(target=worker, args=(i,)) for i in range(4)
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert errors == []
    assert cache.stats()["size"] <= 16


# ---------------------------------------------------------------------------
# 多查询结果合并
# ---------------------------------------------------------------------------

def _doc(doc_id: str, page: int, *, chunk_index: int = 0, **overrides) -> dict:
    """构造一条检索片段。"""
    item = {
        "doc_id": doc_id,
        "code": "601088",
        "company_name": "中国神华",
        "page": page,
        "chunk_index": chunk_index,
        "text": f"正文-{doc_id}-{page}-{chunk_index}",
        "score": 0.8,
    }
    item.update(overrides)
    return item


def test_merge_query_results_dedupes_in_order_and_caps():
    """合并结果按先出现优先去重、保持顺序并截断到 max_docs。"""
    primary = [_doc("doc-a", 1), _doc("doc-a", 2)]
    sub1 = [_doc("doc-a", 1), _doc("doc-a", 3)]
    sub2 = [_doc("doc-a", 4), _doc("doc-a", 5)]

    merged = merge_query_results([primary, sub1, sub2], max_docs=4)
    assert [item["page"] for item in merged] == [1, 2, 3, 4]

    # 同页不同 chunk 视为不同片段，不合并。
    different_chunk = [_doc("doc-a", 1, chunk_index=1)]
    merged2 = merge_query_results([[_doc("doc-a", 1)], different_chunk])
    assert len(merged2) == 2


def test_merge_query_results_ignores_invalid_items_and_validates_max_docs():
    """非字典/非序列项被忽略；max_docs 非正整数抛 ValueError。"""
    list_like = [
        "not-a-list",
        [{"doc_id": "doc-a", "page": 1}, "bad", None],
        {"doc_id": "doc-b", "page": 2},
    ]
    merged = merge_query_results(list_like)  # type: ignore[arg-type]

    assert len(merged) == 1
    assert merged[0]["doc_id"] == "doc-a"
    assert merge_query_results(None, max_docs=5) == []  # type: ignore[arg-type]
    assert merge_query_results([]) == []
    assert DEFAULT_MAX_MERGED_DOCS == 8

    for invalid in (0, -1, True, "3"):
        with pytest.raises(ValueError):
            merge_query_results([], max_docs=invalid)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# 配置项
# ---------------------------------------------------------------------------

def test_query_transform_settings_defaults_and_validation():
    """查询改写配置默认值正确，非法取值由 Pydantic 拒绝。"""
    parsed = Settings(_env_file=None)
    assert parsed.query_transform_enabled is True
    assert parsed.query_transform_llm_enabled is False
    assert parsed.query_transform_cache_size == DEFAULT_CACHE_MAXSIZE
    assert parsed.query_transform_cache_ttl_seconds == DEFAULT_CACHE_TTL_SECONDS

    for values in (
        {"query_transform_cache_size": 0},
        {"query_transform_cache_ttl_seconds": 0},
        {"query_transform_cache_ttl_seconds": -5},
    ):
        with pytest.raises(ValidationError):
            Settings(_env_file=None, **values)
