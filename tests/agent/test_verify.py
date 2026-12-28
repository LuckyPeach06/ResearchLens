"""verify 节点及其子模块测试。

覆盖：

1. 非财务数字（引用编号、日期、年份、页码、股票代码、列表序号、量词计数、
   doc_id 元数据）在提取前被屏蔽；
2. 候选财务数字带千分位、小数、正负号、百分号和中文单位的提取；
3. 全角百分号规范化为半角，原始文本位置 start 与原文对齐；
4. 单位换算（金额到元、数量到基础单位、百分数/百分点转小数）；
5. 方向词推断正负号与显式符号优先；
6. 来源收集（工具结果 / 检索原文 / 用户问题）、容差匹配与错误生成；
7. 引用编号提取、范围/元数据/文档一致性校验；
8. ``verify(state)`` 入口结果与图重试集成。
"""

from __future__ import annotations

import pytest

import app.agent.graph as graph_module
from app.agent.graph import build_graph
from app.agent.nodes.verify import verify
from app.agent.nodes.verify_citations import (
    CITATION_INVALID_METADATA_TEMPLATE,
    CITATION_NOT_IN_DOCS_TEMPLATE,
    CITATION_OUT_OF_RANGE_TEMPLATE,
    _check_citations,
    _extract_citation_indices,
)
from app.agent.nodes.verify_grounding import (
    NUMBER_ERROR_TEMPLATE,
    _check_numbers,
    _collect_allowed_numbers,
    _collect_allowed_unitless_signed_values,
    _collect_docs_numbers,
    _collect_numbers_from_value,
    _collect_text_numbers,
    _collect_tool_numbers,
    _matches_allowed,
    _values_match,
)
from app.agent.nodes.verify_numbers import (
    _detect_direction_sign,
    _extract_raw_claims,
    _mask_non_financial_text,
    _repair_split_percentage_points,
)


def test_extracts_financial_numbers_and_masks_non_financial_numbers():
    """混合文本只提取财务数字，年份/代码/引用/页码/量词计数全部被屏蔽。"""
    text = (
        "2025 年 ROE 为 20.03%，营收 2,949.16 亿元，PE 5 倍，"
        "代码 601088，见 [1]，同比下降 1.2%，筛选出 5 只股票，第 42 页。"
    )

    claims = _extract_raw_claims(text)

    assert [claim["raw"] for claim in claims] == [
        "20.03%",
        "2,949.16 亿元",
        "5 倍",
        "1.2%",
    ]
    assert [claim["value"] for claim in claims] == [
        20.03,
        2949.16,
        5.0,
        1.2,
    ]
    assert [claim["unit"] for claim in claims] == ["%", "亿元", "倍", "%"]
    assert [claim["normalized"] for claim in claims] == pytest.approx(
        [0.2003, 294_916_000_000.0, 5.0, -0.012]
    )


def test_masks_dates_years_and_page_references():
    """多种日期格式、年份和页码不被当作财务数字。"""
    text = (
        "报告期 2025-12-31、2025/12/31、2025年12月31日，"
        "2024 年度和 2023 年数据见第 12 页。"
    )

    assert _extract_raw_claims(text) == []


@pytest.mark.parametrize(
    "text",
    [
        "ROE 在 2023—2025 年呈持续下降趋势。",
        "2023-2025 年 ROE 变化 -4.28 个百分点。",
        "2020至2022年 ROE 上升。",
        "对比 2021 年～2025 年的趋势。",
    ],
)
def test_masks_year_ranges_without_extracting_start_year(text):
    """年份区间首尾年份都属于时间表述，不应被误提取为财务数字。"""
    claims = _extract_raw_claims(text)
    if "个百分点" in text:
        assert [claim["raw"] for claim in claims] == ["-4.28 个百分点"]
    else:
        assert claims == []


def test_masks_markdown_table_year_cells():
    """Markdown 表格中的 | 2020 | 年份单元格不得被当作数字。"""
    text = (
        "| 年度 | ROE |\n"
        "|---|---:|\n"
        "| 2020 | 1.40% |\n"
        "| 2021 | 9.52% |\n"
        "| 2025 | 16.92% |\n"
        "2020：起始值，2021: 次年起"
    )

    claims = _extract_raw_claims(text)

    assert [claim["raw"] for claim in claims] == ["1.40%", "9.52%", "16.92%"]


def test_masks_citation_markers_and_stock_codes():
    """引用编号和独立 6 位股票代码不被提取。"""
    text = "参见 [1][2] 与 [1,2]，股票代码 601088、000725 的数据。"
    masked = _mask_non_financial_text(text)

    assert _extract_raw_claims(text) == []
    assert "601088" not in masked
    assert "000725" not in masked
    assert "[1]" not in masked


def test_masks_month_expressions_in_dates():
    """年份+月份与月份区间（如 2023 年 1 月至 4 月）中的数字不算财务数字。"""
    text = "2023 年 1 月至 4 月因动量历史不足空仓，2023 年 12 月恢复调仓。"
    masked = _mask_non_financial_text(text)

    assert _extract_raw_claims(text) == []
    assert "1 月" not in masked
    assert "4 月" not in masked
    assert "12 月" not in masked


def test_masks_index_names_with_digits():
    """常见指数名称（沪深300、中证A500、上证50）中的数字不算财务数字。"""
    text = "对比沪深300与中证A500、上证50的同期表现。"
    masked = _mask_non_financial_text(text)

    assert _extract_raw_claims(text) == []
    assert "沪深300" not in masked
    assert "中证A500" not in masked
    assert "上证50" not in masked


def test_masks_doc_id_metadata_in_compose_reference_lines():
    """compose 参考引用里的 [1]/年份/页码/doc_id 都不算财务数字。"""
    text = (
        "[1] 中国神华《2025年年度报告》第 42 页"
        "（doc_id: 1225064293）"
    )

    assert _extract_raw_claims(text) == []


def test_normalizes_fullwidth_percent_sign():
    """全角百分号 ％ 规范化为半角 %，并按百分数换算为小数。"""
    claims = _extract_raw_claims("毛利率提升至 35.08％")

    assert len(claims) == 1
    assert claims[0]["raw"] == "35.08％"
    assert claims[0]["value"] == 35.08
    assert claims[0]["unit"] == "%"
    assert claims[0]["normalized"] == pytest.approx(0.3508)


def test_keeps_explicit_negative_sign():
    """显式负号保留在 value 与 normalized 中。"""
    claims = _extract_raw_claims("净利润同比 -1.2%，下跌幅度明显")

    assert len(claims) == 1
    claim = claims[0]
    assert claim["raw"] == "-1.2%"
    assert claim["value"] == -1.2
    assert claim["unit"] == "%"
    assert claim["normalized"] == pytest.approx(-0.012)
    assert claim["start"] == claims[0]["start"]


def test_start_index_points_to_original_text():
    """屏蔽替换为等长空格，start 可以直接定位回原文。"""
    text = "2025 年营业收入约为 12.5 亿元。"
    claims = _extract_raw_claims(text)

    assert len(claims) == 1
    claim = claims[0]
    assert claim["raw"] == "12.5 亿元"
    assert text[claim["start"]:claim["start"] + len(claim["raw"])] == claim["raw"]


def test_number_without_unit_is_extracted_with_none_unit():
    """无单位的数字也能提取，unit 为 None，normalized 与原值相同。"""
    claims = _extract_raw_claims("ROE 为 0.2")

    assert len(claims) == 1
    claim = claims[0]
    assert claim["raw"] == "0.2"
    assert claim["value"] == 0.2
    assert claim["unit"] is None
    assert claim["normalized"] == pytest.approx(0.2)
    assert claim["start"] == claims[0]["start"]


def test_quantifier_count_not_extracted_but_multiple_is():
    """“5 只”等量词计数被屏蔽，“5 倍”作为财务数字保留。"""
    text = "共筛选出 5 只股票、3 家公司、2 条记录；估值 PE 为 5 倍。"
    claims = _extract_raw_claims(text)

    assert [claim["raw"] for claim in claims] == ["5 倍"]


def test_decimal_percentage_point_is_not_masked_as_quantifier():
    """带小数的“个百分点”不会被量词规则误切成“5 个”，且换算为小数。"""
    claims = _extract_raw_claims("毛利率提升 2.5 个百分点")

    assert len(claims) == 1
    claim = claims[0]
    assert claim["raw"] == "2.5 个百分点"
    assert claim["value"] == 2.5
    assert claim["unit"] == "个百分点"
    assert claim["normalized"] == pytest.approx(0.025)
    assert claim["start"] == claims[0]["start"]


def test_line_start_ordinals_are_masked():
    """行首列表序号（1. / 2、/ 3)）不被当作财务数字。"""
    text = "1. 营收增长\n2、利润下降\n3) 现金流改善"
    masked = _mask_non_financial_text(text)

    assert _extract_raw_claims(text) == []
    assert "1." not in masked
    assert "2、" not in masked
    assert "3)" not in masked


def test_empty_or_missing_text_returns_empty_claims():
    """空文本、非字符串输入返回空结果，不抛异常。"""
    assert _extract_raw_claims("") == []
    assert _extract_raw_claims(None) == []  # type: ignore[arg-type]
    assert _mask_non_financial_text("") == ""
    assert _mask_non_financial_text(None) == ""  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# 单位换算与方向词归一化
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    ("text", "expected_normalized"),
    [
        ("营业收入 294,916 百万元", 294_916_000_000.0),
        ("营业收入 2,949.16 亿元", 294_916_000_000.0),
        ("营业收入 12 万元", 120_000.0),
        ("营业收入 1.5 万亿元", 1_500_000_000_000.0),
        ("商品煤产量 3.321 亿吨", 332_100_000.0),
        ("总股本 5 万股", 50_000.0),
        ("成交量 100 手", 100.0),
        ("估值 PE 5 倍", 5.0),
        ("ROE 0.2", 0.2),
    ],
)
def test_unit_normalization_scales_to_base_values(text, expected_normalized):
    """金额换算到元、数量换算到基础单位、倍数/无单位不换算。"""
    claims = _extract_raw_claims(text)

    assert len(claims) == 1
    assert claims[0]["normalized"] == pytest.approx(expected_normalized)


@pytest.mark.parametrize(
    ("text", "expected_normalized"),
    [
        ("同比下降 1.2%", -0.012),
        ("同比减少 1.2%", -0.012),
        ("毛利率下滑 2.5 个百分点", -0.025),
        ("净利润亏损 5 亿元", -500_000_000.0),
        ("利润负增长 3%", -0.03),
        ("同比增长 1.2%", 0.012),
        ("营收上升 3 万元", 30_000.0),
        ("毛利率提高 2 个百分点", 0.02),
        ("成本下降但营收增长 2%", 0.02),
    ],
)
def test_direction_words_set_sign_of_normalized_value(
    text,
    expected_normalized,
):
    """没有显式符号时，方向词决定 normalized 正负号。"""
    claims = _extract_raw_claims(text)

    assert len(claims) == 1
    assert claims[0]["normalized"] == pytest.approx(expected_normalized)


def test_direction_word_does_not_change_raw_value_sign():
    """方向词只影响 normalized，value 仍保留数字本身的符号。"""
    claims = _extract_raw_claims("同比下降 1.2%")

    assert len(claims) == 1
    assert claims[0]["value"] == 1.2
    assert claims[0]["normalized"] == pytest.approx(-0.012)


@pytest.mark.parametrize(
    ("text", "expected_normalized"),
    [
        ("下降 -1.2%", -0.012),
        ("下降 +1.2%", 0.012),
        ("增长 -1.2%", -0.012),
    ],
)
def test_explicit_sign_overrides_direction_word(text, expected_normalized):
    """数字自带显式正负号时优先使用显式符号。"""
    claims = _extract_raw_claims(text)

    assert len(claims) == 1
    assert claims[0]["normalized"] == pytest.approx(expected_normalized)


@pytest.mark.parametrize(
    ("prefix", "expected"),
    [
        ("同比", None),
        ("同比下降 ", -1),
        ("同比增长 ", 1),
        ("利润负增长 ", -1),
        ("成本下降但营收增长 ", 1),
    ],
)
def test_detect_direction_sign_uses_nearest_direction_word(prefix, expected):
    """方向判断选择离数字最近的词，“负增长”整体判为负向。"""
    assert _detect_direction_sign(prefix) == expected


# ---------------------------------------------------------------------------
# 依据数字收集
# ---------------------------------------------------------------------------

def test_collect_numbers_from_value_recursively():
    """递归收集嵌套结构中的有限数值，跳过布尔、字符串与非有限值。"""
    value = {
        "revenue": 20_000_000.0,
        "periods": [
            {
                "net_profit": 2_400_000,
                "income_missing": False,
                "period": "2025-12-31",
            }
        ],
        "extra": ("说明", 7, {2: 3}),
        "formula": "gross_profit / revenue",
        "none_value": None,
        "nan_value": float("nan"),
        "inf_value": float("inf"),
        "flag": True,
    }

    assert _collect_numbers_from_value(value) == {
        20_000_000.0,
        2_400_000.0,
        7.0,
        3.0,
    }


@pytest.mark.parametrize(
    "value",
    [None, "2025-12-31", True, False, float("nan"), float("inf")],
    ids=["none", "string", "true", "false", "nan", "inf"],
)
def test_collect_numbers_from_value_ignores_non_numeric_values(value):
    """None、字符串、布尔和非有限浮点都不进入数字集合。"""
    assert _collect_numbers_from_value(value) == set()


def test_collect_tool_numbers_only_reads_ok_result_values():
    """只收集成功工具 result 中的数值，忽略 args/耗时/失败结果。"""
    tool_results = [
        {
            "tool": "get_financials",
            "status": "ok",
            "args": {"code": "601088", "limit": 5},
            "period": "2025-12-31",
            "duration_ms": 12.5,
            "result": {
                "revenue": 20_000_000.0,
                "periods": [
                    {
                        "period": "2025-12-31",
                        "net_profit": 2_400_000.0,
                        "income_missing": False,
                    }
                ],
            },
            "error": None,
        },
        {
            "tool": "calc_metrics",
            "status": "error",
            "args": {"code": "601088"},
            "period": None,
            "duration_ms": 5.0,
            "result": {"should_not_be_collected": 999.0},
            "error": "参数不合法",
        },
        {
            "tool": "screen_stocks",
            "status": "ok",
            "result": None,
        },
        "not-a-dict",
    ]

    assert _collect_tool_numbers(tool_results) == {
        20_000_000.0,
        2_400_000.0,
    }


@pytest.mark.parametrize("tool_results", [None, [], "bad", {}])
def test_collect_tool_numbers_handles_empty_or_invalid_input(tool_results):
    """tool_results 缺失、为空或类型不合法时返回空集合。"""
    assert _collect_tool_numbers(tool_results) == set()


def test_collect_text_numbers_uses_same_normalization_as_answer():
    """原文/问题数字复用提取与归一化规则。"""
    assert _collect_text_numbers("ROE 大于 10%，PE 小于 20") == {0.1, 20.0}
    assert _collect_text_numbers(
        "2025 年营收 2,949.16 亿元，同比增长 1.2%"
    ) == {294_916_000_000.0, 0.012}
    assert _collect_text_numbers(None) == set()
    assert _collect_text_numbers("") == set()


def test_collect_docs_numbers_reads_only_text_fields():
    """docs 只收集 text 原文中的数字，不读取 doc_id/page/report_year 元数据。"""
    docs = [
        {
            "doc_id": "1225064293",
            "page": 42,
            "report_year": 2025,
            "text": (
                "2025年公司实现营业收入294,916百万元，同比增长约1.2%。"
            ),
        },
        {"text": "商品煤产量3.321亿吨，销量4.15亿吨。"},
        {"text": ""},
        {"no_text": 123},
        "not-a-dict",
    ]

    assert sorted(_collect_docs_numbers(docs)) == pytest.approx(
        sorted(
            {
                294_916_000_000.0,
                0.012,
                332_100_000.0,
                415_000_000.0,
            }
        )
    )


@pytest.mark.parametrize("docs", [None, [], "bad", {}])
def test_collect_docs_numbers_handles_empty_or_invalid_input(docs):
    """docs 缺失、为空或类型不合法时返回空集合。"""
    assert _collect_docs_numbers(docs) == set()


def test_collect_allowed_numbers_unions_tool_docs_question_sources():
    """允许集合是工具结果、原文、问题三类数字来源的并集。"""
    state = {
        "question": "找出 ROE 大于 10%、PE 小于 20 的股票",
        "tool_results": [
            {
                "tool": "screen_stocks",
                "status": "ok",
                "args": {"limit": 5},
                "duration_ms": 3.0,
                "result": [{"code": "601088", "roe": 0.25, "pe": 15.0}],
            }
        ],
        "docs": [{"text": "2025年毛利率35.08%"}],
    }

    assert _collect_allowed_numbers(state) == {
        0.1,
        20.0,
        0.25,
        15.0,
        0.3508,
    }


def test_collect_allowed_numbers_returns_empty_set_for_empty_state():
    """空状态没有任何可依据数字来源，返回空集合。"""
    assert _collect_allowed_numbers({}) == set()


# ---------------------------------------------------------------------------
# 容差匹配与错误生成
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    ("answer_value", "source_value", "expected"),
    [
        (0.35, 0.350781, True),
        (0.36, 0.350781, False),
        (101.0, 100.0, True),
        (101.1, 100.0, False),
        (-0.012, -0.012, True),
        (0.012, -0.012, False),
        (0.00005, 0.0, True),
        (0.001, 0.0, False),
    ],
)
def test_values_match_enforces_relative_and_absolute_tolerance(
    answer_value,
    source_value,
    expected,
):
    """相对误差 1% 与绝对误差 1e-4 的边界及正负号判断。"""
    assert _values_match(answer_value, source_value) is expected


@pytest.mark.parametrize(
    ("answer_value", "source_value"),
    [
        (float("nan"), 1.0),
        (1.0, float("nan")),
        (float("inf"), 1.0),
        (1.0, float("inf")),
    ],
    ids=["answer-nan", "source-nan", "answer-inf", "source-inf"],
)
def test_values_match_rejects_non_finite_values(answer_value, source_value):
    """NaN / Infinity 一律不匹配。"""
    assert _values_match(answer_value, source_value) is False


def test_matches_allowed_checks_any_source_value():
    """允许集合为空返回 False，任意一个来源值匹配即返回 True。"""
    assert _matches_allowed(0.2, []) is False
    assert _matches_allowed(0.2, [0.19, 0.21]) is False
    assert _matches_allowed(0.2, [0.99, 0.2003]) is True


def test_check_numbers_passes_when_tool_results_match_with_units_and_percent():
    """工具结果匹配时返回空错误列表（含百分数和金额单位换算）。"""
    state = {
        "question": "中国神华 2025 年 ROE 和营收是多少？",
        "answer": "2025 年 ROE 为 20.03%，营收约 2,949.16 亿元。",
        "tool_results": [
            {
                "tool": "calc_metrics",
                "status": "ok",
                "result": {
                    "roe": {"value": 0.2003},
                    "revenue": 294_916_000_000.0,
                },
            }
        ],
    }

    assert _check_numbers(state) == []


def test_check_numbers_reports_fabricated_number_with_raw_text():
    """编造数字被拦截，错误文案使用答案中的原始写法。"""
    state = {
        "question": "中国神华 2025 年 ROE 是多少？",
        "answer": "ROE 为 12.3%",
        "tool_results": [
            {
                "tool": "calc_metrics",
                "status": "ok",
                "result": {"roe": {"value": 0.2003}},
            }
        ],
    }

    assert _check_numbers(state) == [
        NUMBER_ERROR_TEMPLATE.format(raw="12.3%")
    ]
    assert "12.3%" in _check_numbers(state)[0]
    assert "未在工具结果或检索证据中找到依据" in _check_numbers(state)[0]


def test_check_numbers_reports_only_unmatched_claims_in_order():
    """多条数字里只报告没有依据的，且保持出现顺序。"""
    state = {
        "question": "中国神华 ROE 和 PE 是多少？",
        "answer": "ROE 为 20.03%，PE 为 8 倍，毛利率为 99%。",
        "tool_results": [
            {
                "tool": "calc_metrics",
                "status": "ok",
                "result": {"roe": 0.2003, "pe": 5.0, "gross_margin": 0.3508},
            }
        ],
    }

    assert _check_numbers(state) == [
        NUMBER_ERROR_TEMPLATE.format(raw="8 倍"),
        NUMBER_ERROR_TEMPLATE.format(raw="99%"),
    ]


def test_check_numbers_deduplicates_repeated_unmatched_value():
    """同一归一化数值重复出现只报一次，保留第一次出现的 raw。"""
    state = {
        "question": "中国神华 ROE 是多少？",
        "answer": "ROE 为 12.3%，再次强调 12.3%。",
        "tool_results": [
            {
                "tool": "calc_metrics",
                "status": "ok",
                "result": {"roe": 0.2003},
            }
        ],
    }

    assert _check_numbers(state) == [
        NUMBER_ERROR_TEMPLATE.format(raw="12.3%")
    ]


def test_check_numbers_accepts_docs_and_question_numbers():
    """检索原文数字与问题回显数字都可以作为数字依据。"""
    docs_state = {
        "question": "营收同比情况如何？",
        "answer": "同比增长 1.2%。",
        "docs": [{"text": "2025年营业收入同比增长约1.2%。"}],
        "tool_results": [],
    }
    question_state = {
        "question": "找出 ROE 大于 10% 的股票",
        "answer": "按 ROE 大于 10% 的条件筛选，共得到若干公司。",
        "tool_results": [],
        "docs": [],
    }

    assert _check_numbers(docs_state) == []
    assert _check_numbers(question_state) == []


def test_check_numbers_rejects_number_when_only_failed_tool_exists():
    """工具结果全部失败且没有其它依据时，答案数字会被拦截。"""
    state = {
        "question": "中国神华营收多少？",
        "answer": "营收为 20 亿元。",
        "tool_results": [
            {
                "tool": "get_financials",
                "status": "error",
                "result": None,
                "error": "数据库不可用",
            }
        ],
        "docs": [],
    }

    assert _check_numbers(state) == [
        NUMBER_ERROR_TEMPLATE.format(raw="20 亿元")
    ]


def test_check_numbers_rejects_direction_mismatch_against_tool_result():
    """答案写“增长”但工具结果是负值时不匹配，写“下降”则匹配。"""
    base_tool_results = [
        {
            "tool": "calc_metrics",
            "status": "ok",
            "result": {"revenue_yoy": -0.012},
        }
    ]
    wrong_direction = {
        "question": "营收同比情况如何？",
        "answer": "同比增长 1.2%。",
        "tool_results": base_tool_results,
    }
    right_direction = {
        "question": "营收同比情况如何？",
        "answer": "同比下降 1.2%。",
        "tool_results": base_tool_results,
    }

    assert _check_numbers(wrong_direction) == [
        NUMBER_ERROR_TEMPLATE.format(raw="1.2%")
    ]
    assert _check_numbers(right_direction) == []


def test_check_numbers_accepts_rounded_answer_within_tolerance():
    """合理四舍五入在 1% 相对误差内应通过，超过则拦截。"""
    tool_results = [
        {
            "tool": "calc_metrics",
            "status": "ok",
            "result": {"gross_margin": 0.350781},
        }
    ]
    rounded = {
        "question": "毛利率是多少？",
        "answer": "毛利率约 35%。",
        "tool_results": tool_results,
    }
    wrong = {
        "question": "毛利率是多少？",
        "answer": "毛利率为 36%。",
        "tool_results": tool_results,
    }

    assert _check_numbers(rounded) == []
    assert _check_numbers(wrong) == [
        NUMBER_ERROR_TEMPLATE.format(raw="36%")
    ]


@pytest.mark.parametrize(
    "state",
    [
        {},
        {"answer": None, "tool_results": []},
        {"answer": "", "tool_results": []},
        {"answer": "   ", "tool_results": []},
        {
            "answer": "2025 年营业收入见 [1]，股票代码 601088，第 42 页。",
            "question": "营业收入多少？",
            "tool_results": [],
        },
    ],
    ids=[
        "missing-answer",
        "none-answer",
        "empty-answer",
        "blank-answer",
        "only-non-financial-numbers",
    ],
)
def test_check_numbers_returns_empty_for_missing_or_claimless_answer(state):
    """答案缺失、为空或只有非财务数字时返回空错误列表。"""
    assert _check_numbers(state) == []


# ---------------------------------------------------------------------------
# verify(state) 入口与图集成
# ---------------------------------------------------------------------------

def test_verify_entry_passes_when_numbers_found_in_tool_results():
    """数字全部有依据时返回通过结果。"""
    state = {
        "question": "ROE 是多少？",
        "answer": "ROE 为 20.03%。",
        "tool_results": [
            {
                "tool": "calc_metrics",
                "status": "ok",
                "result": {"roe": {"value": 0.2003}},
            }
        ],
    }

    assert verify(state) == {
        "verify_passed": True,
        "verify_errors": [],
        "retry_target": "",
    }


def test_verify_entry_fails_fabricated_number_and_targets_act():
    """发现编造数字时返回失败结果，重试目标为 act。"""
    state = {
        "question": "ROE 是多少？",
        "answer": "ROE 为 12.3%。",
        "tool_results": [
            {
                "tool": "calc_metrics",
                "status": "ok",
                "result": {"roe": {"value": 0.2003}},
            }
        ],
    }

    assert verify(state) == {
        "verify_passed": False,
        "verify_errors": [NUMBER_ERROR_TEMPLATE.format(raw="12.3%")],
        "retry_target": "act",
    }


def _backtest_tool_state(answer: str) -> dict:
    """构造含完整回测工具结果的校验状态。"""
    result = {
        "factor": "momentum",
        "top_n": 3,
        "rebalance_frequency": "monthly",
        "transaction_cost": 0.001,
        "report_lag_days": 90,
        "risk_free_rate": 0.0,
        "start_date": "2023-01-03",
        "end_date": "2026-12-11",
        "initial_nav": 1.0,
        "final_nav": 1.253,
        "codes": ["000858", "600519"],
        "nav_curve": [
            {"date": "2023-01-03", "nav": 1.0, "daily_return": 0.0}
        ],
        "rebalances": [],
        "warnings": [],
        "metrics": {
            "trading_days": 955,
            "total_return": 0.253,
            "annualized_return": 0.0613,
            "annualized_volatility": 0.254,
            "max_drawdown": 0.2757,
            "sharpe_ratio": 0.3596,
        },
        "benchmark": {
            "index_code": "000300",
            "index_name": "沪深300",
            "initial_nav": 1.0,
            "final_nav": 1.0262,
            "nav_curve": [
                {"date": "2023-01-03", "nav": 1.0, "daily_return": 0.0}
            ],
            "metrics": {
                "trading_days": 955,
                "total_return": 0.0262,
                "annualized_return": 0.0068,
                "annualized_volatility": 0.1742,
                "max_drawdown": 0.248,
                "sharpe_ratio": 0.126,
            },
        },
        "excess_return": 0.2268,
    }
    return {
        "question": "按动量因子每月选前 3 只股票回测，并对比沪深300",
        "answer": answer,
        "docs": [],
        "citations": [],
        "tool_results": [
            {
                "tool": "run_factor_backtest",
                "status": "ok",
                "result": result,
            }
        ],
    }


def test_verify_backtest_answer_numbers_pass_without_citations():
    """回测答案中的指标、净值、百分点差值可被工具结果支撑，无引用也通过。"""
    answer = (
        "回测区间 2023-01-03 至 2026-12-11，共 955 个交易日，"
        "策略总收益率 25.30%，年化收益率 6.13%，最大回撤 27.57%，"
        "Sharpe 比率 0.3596，沪深300基准总收益率 2.62%，"
        "超额收益 22.68 个百分点，期末净值 1.253，交易成本 0.10%。"
    )
    assert verify(_backtest_tool_state(answer)) == {
        "verify_passed": True,
        "verify_errors": [],
        "retry_target": "",
    }


def test_check_numbers_accepts_backtest_derived_counts():
    """回答引用回测列表派生的调仓次数/告警次数时校验通过。"""
    state = {
        "question": "按动量因子回测",
        "answer": "回测共调仓 2 次，出现 1 次空仓告警。",
        "tool_results": [
            {
                "tool": "run_factor_backtest",
                "status": "ok",
                "result": {
                    "rebalances": [{"date": "2025-01-01"}, {"date": "2025-02-01"}],
                    "warnings": ["2025-01-01 无有效 momentum 因子候选，当期空仓"],
                },
            }
        ],
    }

    assert _check_numbers(state) == []

    fabricated = {
        **state,
        "answer": "回测共调仓 3 次。",
    }
    assert any("3" in error for error in _check_numbers(fabricated))


def test_check_numbers_allows_constants_quoted_from_tool_formula():
    """回答引用工具 formula 字段中的公式常量（如 - 1、/ 2）不误判为编造。"""
    state = {
        "question": "贵州茅台动量因子是多少？",
        "answer": "动量因子为 0.00，公式为 latest_close / base_close - 1。",
        "tool_results": [
            {
                "tool": "calc_factors",
                "status": "ok",
                "result": {
                    "code": "600519",
                    "factors": {
                        "momentum": {
                            "value": 0.0,
                            "formula": "latest_close / base_close - 1",
                            "reason": "",
                        }
                    },
                },
            }
        ],
    }

    assert _check_numbers(state) == []


def test_verify_backtest_answer_fabricated_number_targets_act():
    """回测答案中出现工具结果不存在的数字时校验失败并返回 act 重试。"""
    state = _backtest_tool_state(
        "策略总收益率 30.00%，期末净值 1.253。"
    )
    result = verify(state)
    assert result["verify_passed"] is False
    assert result["retry_target"] == "act"
    assert any("30.00%" in error for error in result["verify_errors"])


@pytest.mark.parametrize(
    "state",
    [{}, {"answer": ""}, {"answer": "没有财务数字的说明"}],
    ids=["missing-answer", "empty-answer", "no-numeric-claim"],
)
def test_verify_entry_passes_for_missing_or_claimless_answer(state):
    """答案缺失、为空或没有财务数字时校验通过。"""
    assert verify(state) == {
        "verify_passed": True,
        "verify_errors": [],
        "retry_target": "",
    }


def test_verify_entry_does_not_mutate_state():
    """verify 只读状态，不修改传入的 state。"""
    state = {
        "question": "ROE 是多少？",
        "answer": "ROE 为 12.3%。",
        "tool_results": [
            {
                "tool": "calc_metrics",
                "status": "ok",
                "result": {"roe": 0.2003},
            }
        ],
    }
    original = {
        **state,
        "tool_results": [dict(state["tool_results"][0])],
    }

    verify(state)

    assert state == original


def _install_verify_graph_stubs(
    monkeypatch,
    *,
    answer_text: str,
    tool_result_value: float,
):
    """为图集成测试安装离线节点 stub，保留真实 verify 节点。"""
    counts = {"retrieve": 0, "act": 0, "answer": 0}

    monkeypatch.setattr(graph_module, "router", lambda state: {"intent": "fact"})
    monkeypatch.setattr(graph_module, "plan_node", lambda state: {"plan": []})
    monkeypatch.setattr(graph_module, "parse_params", lambda state: {})

    def fake_retrieve(state):
        counts["retrieve"] += 1
        return {
            "docs": [{"doc_id": "doc-1", "page": 1, "text": "年报原文片段"}],
            "citations": [{"doc_id": "doc-1", "page": 1}],
        }

    def fake_act(state):
        counts["act"] += 1
        return {
            "tool_results": [
                {
                    "tool": "calc_metrics",
                    "status": "ok",
                    "result": {"roe": tool_result_value},
                }
            ]
        }

    def fake_answer(state):
        counts["answer"] += 1
        return {"answer": answer_text}

    monkeypatch.setattr(graph_module, "retrieve_node", fake_retrieve)
    monkeypatch.setattr(graph_module, "act_node", fake_act)
    monkeypatch.setattr(graph_module, "answer_node", fake_answer)
    return counts


def test_graph_verify_passes_with_grounded_number(monkeypatch):
    """答案数字与工具结果匹配且引用有效时，图一次通过且不触发重试。"""
    counts = _install_verify_graph_stubs(
        monkeypatch,
        answer_text="ROE 为 20.03% [1]。",
        tool_result_value=0.2003,
    )
    graph = build_graph()
    config = {"configurable": {"thread_id": "verify-graph-pass"}}

    graph.invoke({"question": "ROE 是多少？"}, config=config)

    snapshot = graph.get_state(config)
    state = snapshot.values
    assert counts == {"retrieve": 1, "act": 1, "answer": 1}
    assert state["verify_passed"] is True
    assert state["verify_errors"] == []
    assert state["retry_count"] == 0
    assert not snapshot.next


def test_graph_verify_failure_retries_act_and_terminates(monkeypatch):
    """答案数字无依据时触发回到 act 重试，2 次后终止。"""
    counts = _install_verify_graph_stubs(
        monkeypatch,
        answer_text="ROE 为 12.3%。",
        tool_result_value=0.2003,
    )
    graph = build_graph()
    config = {"configurable": {"thread_id": "verify-graph-fail"}}

    graph.invoke({"question": "ROE 是多少？"}, config=config)

    snapshot = graph.get_state(config)
    state = snapshot.values
    assert counts == {"retrieve": 1, "act": 3, "answer": 3}
    assert state["verify_passed"] is False
    assert state["verify_errors"] == [
        NUMBER_ERROR_TEMPLATE.format(raw="12.3%")
    ]
    assert state["retry_target"] == "act"
    assert state["retry_count"] == 2
    # prepare_retry 清空上一轮 tool_results，最终只保留最后一次 act 的结果。
    assert len(state["tool_results"]) == 1
    assert not snapshot.next


# ---------------------------------------------------------------------------
# 引用校验
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    ("answer", "expected"),
    [
        ("ROE 为 20% [1]", [1]),
        ("营收增长 [1][3]，毛利率 [1]", [1, 3]),
        ("见 [2, 4]", [2, 4]),
        ("见 [2，4]", [2, 4]),
        ("无引用", []),
        ("[说明]", []),
        ("区间 [1-3]", []),
        ("", []),
        (None, []),
    ],
    ids=[
        "single",
        "multiple-and-dedup",
        "comma",
        "chinese-comma",
        "no-citation",
        "non-numeric-bracket",
        "range-not-supported",
        "empty",
        "none",
    ],
)
def test_extract_citation_indices(answer, expected):
    """提取引用编号：支持单编号/多编号/逗号写法并去重，忽略非引用方括号。"""
    assert _extract_citation_indices(answer) == expected


def _citation_state(
    *,
    answer: str,
    citations=None,
    docs=None,
) -> dict:
    """构造带答案、引用列表与检索片段的测试状态。"""
    return {
        "question": "中国神华 2025 年营收多少？",
        "answer": answer,
        "citations": citations if citations is not None else [],
        "docs": docs if docs is not None else [],
    }


def test_check_citations_passes_when_citation_locations_exist_in_docs():
    """引用编号在范围内且 doc_id/page 真实存在于 docs 时通过。"""
    docs = [
        {"doc_id": "doc-1", "page": 1, "text": "片段1"},
        {"doc_id": "doc-1", "page": 2, "text": "片段2"},
    ]
    citations = [
        {"doc_id": "doc-1", "page": 1},
        {"doc_id": "doc-1", "page": 2},
    ]
    state = _citation_state(
        answer="结论一 [1]，结论二 [1][2]。",
        citations=citations,
        docs=docs,
    )

    assert _check_citations(state) == []


def test_check_citations_rejects_out_of_range_index():
    """引用编号超出 citations 数量时返回越界错误。"""
    state = _citation_state(
        answer="结论 [3]。",
        citations=[{"doc_id": "doc-1", "page": 1}],
        docs=[{"doc_id": "doc-1", "page": 1, "text": "片段"}],
    )

    assert _check_citations(state) == [
        CITATION_OUT_OF_RANGE_TEMPLATE.format(index=3, total=1)
    ]


def test_check_citations_rejects_citation_not_in_retrieved_docs():
    """引用存在但对应 (doc_id, page) 不在本次 docs 中时拦截。"""
    state = _citation_state(
        answer="结论 [1]。",
        citations=[{"doc_id": "doc-1", "page": 9}],
        docs=[{"doc_id": "doc-1", "page": 1, "text": "片段"}],
    )

    assert _check_citations(state) == [
        CITATION_NOT_IN_DOCS_TEMPLATE.format(
            index=1,
            doc_id="doc-1",
            page=9,
        )
    ]


@pytest.mark.parametrize(
    "citation",
    [
        {"doc_id": None, "page": 1},
        {"doc_id": "", "page": 1},
        {"doc_id": "doc-1", "page": None},
        {"doc_id": "doc-1", "page": ""},
        {"doc_id": "doc-1"},
        "not-a-dict",
    ],
    ids=[
        "doc-id-none",
        "doc-id-empty",
        "page-none",
        "page-empty",
        "page-missing",
        "not-dict",
    ],
)
def test_check_citations_rejects_invalid_citation_metadata(citation):
    """引用记录缺少有效 doc_id/page 时返回元数据错误。"""
    state = _citation_state(
        answer="结论 [1]。",
        citations=[citation],
        docs=[{"doc_id": "doc-1", "page": 1, "text": "片段"}],
    )

    assert _check_citations(state) == [
        CITATION_INVALID_METADATA_TEMPLATE.format(index=1)
    ]


def test_check_citations_deduplicates_repeated_invalid_index_and_keeps_order():
    """重复无效引用只报一次，多个不同无效引用按出现顺序报告。"""
    state = _citation_state(
        answer="先看 [5]，再看 [5]，最后 [0]。",
        citations=[{"doc_id": "doc-1", "page": 1}],
        docs=[{"doc_id": "doc-1", "page": 1, "text": "片段"}],
    )

    assert _check_citations(state) == [
        CITATION_OUT_OF_RANGE_TEMPLATE.format(index=5, total=1),
        CITATION_OUT_OF_RANGE_TEMPLATE.format(index=0, total=1),
    ]


@pytest.mark.parametrize(
    "state",
    [
        {},
        {"answer": ""},
        {"answer": "没有引用标记的结论。"},
        {"answer": "[说明] 不是引用。"},
        {"answer": None},
    ],
    ids=["missing", "empty", "no-marker", "non-numeric-bracket", "none-answer"],
)
def test_check_citations_returns_empty_without_citation_markers(state):
    """答案缺失/为空/没有数字引用标记时引用校验通过。"""
    assert _check_citations(state) == []


def test_check_citations_handles_empty_citations_with_marker():
    """答案有引用标记但 citations 为空时按越界拦截。"""
    state = _citation_state(answer="结论 [1]。", citations=[], docs=[])

    assert _check_citations(state) == [
        CITATION_OUT_OF_RANGE_TEMPLATE.format(index=1, total=0)
    ]


def test_verify_entry_citation_failure_targets_retrieve():
    """引用失败时 verify 返回失败并指定重试目标为 retrieve。"""
    state = {
        "question": "ROE 是多少？",
        "answer": "ROE 为 20.03% [3]。",
        "tool_results": [
            {
                "tool": "calc_metrics",
                "status": "ok",
                "result": {"roe": 0.2003},
            }
        ],
        "citations": [{"doc_id": "doc-1", "page": 1}],
        "docs": [{"doc_id": "doc-1", "page": 1, "text": "年报原文"}],
    }

    assert verify(state) == {
        "verify_passed": False,
        "verify_errors": [
            CITATION_OUT_OF_RANGE_TEMPLATE.format(index=3, total=1)
        ],
        "retry_target": "retrieve",
    }


def test_verify_entry_prefers_retrieve_when_number_and_citation_both_fail():
    """数字错误与引用错误同时存在时优先回 retrieve（后续仍会经过 act）。"""
    state = {
        "question": "ROE 是多少？",
        "answer": "ROE 为 12.3% [3]。",
        "tool_results": [
            {
                "tool": "calc_metrics",
                "status": "ok",
                "result": {"roe": 0.2003},
            }
        ],
        "citations": [{"doc_id": "doc-1", "page": 1}],
        "docs": [{"doc_id": "doc-1", "page": 1, "text": "年报原文"}],
    }

    assert verify(state) == {
        "verify_passed": False,
        "verify_errors": [
            NUMBER_ERROR_TEMPLATE.format(raw="12.3%"),
            CITATION_OUT_OF_RANGE_TEMPLATE.format(index=3, total=1),
        ],
        "retry_target": "retrieve",
    }


def test_graph_verify_citation_failure_retries_retrieve_and_terminates(
    monkeypatch,
):
    """答案引用无效时触发回到 retrieve 重试，2 次后终止。"""
    counts = _install_verify_graph_stubs(
        monkeypatch,
        answer_text="ROE 为 20.03% [5]。",
        tool_result_value=0.2003,
    )
    graph = build_graph()
    config = {"configurable": {"thread_id": "verify-graph-citation"}}

    graph.invoke({"question": "ROE 是多少？"}, config=config)

    snapshot = graph.get_state(config)
    state = snapshot.values
    # 每次 retrieve 之后都会继续经过 act / answer，共 3 轮尝试。
    assert counts == {"retrieve": 3, "act": 3, "answer": 3}
    assert state["verify_passed"] is False
    assert state["verify_errors"] == [
        CITATION_OUT_OF_RANGE_TEMPLATE.format(index=5, total=1)
    ]
    assert state["retry_target"] == "retrieve"
    assert state["retry_count"] == 2
    # prepare_retry 回到 retrieve 时会清空上一轮 docs/citations。
    assert len(state["docs"]) == 1
    assert len(state["citations"]) == 1
    assert not snapshot.next


# ---------------------------------------------------------------------------
# 年报表格语境与派生百分点差值
# ---------------------------------------------------------------------------

def test_signed_value_keeps_direction_sign_before_unit_scaling():
    """signed_value 保留方向词符号且不做单位换算，normalized 仍按单位缩放。"""
    text = (
        "同比下降 1.2%，营收 2,949.16 亿元，"
        "毛利率提升 2.5 个百分点，净利润 -1.2 亿元"
    )

    claims = _extract_raw_claims(text)

    assert [claim["value"] for claim in claims] == pytest.approx(
        [1.2, 2949.16, 2.5, -1.2]
    )
    assert [claim["signed_value"] for claim in claims] == pytest.approx(
        [-1.2, 2949.16, 2.5, -1.2]
    )
    assert [claim["normalized"] for claim in claims] == pytest.approx(
        [-0.012, 294_916_000_000.0, 0.025, -120_000_000.0]
    )


def test_split_percentage_point_across_newline_is_extracted_as_one_claim():
    """“个”与“百分点”之间只有换行/空白时仍识别为一个百分点数字。"""
    claims = _extract_raw_claims("毛利率同比下降0.79个\n百分点")

    assert len(claims) == 1
    claim = claims[0]
    assert claim["value"] == 0.79
    assert claim["unit"] == "个百分点"
    assert claim["signed_value"] == pytest.approx(-0.79)
    assert claim["normalized"] == pytest.approx(-0.0079)


@pytest.mark.parametrize(
    ("text", "expected_unit", "expected_normalized"),
    [
        ("营业利润 (1.7) 上年", None, -1.7),
        ("营业利润 （1.7） 上年", None, -1.7),
        ("营业利润 (1.7%) 上年", "%", -0.017),
    ],
)
def test_parenthesized_decimal_is_parsed_as_negative(
    text,
    expected_unit,
    expected_normalized,
):
    """检索原文中，表格括号包裹的小数/千分位数字按负值处理。"""
    claims = _extract_raw_claims(text, interpret_parentheses_negative=True)

    assert len(claims) == 1
    claim = claims[0]
    assert claim["value"] == pytest.approx(-1.7)
    assert claim["signed_value"] == pytest.approx(-1.7)
    assert claim["unit"] == expected_unit
    assert claim["normalized"] == pytest.approx(expected_normalized)


def test_parenthesized_integer_ordinal_is_not_parsed_as_negative():
    """正文章节序号“（1）”没有小数/千分位，不会被当成负数。"""
    claims = _extract_raw_claims(
        "（1）主营业务分行业情况",
        interpret_parentheses_negative=True,
    )

    assert all(claim["normalized"] >= 0 for claim in claims)


def test_answer_parentheses_are_not_treated_as_negative_by_default():
    """答案正文中的解释性括号金额（如 294,916百万元）不会被当成负数。"""
    claims = _extract_raw_claims("营业收入2949.16亿元（294,916百万元）")

    assert [claim["signed_value"] for claim in claims] == pytest.approx(
        [2949.16, 294916.0]
    )
    assert claims[1]["normalized"] == pytest.approx(294_916_000_000.0)


def test_repair_split_percentage_points_for_real_table_fragments():
    """真实年报表格拆行片段修复后保留其他数字，并能提取百分点归一化值。"""
    e01_text = (
        "加权平均净资产收益率 12.76 13.55 14.04 下降0.79个 14.52 14.88\n"
        "(%) 百分点"
    )
    e04_text = (
        "增加0.19个\n"
        "加权平均净资产收益率（%） 15.90 15.71 15.71 13.52\n"
        "百分点"
    )

    repaired_e01 = _repair_split_percentage_points(e01_text)
    repaired_e04 = _repair_split_percentage_points(e04_text)

    assert "下降0.79个百分点" in repaired_e01
    assert "12.76" in repaired_e01
    assert "14.52" in repaired_e01
    assert "增加0.19个百分点" in repaired_e04

    e01_numbers = _collect_docs_numbers([{"text": e01_text}])
    e04_numbers = _collect_docs_numbers([{"text": e04_text}])
    assert -0.0079 in [round(value, 6) for value in e01_numbers]
    assert 0.0019 in [round(value, 6) for value in e04_numbers]
    assert 15.90 in [round(value, 6) for value in e04_numbers]


def test_collect_allowed_unitless_signed_values_extracts_only_bare_numbers():
    """无单位回退集合只收集原文/问题中不带单位的带符号未换算值。"""
    state = {
        "question": "PE 小于 20",
        "docs": [
            {
                "text": (
                    "加权平均净资产收益率（%） 15.90 同比 (1.7) "
                    "营业收入 2,949.16 亿元 毛利率提升 2.5 个百分点"
                )
            }
        ],
    }

    values = _collect_allowed_unitless_signed_values(state)

    assert sorted(values) == pytest.approx(sorted({15.90, -1.7, 20.0}))
    assert 0.159 not in values
    assert 2949.16 not in values
    assert 0.025 not in values


def test_check_numbers_matches_table_header_units_by_bare_number_fallback():
    """答案带单位、原文表头带单位而数值为裸数字时可以通过回退匹配。"""
    state = {
        "question": "中国神华 2025 年毛利率、产量和研发投入是多少？",
        "answer": (
            "毛利率 15.90%，商品煤产量 332.1百万吨，"
            "研发投入 4,124,287千元，ROE 12.76%。"
        ),
        "tool_results": [],
        "docs": [
            {"text": "加权平均净资产收益率（%） 15.90 15.71 15.71 13.52"},
            {"text": "煤炭 百万吨 332.1 430.9 23.4 (1.7) (6.4)"},
            {"text": "单位：千元 币种：人民币 4,124,287 2,645,419"},
            {"text": "加权平均净资产收益率 12.76 13.55 14.04"},
        ],
    }

    assert _check_numbers(state) == []


def test_check_numbers_matches_parenthesized_negative_with_direction_word():
    """表格括号负数匹配“同比下降”，但不匹配“同比增长”。"""
    docs = [{"text": "煤炭 百万吨 332.1 (1.7) 430.9 (6.4)"}]
    matched = {
        "question": "煤炭产量同比情况如何？",
        "answer": "煤炭产量同比下降1.7%，销量同比下降6.4%。",
        "tool_results": [],
        "docs": docs,
    }
    mismatched = {
        "question": "煤炭产量同比情况如何？",
        "answer": "煤炭产量同比增长1.7%。",
        "tool_results": [],
        "docs": docs,
    }

    assert _check_numbers(matched) == []
    assert _check_numbers(mismatched) == [
        NUMBER_ERROR_TEMPLATE.format(raw="1.7%")
    ]


def test_check_numbers_matches_split_percentage_point_from_table_fragment():
    """真实表格拆行的“个百分点”片段修复后能匹配答案中的百分点数字。"""
    state = {
        "question": "中国神华 ROE 同比变化？",
        "answer": (
            "加权平均净资产收益率同比下降0.79个百分点，"
            "扣除非经常性损益后的加权平均净资产收益率同比下降2.87个百分点。"
        ),
        "tool_results": [],
        "docs": [
            {
                "text": (
                    "加权平均净资产收益率 12.76 13.55 14.04 "
                    "下降0.79个 14.52 14.88\n(%) 百分点\n"
                    "扣除非经常性损益后的 11.73 14.60 14.39 "
                    "下降2.87个 15.80 15.67\n"
                    "加权平均净资产收益率 百分点"
                )
            }
        ],
    }

    assert _check_numbers(state) == []


def test_check_numbers_bare_number_fallback_requires_unitless_source():
    """来源数字带显式单位时不走无单位回退，避免跨单位误匹配。"""
    state = {
        "question": "毛利率是多少？",
        "answer": "毛利率为 15.90%。",
        "tool_results": [],
        "docs": [{"text": "毛利率 15.90 亿元"}],
    }

    assert _check_numbers(state) == [
        NUMBER_ERROR_TEMPLATE.format(raw="15.90%")
    ]


def test_check_numbers_accepts_derived_percentage_point_difference():
    """两个已核实百分数的差值可支撑同一答案中的百分点数字。"""
    state = {
        "question": "对比宁德时代 2025 年营业收入同比和净利润同比，哪个增速更高？",
        "answer": (
            "2025 年宁德时代营业收入同比增长 17.04%，"
            "归母净利润同比增长 42.28%。净利润同比增速更高，"
            "较营业收入同比增速高 25.24 个百分点。"
        ),
        "tool_results": [
            {
                "tool": "calc_metrics",
                "status": "ok",
                "result": {"revenue_yoy": 0.1704, "profit_yoy": 0.4228},
            }
        ],
    }

    assert _check_numbers(state) == []


def test_check_numbers_rejects_wrong_derived_percentage_point_difference():
    """差值算错时仍按无依据拦截。"""
    state = {
        "question": "对比宁德时代营收同比和净利润同比增速。",
        "answer": (
            "营业收入同比增长 17.04%，净利润同比增长 42.28%，"
            "净利润同比增速高 30 个百分点。"
        ),
        "tool_results": [
            {
                "tool": "calc_metrics",
                "status": "ok",
                "result": {"revenue_yoy": 0.1704, "profit_yoy": 0.4228},
            }
        ],
    }

    assert _check_numbers(state) == [
        NUMBER_ERROR_TEMPLATE.format(raw="30 个百分点")
    ]


def test_check_numbers_derived_requires_grounded_operands():
    """操作数本身未核实或只有一个已核实百分数时不放行派生差值。"""
    state = {
        "question": "对比宁德时代营收同比和净利润同比增速。",
        "answer": (
            "营业收入同比增长 17.04%，净利润同比增长 50.00%，"
            "净利润同比增速高 32.96 个百分点。"
        ),
        "tool_results": [
            {
                "tool": "calc_metrics",
                "status": "ok",
                "result": {"revenue_yoy": 0.1704},
            }
        ],
    }

    assert _check_numbers(state) == [
        NUMBER_ERROR_TEMPLATE.format(raw="50.00%"),
        NUMBER_ERROR_TEMPLATE.format(raw="32.96 个百分点"),
    ]


def test_check_numbers_derived_only_applies_to_percentage_point_unit():
    """派生差值规则只适用于百分点单位，不适用于 % 或其它单位。"""
    state = {
        "question": "对比宁德时代营收同比和净利润同比增速。",
        "answer": (
            "营业收入同比增长 17.04%，净利润同比增长 42.28%，"
            "净利润同比高出 25.24%。"
        ),
        "tool_results": [
            {
                "tool": "calc_metrics",
                "status": "ok",
                "result": {"revenue_yoy": 0.1704, "profit_yoy": 0.4228},
            }
        ],
    }

    assert _check_numbers(state) == [
        NUMBER_ERROR_TEMPLATE.format(raw="25.24%")
    ]


def test_loss_context_converts_positive_magnitude_to_negative():
    """同一子句出现“亏损”且无方向词时，亏损额正数幅度按负值处理。"""
    claims = _extract_raw_claims(
        "净亏损额由2024年的85.92亿元收窄至2025年的64.20亿元"
    )

    assert [claim["signed_value"] for claim in claims] == pytest.approx(
        [-85.92, -64.20]
    )


def test_loss_context_does_not_cross_clause_delimiter():
    """“亏损”位于前一个逗号子句时，不影响后面的正数营业收入。"""
    claims = _extract_raw_claims("公司2024年亏损，2025年营业收入 100亿元")

    assert len(claims) == 1
    assert claims[0]["signed_value"] == pytest.approx(100.0)


def test_check_numbers_accepts_loss_magnitude_and_derived_amount_difference():
    """亏损额正数幅度匹配负向净利润，同单位金额差值匹配“亏损减少”金额。"""
    state = {
        "question": (
            "分析隆基绿能 2025 年的盈利能力、成长性与估值，并说明其盈亏情况。"
        ),
        "answer": (
            "2025年隆基绿能处于亏损状态，营业收入703.47亿元，"
            "净利润-64.20亿元。净亏损额由2024年的85.92亿元收窄至2025年的"
            "64.20亿元，亏损减少约21.73亿元。"
        ),
        "tool_results": [
            {
                "tool": "get_financials",
                "status": "ok",
                "result": {
                    "revenue": 70_347_049_950.42,
                    "net_profit": -6_419_556_843.85,
                    "net_profit_prior": -8_592_102_400.42,
                },
            }
        ],
        "docs": [],
    }

    assert _check_numbers(state) == []


def test_check_numbers_rejects_wrong_derived_amount_difference():
    """万元/亿元等金额差值算错时仍按无依据拦截。"""
    state = {
        "question": "隆基绿能 2025 年亏损变化？",
        "answer": (
            "净亏损额由2024年的85.92亿元收窄至2025年的64.20亿元，"
            "亏损减少约30亿元。"
        ),
        "tool_results": [
            {
                "tool": "get_financials",
                "status": "ok",
                "result": {
                    "net_profit": -6_419_556_843.85,
                    "net_profit_prior": -8_592_102_400.42,
                },
            }
        ],
        "docs": [],
    }

    assert _check_numbers(state) == [
        NUMBER_ERROR_TEMPLATE.format(raw="30亿元")
    ]


def test_check_numbers_derived_amount_requires_same_unit():
    """金额派生差值要求操作数与待校验数字为同一单位。"""
    state = {
        "question": "隆基绿能 2025 年亏损变化？",
        "answer": (
            "净亏损额由2024年的85.92亿元收窄至2025年的64.20亿元，"
            "亏损减少约21.73万元。"
        ),
        "tool_results": [
            {
                "tool": "get_financials",
                "status": "ok",
                "result": {
                    "net_profit": -6_419_556_843.85,
                    "net_profit_prior": -8_592_102_400.42,
                },
            }
        ],
        "docs": [],
    }

    assert _check_numbers(state) == [
        NUMBER_ERROR_TEMPLATE.format(raw="21.73万元")
    ]


def test_claim_precision_step_reflects_written_decimals():
    """precision_step 为答案书写最后一位的一半，展示单位下计算。"""
    claims = _extract_raw_claims(
        "PB 0.18倍，ROE 12.76%，营收 2,949.16 亿元，产量 1,234吨"
    )

    assert [claim["precision_step"] for claim in claims] == pytest.approx(
        [0.005, 0.005, 0.005, 0.5]
    )


@pytest.mark.parametrize(
    "answer",
    ["PB 为 0.18 倍。", "PB 为 0.1849 倍。"],
    ids=["two-decimals", "four-decimals"],
)
def test_check_numbers_accepts_answer_rounded_within_written_precision(answer):
    """答案按两位或四位小数合理四舍五入时均能匹配工具结果 PB=0.184902。"""
    state = {
        "question": "中芯国际 PB 是多少？",
        "answer": answer,
        "tool_results": [
            {
                "tool": "calc_metrics",
                "status": "ok",
                "result": {"pb": {"value": 0.184902475}},
            }
        ],
    }

    assert _check_numbers(state) == []


@pytest.mark.parametrize(
    ("answer", "expected_raw"),
    [
        ("PB 为 0.19 倍。", "0.19 倍"),
        ("PB 为 0.20 倍。", "0.20 倍"),
        ("PB 为 0.17 倍。", "0.17 倍"),
    ],
    ids=["too-high-by-0.0051", "too-high-by-0.0151", "too-low-by-0.0149"],
)
def test_check_numbers_rejects_rounding_outside_written_half_step(
    answer,
    expected_raw,
):
    """超出答案最后一位半步范围的数字仍按无依据拦截。"""
    state = {
        "question": "中芯国际 PB 是多少？",
        "answer": answer,
        "tool_results": [
            {
                "tool": "calc_metrics",
                "status": "ok",
                "result": {"pb": {"value": 0.184902475}},
            }
        ],
    }

    assert _check_numbers(state) == [
        NUMBER_ERROR_TEMPLATE.format(raw=expected_raw)
    ]


def test_check_numbers_precision_tolerance_does_not_relax_relative_tolerance():
    """整数百分比按 0.5 个百分点舍入，36% 与 35.0781% 的偏差仍超过半步。"""
    state = {
        "question": "毛利率是多少？",
        "answer": "毛利率为 36%。",
        "tool_results": [
            {
                "tool": "calc_metrics",
                "status": "ok",
                "result": {"gross_margin": 0.350781},
            }
        ],
    }

    assert _check_numbers(state) == [
        NUMBER_ERROR_TEMPLATE.format(raw="36%")
    ]


def test_check_numbers_does_not_treat_answer_parentheses_as_negative():
    """答案中括号补充的等价金额仍按正向数字匹配工具结果。"""
    state = {
        "question": "中国神华 2025 年营业收入和净利润是多少？",
        "answer": (
            "营业收入2949.16亿元（294,916百万元），"
            "归母净利润528.49亿元（52,849百万元）。"
        ),
        "tool_results": [
            {
                "tool": "get_financials",
                "status": "ok",
                "result": {
                    "revenue": 294_916_000_000.0,
                    "net_profit": 52_849_000_000.0,
                },
            }
        ],
        "docs": [],
    }

    assert _check_numbers(state) == []


def test_collect_docs_numbers_applies_table_unit_declaration():
    """原文含“单位：千元”时，表头后的裸数字同时提供按千元换算的候选值。"""
    docs = [
        {
            "text": (
                "主要会计数据\n"
                "单位：千元 币种：人民币\n"
                "营业收入 67,323,192 57,795,570 16.5\n"
                "归属于上市公司股东的扣除非经常性损益的净利润 "
                "4,124,287 2,645,419 55.9\n"
            )
        }
    ]

    numbers = _collect_docs_numbers(docs)

    assert 67_323_192_000.0 in numbers
    assert 4_124_287_000.0 in numbers
    # 原始归一化值仍保留，不影响原文直接引用。
    assert 67_323_192.0 in numbers
    assert 4_124_287.0 in numbers


def test_check_numbers_matches_converted_amount_with_table_unit_declaration():
    """原文千元表头换算成亿元展示的正确答案可以匹配。"""
    state = {
        "question": "中芯国际 2025 年扣非归母净利润是多少？",
        "answer": "扣非归母净利润为41.24亿元。",
        "tool_results": [],
        "docs": [
            {
                "text": (
                    "单位：千元 币种：人民币\n"
                    "归属于上市公司股东的扣除非经常性损益的净利润 "
                    "4,124,287 2,645,419\n"
                )
            }
        ],
    }

    assert _check_numbers(state) == []


def test_check_numbers_keeps_unit_conversion_error_blocked():
    """千元/百万元换算数量级写错时（如 512.016亿元）仍按无依据拦截。"""
    state = {
        "question": "中国神华 2025 年权益是多少？",
        "answer": "权益512.016亿元。",
        "tool_results": [
            {
                "tool": "get_financials",
                "status": "ok",
                "result": {"equity": 512_016_000_000.0},
            }
        ],
        "docs": [],
    }

    assert _check_numbers(state) == [
        NUMBER_ERROR_TEMPLATE.format(raw="512.016亿元")
    ]


def test_verify_does_not_treat_long_term_memory_as_number_evidence():
    """长期记忆中的旧数字不能作为本轮数字依据：未出现在本轮证据时被拦截。"""
    state = {
        "question": "中国神华 2025 年 ROE 是多少？",
        "answer": "ROE 为 12.3%。",
        "long_term_memory": (
            "历史分析摘要：\n"
            "- 中国神华(601088) 2025-12-31：结论：ROE 为 12.3%。"
        ),
        "tool_results": [
            {
                "tool": "calc_metrics",
                "status": "ok",
                "result": {"roe": {"value": 0.2003}},
            }
        ],
        "docs": [],
    }

    result = verify(state)

    assert result["verify_passed"] is False
    assert result["verify_errors"] == [NUMBER_ERROR_TEMPLATE.format(raw="12.3%")]
    assert result["retry_target"] == "act"


def _series_tool_result() -> dict:
    """构造 calc_metrics_series 工具结果，模拟有缺失期的多年度 ROE 序列。"""
    return {
        "code": "601088",
        "company_name": "中国神华",
        "periods": ["2020-12-31", "2021-12-31", "2022-12-31"],
        "status": "partial",
        "metrics": {
            "roe": {
                "formula": "net_profit / equity",
                "unit": "ratio",
                "status": "partial",
                "points": [
                    {"period": "2020-12-31", "value": 0.1, "status": "ok", "reason": None},
                    {"period": "2021-12-31", "value": 0.12, "status": "ok", "reason": None},
                    {
                        "period": "2022-12-31",
                        "value": None,
                        "status": "missing",
                        "reason": "financial_report 中不存在 601088 在 2022-12-31 的报告期数据",
                    },
                ],
                "start": {"period": "2020-12-31", "value": 0.1},
                "end": {"period": "2021-12-31", "value": 0.12},
                "change": 0.02,
                "direction": "up",
                "avg": 0.11,
                "high": {"period": "2021-12-31", "value": 0.12},
                "low": {"period": "2020-12-31", "value": 0.1},
                "CAGR": 0.2,
                "CAGR_reason": None,
                "missing_periods": ["2022-12-31"],
                "issues": ["以下报告期指标缺失或不可计算：2022-12-31"],
            }
        },
    }


def test_verify_accepts_numbers_from_calc_metrics_series_result():
    """趋势工具结果中的年度值、变化、均值与 CAGR 均可作为答案数字依据。"""
    state = {
        "question": "分析中国神华 2020-2022 年 ROE 趋势",
        "answer": (
            "2020 年 ROE 为 10.00%，2021 年 ROE 为 12.00%，"
            "上升 2.00 个百分点，均值 11.00%，CAGR 为 20.00%；"
            "2022 年 ROE 数据缺失，不可计算。"
        ),
        "tool_results": [
            {
                "tool": "calc_metrics_series",
                "status": "ok",
                "result": _series_tool_result(),
            }
        ],
        "docs": [],
    }

    assert _check_numbers(state) == []
    assert verify(state)["verify_passed"] is True


@pytest.mark.parametrize(
    ("answer", "raw"),
    [
        ("2022 年 ROE 为 5.00%。", "5.00%"),
        ("2021 年 ROE 为 15.00%。", "15.00%"),
        ("CAGR 为 25.00%。", "25.00%"),
        ("2022 年 ROE 为 0.00%。", "0.00%"),
    ],
    ids=["missing-year-value", "wrong-year-value", "wrong-cagr", "missing-year-zero"],
)
def test_verify_rejects_fabricated_or_zero_filled_series_numbers(answer, raw):
    """编造某年数值、CAGR，或把缺失年补成 0 都会被校验拦截。"""
    state = {
        "question": "分析中国神华 2020-2022 年 ROE 趋势",
        "answer": answer,
        "tool_results": [
            {
                "tool": "calc_metrics_series",
                "status": "ok",
                "result": _series_tool_result(),
            }
        ],
        "docs": [],
    }

    assert _check_numbers(state) == [NUMBER_ERROR_TEMPLATE.format(raw=raw)]
    assert verify(state)["verify_passed"] is False
    assert verify(state)["retry_target"] == "act"
