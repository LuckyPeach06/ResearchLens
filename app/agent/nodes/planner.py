"""Planner 节点：根据意图拆解任务并选择检索/工具。

Planner 接收 router 写入的 ``intent``，输出结构化计划 ``plan``：
每一步包含执行阶段（``retrieve`` / ``act`` / ``compose``）、要调用的
工具名和选择理由。计划使用工具层真实存在的函数名，避免后续 act 节点
按名称分发时找不到工具。

当前实现使用“意图 → 计划”的确定性映射，方便测试和解释；其中
``backtest`` 意图会根据问题是否含回测执行词、是否点名单家公司，动态
选择 ``run_factor_backtest``、``calc_factors`` 或 ``calc_factor_panel``；
非选股/回测类意图若识别为多年度趋势问题，则动态规划为
``retrieve → calc_metrics_series → compose``；其他问题仍使用固定计划。
后续可在保持 ``PlanStep`` 结构不变的前提下继续扩展动态规划。
"""

from __future__ import annotations

import re
from copy import deepcopy
from typing import Any

from app.agent.nodes.params import is_trend_question
from app.agent.nodes.router import DEFAULT_INTENT, INTENT_LABELS
from app.agent.state import PlanStep, ResearchState
from app.data.pool import STOCK_POOL


# 计划步骤允许的阶段名称。
PLAN_STEP_TYPES = ("retrieve", "act", "compose")

# 工具层当前真实存在、可被计划引用的工具名。
AVAILABLE_TOOL_NAMES = frozenset(
    {
        "search_disclosures",
        "get_financials",
        "calc_metrics",
        "calc_metrics_series",
        "screen_stocks",
        "calc_factors",
        "calc_factor_panel",
        "run_factor_backtest",
    }
)

# 触发“执行回测”而不是“查询单期因子”的问法关键词。
# 命中任意一个即调用 run_factor_backtest；否则在 backtest 意图下按
# 是否点名单家公司选择 calc_factors 或 calc_factor_panel。
_BACKTEST_EXECUTION_KEYWORDS = (
    "回测",
    "夏普",
    "最大回撤",
    "净值",
    "调仓",
    "策略",
    "超额收益",
    "基准",
)

# 股票池代码与名称用于判断问题是否点名单家公司。
_STOCK_CODE_RE = re.compile(r"(?<!\d)(\d{6})(?!\d)")
_POOL_CODES = frozenset(item["code"] for item in STOCK_POOL)
_POOL_NAMES = tuple(
    sorted((item["name"] for item in STOCK_POOL), key=len, reverse=True)
)


def _step(step: str, tool: str | None, reason: str) -> PlanStep:
    """构造一个计划步骤字典。

    参数
    ----
    step:
        执行阶段：retrieve / act / compose。
    tool:
        要调用的真实工具名；compose 等不调用工具的步骤传 None。
    reason:
        选择该步骤/工具的中文理由。

    返回
    ----
    PlanStep
        结构化计划步骤。
    """
    return {"step": step, "tool": tool, "reason": reason}


# 各意图对应的固定计划。使用 tuple 保存不可变步骤序列，
# plan() 每次返回全新 dict/list，避免调用方修改全局常量。
_INTENT_PLANS: dict[str, tuple[PlanStep, ...]] = {
    "fact": (
        _step(
            "retrieve",
            "search_disclosures",
            "检索公告/年报原文，为事实回答提供可引用依据",
        ),
        _step(
            "act",
            "get_financials",
            "查询财务原始科目，核对结构化财务数字",
        ),
        _step(
            "act",
            "calc_metrics",
            "按统一口径计算 ROE、毛利率、同比、PE、PB 等指标",
        ),
        _step(
            "compose",
            None,
            "基于检索证据与工具结果生成带引用的答案",
        ),
    ),
    "compare": (
        _step(
            "retrieve",
            "search_disclosures",
            "检索对比公司的公告/年报证据，保证双方信息可追溯",
        ),
        _step(
            "act",
            "get_financials",
            "读取对比公司的财务原始科目",
        ),
        _step(
            "act",
            "calc_metrics",
            "按相同口径计算对比指标，避免口径不一致",
        ),
        _step(
            "compose",
            None,
            "汇总对比结论、引用和风险提示",
        ),
    ),
    "analyze": (
        _step(
            "retrieve",
            "search_disclosures",
            "检索经营讨论、风险因素等公告/年报原文",
        ),
        _step(
            "act",
            "get_financials",
            "读取财务原始科目用于综合分析",
        ),
        _step(
            "act",
            "calc_metrics",
            "计算盈利能力、成长性和估值等核心指标",
        ),
        _step(
            "compose",
            None,
            "综合证据、指标和风险提示生成带引用答案",
        ),
    ),
    "screen": (
        _step(
            "act",
            "screen_stocks",
            "按用户给出的财务/估值条件筛选股票",
        ),
        _step(
            "compose",
            None,
            "整理筛选结果、关键指标与条件说明",
        ),
    ),
    "backtest": (
        _step(
            "act",
            "run_factor_backtest",
            "按因子排序选股并计算回测净值、绩效指标与基准对比",
        ),
        _step(
            "compose",
            None,
            "总结回测结果、基准对比与风险提示",
        ),
    ),
}


def _mentions_single_company(question: str) -> bool:
    """判断问题是否恰好点名股票池中的一家公司。

    参数
    ----
    question:
        规范化后的用户问题文本。

    返回
    ----
    bool
        识别到股票池代码或公司名称且去重后恰好 1 家时为 True；
        未提到公司或提到多家公司时返回 False。
    """
    matched_codes: set[str] = set()
    # 先识别股票池内的 6 位代码，再按公司全称补充；统一用集合去重。
    for match in _STOCK_CODE_RE.finditer(question):
        code = match.group(1)
        if code in _POOL_CODES:
            matched_codes.add(code)
    for item in STOCK_POOL:
        if item["name"] in question:
            matched_codes.add(item["code"])
    return len(matched_codes) == 1


def _build_backtest_plan(state: ResearchState) -> list[PlanStep]:
    """根据问题内容为 backtest 意图生成动态计划。

    规则
    ----
    1. 问题为空或包含回测执行关键词（回测/夏普/最大回撤/净值/调仓/
       策略/超额收益/基准）→ 调用 ``run_factor_backtest``；
    2. 否则若问题点名单家公司 → 调用 ``calc_factors`` 查询该股票因子；
    3. 否则 → 调用 ``calc_factor_panel`` 查询股票池因子面板。

    说明
    ----
    返回的每个步骤都是全新字典，调用方修改不会污染模块常量。
    """
    raw_question = state.get("question")
    question = (
        raw_question.strip()
        if isinstance(raw_question, str) and raw_question.strip()
        else ""
    )
    lowered = question.lower()

    # 空问题或带“回测/夏普/最大回撤”等执行词时，执行完整回测。
    if not question or any(
        keyword in lowered for keyword in _BACKTEST_EXECUTION_KEYWORDS
    ):
        return [
            _step(
                "act",
                "run_factor_backtest",
                "按因子排序选股并计算回测净值、绩效指标与基准对比",
            ),
            _step(
                "compose",
                None,
                "总结回测结果、基准对比与风险提示",
            ),
        ]

    # 没有执行词时按公司范围分流：单公司查因子，多公司/未知查因子面板。
    if _mentions_single_company(question):
        return [
            _step(
                "act",
                "calc_factors",
                "计算指定股票在基准日的动量、价值、质量因子",
            ),
            _step(
                "compose",
                None,
                "解释因子数值、公式与缺失原因",
            ),
        ]

    return [
        _step(
            "act",
            "calc_factor_panel",
            "计算股票池横截面因子及排名",
        ),
        _step(
            "compose",
            None,
            "总结因子排名结果与口径",
        ),
    ]


def _build_trend_plan() -> list[PlanStep]:
    """构造多年度趋势问题的执行计划。

    返回
    ----
    list[PlanStep]
        固定为 ``retrieve → calc_metrics_series → compose``：
        1. 检索公告/年报原文，为趋势解释提供可引用依据；
        2. 调用 calc_metrics_series 计算逐年指标、变化方向与 CAGR；
        3. 汇总趋势、缺失期和引用生成答案。
        每次调用返回全新字典，修改返回值不会污染其他调用。
    """
    return [
        _step(
            "retrieve",
            "search_disclosures",
            "检索多年度公告/年报原文，为趋势结论提供可引用依据",
        ),
        _step(
            "act",
            "calc_metrics_series",
            "计算多年度指标序列、变化方向、均值与 CAGR 等趋势摘要",
        ),
        _step(
            "compose",
            None,
            "按年份整理趋势数据、缺失期与引用，生成带依据的答案",
        ),
    ]


def _clone_plan(intent: str) -> list[PlanStep]:
    """复制指定意图的计划，返回全新的步骤字典列表。

    参数
    ----
    intent:
        已归一化且存在于 ``_INTENT_PLANS`` 中的意图。

    返回
    ----
    list[PlanStep]
        新列表；其中每个元素都是新 dict，调用方修改不会影响模块常量。
        如果步骤携带可选的 ``args`` 字典，会一并做浅拷贝保留下来，
        供后续多公司/多年度的动态计划使用。
    """
    cloned: list[PlanStep] = []
    for item in _INTENT_PLANS[intent]:
        step: PlanStep = {
            "step": item["step"],
            "tool": item["tool"],
            "reason": item["reason"],
        }
        # 复制可选的 args，避免后续节点填充参数时污染模块级计划常量。
        args = item.get("args")
        if args is not None:
            step["args"] = deepcopy(args)
        cloned.append(step)
    return cloned


def plan(state: ResearchState) -> dict[str, Any]:
    """根据 ``state.intent`` 和问题文本生成结构化执行计划。

    参数
    ----
    state:
        LangGraph 共享状态；读取 ``intent`` 与 ``question``，intent 缺失或
        未知时默认按 ``analyze`` 处理。

    返回
    ----
    dict[str, Any]
        增量状态字典 ``{"plan": [...]}``。计划中每一步包含
        ``step / tool / reason``，且以 ``compose`` 步骤收尾。

    说明
    ----
    - 不修改传入的 state；
    - 每次调用都返回全新的列表和字典，避免共享常量被污染；
    - backtest 意图优先走因子/回测动态计划；
    - 其余意图中，识别为多年度趋势的问题改走 retrieve →
      calc_metrics_series → compose，选股意图及普通单期问题保持原计划。
    """
    raw_intent = state.get("intent")
    intent = (
        raw_intent.strip().lower()
        if isinstance(raw_intent, str)
        else DEFAULT_INTENT
    )
    if intent not in _INTENT_PLANS:
        intent = DEFAULT_INTENT
    # 回测意图需要按是否点名单公司/是否执行回测动态选工具。
    if intent == "backtest":
        return {"plan": _build_backtest_plan(state)}
    raw_question = state.get("question")
    question = raw_question.strip() if isinstance(raw_question, str) else ""
    # 趋势问题改走 retrieve → calc_metrics_series → compose；其余走固定计划。
    if question and is_trend_question(question, intent):
        return {"plan": _build_trend_plan()}
    return {"plan": _clone_plan(intent)}


__all__ = [
    "AVAILABLE_TOOL_NAMES",
    "INTENT_LABELS",
    "PLAN_STEP_TYPES",
    "plan",
]
