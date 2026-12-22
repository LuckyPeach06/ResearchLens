"""Planner 节点：根据意图拆解任务并选择检索/工具。

Planner 接收 router 写入的 ``intent``，输出结构化计划 ``plan``：
每一步包含执行阶段（``retrieve`` / ``act`` / ``compose``）、要调用的
工具名和选择理由。计划使用工具层真实存在的函数名，避免后续 act 节点
按名称分发时找不到工具。

当前阶段使用“意图 → 固定计划”的确定性映射，方便测试和解释；
后续如果计划需要结合问题实体、股票代码或历史上下文动态生成，可在保持
``PlanStep`` 结构不变的前提下扩展。
"""

from __future__ import annotations

from copy import deepcopy
from typing import Any

from app.agent.nodes.router import DEFAULT_INTENT, INTENT_LABELS
from app.agent.state import PlanStep, ResearchState


# 计划步骤允许的阶段名称。
PLAN_STEP_TYPES = ("retrieve", "act", "compose")

# 工具层当前真实存在的、可被计划引用的工具名。
# 不包含未实现的回测/因子工具，避免计划出现无法执行的工具。
AVAILABLE_TOOL_NAMES = frozenset(
    {
        "search_disclosures",
        "get_financials",
        "calc_metrics",
        "screen_stocks",
    }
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
            "retrieve",
            "search_disclosures",
            "为入选股票补充公告/年报证据（如有需要）",
        ),
        _step(
            "compose",
            None,
            "整理筛选结果、引用和风险提示",
        ),
    ),
    "backtest": (
        _step(
            "compose",
            None,
            "回测/因子工具尚未接入，先说明能力边界并给出可执行的替代建议（如条件筛选）",
        ),
    ),
}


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
        args = item.get("args")
        if args is not None:
            step["args"] = deepcopy(args)
        cloned.append(step)
    return cloned


def plan(state: ResearchState) -> dict[str, Any]:
    """根据 ``state.intent`` 生成结构化执行计划。

    参数
    ----
    state:
        LangGraph 共享状态；读取 ``intent``，缺失或未知时默认按
        ``analyze`` 处理。

    返回
    ----
    dict[str, Any]
        增量状态字典 ``{"plan": [...]}``。计划中每一步包含
        ``step / tool / reason``，且以 ``compose`` 步骤收尾。

    说明
    ----
    - 不修改传入的 state；
    - 每次调用都返回全新的列表和字典，避免共享常量被污染；
    - 当前计划只依赖意图，不解析问题实体；后续可在保持计划结构
      兼容的前提下，读取 state.time_scope / state.codes 扩展为动态规划。
    """
    raw_intent = state.get("intent")
    intent = (
        raw_intent.strip().lower()
        if isinstance(raw_intent, str)
        else DEFAULT_INTENT
    )
    if intent not in _INTENT_PLANS:
        intent = DEFAULT_INTENT
    return {"plan": _clone_plan(intent)}


__all__ = [
    "AVAILABLE_TOOL_NAMES",
    "INTENT_LABELS",
    "PLAN_STEP_TYPES",
    "plan",
]
