"""Router 节点：对用户问题进行意图分类。

路由策略采用“规则优先 + LLM 兜底”：

1. 先用确定性关键词/正则识别明显意图，避免简单问题也消耗 LLM；
2. 规则无法判断时调用统一的 LLM 封装 ``app.llm.invoke_llm`` 进行分类；
3. 无论规则还是 LLM，最终都只输出五类意图之一：
   ``fact`` / ``compare`` / ``analyze`` / ``screen`` / ``backtest``；
4. 任何无法识别、格式错误或 LLM 调用异常的情况，默认落到 ``analyze``，
   保证工作流不会因为分类失败而中断。

本节点只负责写入 ``intent``（以及使用 LLM 时的 ``usage`` 增量），
不修改问题文本，也不执行检索或工具调用。
"""

from __future__ import annotations

import logging
import re
from typing import Any

from app.agent.state import ResearchState
from app.llm import LLMResponse, invoke_llm


logger = logging.getLogger(__name__)

# 允许的意图标签，顺序用于文档展示和测试参数化。
INTENT_LABELS = ("fact", "compare", "analyze", "screen", "backtest")

# 无法分类时的默认意图；与架构设计中“默认 analyze”保持一致。
DEFAULT_INTENT = "analyze"

# 回测/因子策略类关键词。优先于其他规则，避免“回测收益对比”被误判。
_BACKTEST_KEYWORDS = (
    "回测",
    "夏普",
    "最大回撤",
    "净值",
    "调仓",
    "因子",
    "动量策略",
    "策略回测",
)

# 公司/指标对比类关键词。
_COMPARE_KEYWORDS = (
    "对比",
    "比较",
    "区别",
    "差异",
    "相比",
    "谁高",
    "谁低",
    "哪家",
    "哪个更",
    "哪个好",
)

# 条件选股/筛选类关键词。
_SCREEN_KEYWORDS = (
    "筛选",
    "选出",
    "找出",
    "筛出",
    "选股",
    "哪些股票",
    "哪些公司",
    "符合条件",
    "满足条件",
    "排行",
    "排名",
    "股票池",
)

# 条件筛选的常见比较词；需要和“股票/公司”同时出现才判定为 screen。
_SCREEN_FILTER_PATTERN = re.compile(
    r"(大于|小于|高于|低于|不低于|不超过|超过|>=|<=|>|<|≥|≤)"
)

# 综合分析类关键词。
_ANALYZE_KEYWORDS = (
    "分析",
    "评价",
    "评估",
    "解读",
    "怎么看",
    "怎么样",
    "如何看",
    "前景",
    "风险",
    "经营情况",
    "财务状况",
    "投资价值",
    "质量",
    "趋势",
    "走势",
    "历年",
    "近年",
    "变化",
)

# 相对年份区间表达（如“近 3 年”“近5年”），归类为 analyze。
_TREND_PATTERN = re.compile(r"近\s*\d+\s*年")

# 事实查询类关键词（具体数字、时间、是否存在等）。
_FACT_KEYWORDS = (
    "多少",
    "是多少",
    "几",
    "哪一年",
    "什么时候",
    "何时",
    "是否",
    "有没有",
    "占比",
    "同比",
    "环比",
    "增速",
)

# LLM 意图分类 Prompt。当前内嵌在节点中，后续 Prompt 模板化任务会迁移到
# app/agent/prompts/ 统一版本管理。
_CLASSIFY_PROMPT_TEMPLATE = """你是投研分析 Agent 的意图分类器。请根据用户问题判断意图，只输出一个英文标签，不要解释、不要标点。
可选标签：
- fact: 事实查询，例如“中国神华 2025 年营收多少？”
- compare: 公司或指标对比，例如“中国神华和陕西煤业毛利率谁高？”
- analyze: 综合分析，例如“分析一下中国神华的盈利能力”
- screen: 条件选股，例如“找出 ROE 大于 10%、PE 小于 20 的股票”
- backtest: 回测或因子策略，例如“按动量因子做回测”

用户问题：{question}
标签："""


def _normalize_question(value: object) -> str:
    """把 state 中的 question 规范化为非空字符串。

    参数
    ----
    value:
        state 中的原始 question，可能缺失、为 None 或非字符串。

    返回
    ----
    str
        去除首尾空白后的问题文本；缺失或空白时返回空字符串。
    """
    if value is None:
        return ""
    if not isinstance(value, str):
        value = str(value)
    return value.strip()


def _by_rule(question: str) -> str | None:
    """使用确定性规则判断问题意图。

    参数
    ----
    question:
        已经过规范化的非空问题文本。

    返回
    ----
    str | None
        命中规则时返回五类意图之一；未命中时返回 None，由 LLM 兜底。

    说明
    ----
    规则优先级：backtest → compare → screen → analyze → fact。
    这样“回测收益对比”先落入回测，“对比两家公司”先落入对比；
    “ROE 大于 10% 的股票有哪些”可以通过 screen 关键词或
    “股票/公司 + 比较词”命中。
    """
    lowered = question.lower()

    if any(keyword in lowered for keyword in _BACKTEST_KEYWORDS):
        return "backtest"

    if any(keyword in lowered for keyword in _COMPARE_KEYWORDS):
        return "compare"

    if any(keyword in lowered for keyword in _SCREEN_KEYWORDS):
        return "screen"

    if (
        ("股票" in question or "公司" in question)
        and _SCREEN_FILTER_PATTERN.search(question)
    ):
        return "screen"

    if any(keyword in lowered for keyword in _ANALYZE_KEYWORDS):
        return "analyze"

    if _TREND_PATTERN.search(question):
        return "analyze"

    if any(keyword in lowered for keyword in _FACT_KEYWORDS):
        return "fact"

    return None


def _classify_by_llm(question: str) -> LLMResponse:
    """调用 LLM 对问题做兜底意图分类。

    参数
    ----
    question:
        非空问题文本。

    返回
    ----
    LLMResponse
        统一 LLM 封装返回的内容、模型、usage 和耗时信息。

    异常
    ----
    ValueError
        Prompt 为空等参数问题（正常情况下不会出现）。
    RuntimeError
        LLM 配置缺失、网络/限流/超时等调用失败。
    """
    prompt = _CLASSIFY_PROMPT_TEMPLATE.format(question=question)
    return invoke_llm(prompt)


def _parse_intent_label(content: object) -> str | None:
    """从 LLM 返回文本中解析合法意图标签。

    参数
    ----
    content:
        LLM 返回的文本内容，通常应为 ``fact`` 这样的单个标签。

    返回
    ----
    str | None
        解析成功且属于 ``INTENT_LABELS`` 时返回规范化标签；
        否则返回 None，由调用方回退默认意图。

    说明
    ----
    仅接受首个非空行，忽略大小写和常见首尾标点/反引号；
    如果模型输出解释或不在白名单中，一律视为无效，避免把自由文本
    写入 state.intent。
    """
    if not isinstance(content, str):
        return None
    stripped = content.strip()
    if not stripped:
        return None
    first_line = stripped.splitlines()[0].strip().lower()
    normalized = first_line.strip("`'\"“”‘’。.，,：: \t")
    if normalized in INTENT_LABELS:
        return normalized
    return None


def router(state: ResearchState) -> dict[str, Any]:
    """判断问题意图，并返回要写回 ResearchState 的增量字段。

    参数
    ----
    state:
        LangGraph 共享状态；至少读取 ``question``。

    返回
    ----
    dict[str, Any]
        增量状态字典：
        - ``intent``：五类意图之一，无法判断时为 ``analyze``；
        - ``usage``：仅在调用 LLM 且返回了 usage 时附带，供
          ``ResearchState.usage`` 的 ``merge_usage`` 累加。

    说明
    ----
    - 空问题直接返回默认意图，不调用 LLM；
    - 规则命中时不调用 LLM；
    - LLM 异常或输出不合法时记录 warning 并回退 ``analyze``，
      不向 LangGraph 抛异常中断整个工作流。
    """
    question = _normalize_question(state.get("question"))
    if not question:
        return {"intent": DEFAULT_INTENT}

    rule_intent = _by_rule(question)
    if rule_intent is not None:
        return {"intent": rule_intent}

    try:
        response = _classify_by_llm(question)
    except Exception as exc:
        # 意图分类是路由辅助能力，失败时使用默认 analyze 保证主流程继续；
        # invoke_llm 已对错误信息中的密钥脱敏，这里只记录可读信息。
        logger.warning("LLM 意图分类失败，回退默认意图 %s：%s", DEFAULT_INTENT, exc)
        return {"intent": DEFAULT_INTENT}

    intent = _parse_intent_label(response.content) or DEFAULT_INTENT
    update: dict[str, Any] = {"intent": intent}
    if response.usage:
        update["usage"] = dict(response.usage)
    return update


__all__ = [
    "DEFAULT_INTENT",
    "INTENT_LABELS",
    "router",
]
