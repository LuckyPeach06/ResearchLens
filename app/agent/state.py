"""LangGraph 工作流状态定义。

本模块定义投研 Agent 各节点共享的 ``ResearchState``，以及用于列表/字典
累积字段的 reducer。设计原则：

1. **节点只返回增量字段**：每个节点读取需要的字段，返回自己负责更新的
   字段字典，LangGraph 负责把增量合并进共享 State；
2. **需要累积的字段使用 reducer**：消息、检索片段、工具结果、引用和
   usage 不能简单覆盖，分别通过 ``add_messages``、``append_list`` 和
   ``merge_usage`` 合并；
3. **字段职责清晰**：每个字段都标注写入方、读取方和存在原因，避免后续
   节点随意写入或依赖未定义的隐式结构；
4. **total=False**：工作流可以从只含 ``question`` 的最小初始状态启动，
   其余字段由各节点逐步写入，不要求调用方一开始提供所有键。
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Annotated, Any, TypedDict

from langgraph.graph.message import add_messages


def append_list(
    old: list[Any] | None,
    new: list[Any] | None,
) -> list[Any]:
    """列表追加 reducer：把节点新增的列表合并到已有列表后面。

    参数
    ----
    old:
        状态中已有的列表；首次写入可能为 None。
    new:
        当前节点要追加的列表；为 None 或空列表时保持旧值不变。

    返回
    ----
    list[Any]
        合并后的新列表。函数不修改 ``old``，避免多个节点共享同一个
        列表对象时相互污染。

    说明
    ----
    用于 ``docs``、``tool_results``、``citations`` 等需要跨节点累积的字段。
    节点返回 ``{"docs": [doc1]}`` 时，LangGraph 会调用
    ``append_list(old_docs, [doc1])``，不会覆盖之前节点已经写入的数据。
    """
    old_items = list(old) if old else []
    if not new:
        return old_items
    return old_items + list(new)


def merge_usage(
    old: Mapping[str, Any] | None,
    new: Mapping[str, Any] | None,
) -> dict[str, Any]:
    """usage 字典累加 reducer：对数值统计项求和，非数值项覆盖。

    参数
    ----
    old:
        状态中已有的 usage 字典；首次写入可能为 None。
    new:
        当前节点贡献的 usage 增量；为 None 时保持旧值。

    返回
    ----
    dict[str, Any]
        合并后的新字典，不修改 ``old``。

    说明
    ----
    例如两个节点分别贡献 ``{"prompt_tokens": 100, "completion_tokens": 20}``
    和 ``{"prompt_tokens": 50, "completion_tokens": 10}``，最终得到
    ``{"prompt_tokens": 150, "completion_tokens": 30}``。
    布尔值不按数字累加，按普通值覆盖，避免 True/False 被误当 1/0。
    """
    result: dict[str, Any] = dict(old or {})
    for key, value in (new or {}).items():
        old_value = result.get(key)
        if (
            isinstance(value, (int, float))
            and not isinstance(value, bool)
            and isinstance(old_value, (int, float))
            and not isinstance(old_value, bool)
        ):
            result[key] = old_value + value
        else:
            result[key] = value
    return result


class PlanStep(TypedDict):
    """Planner 输出的单个计划步骤。

    属性
    ----
    step:
        计划执行阶段，取值约定为 ``retrieve``、``act`` 或 ``compose``。
    tool:
        该步骤要调用的工具名；不调用工具时（例如 compose 阶段）为 None。
        工具名应与 ``app/tools`` 中真实函数名保持一致。
    reason:
        选择该步骤/工具的理由，用于解释计划并方便后续评测。
    """

    step: str
    tool: str | None
    reason: str


class ResearchState(TypedDict, total=False):
    """投研工作流的共享状态。

    节点只返回自己更新的字段，LangGraph 会按字段的 reducer 合并。
    """

    # 写：入口/API 写入用户消息，compose 写入助手消息
    # 读：router、planner、compose、checkpointer
    # 用 add_messages 累加多轮消息，是短期记忆和上下文的基础。
    messages: Annotated[list[Any], add_messages]

    # 写：入口/API
    # 读：router、planner、retrieve、compose
    # 当前要处理的用户问题；单独保留便于节点直接读取，不必解析消息列表。
    question: str

    # 写：入口/API 或前置解析节点
    # 读：retrieve、act、compose
    # 可选股票代码，用于把检索和工具查询限定在指定公司。
    code: str

    # 写：router
    # 读：planner
    # 意图分类结果：fact / compare / analyze / screen / backtest。
    intent: str

    # 写：planner
    # 读：retrieve、act、compose、verify、前端
    # 结构化执行计划，每一步包含阶段、工具名和选择理由。
    plan: list[PlanStep]

    # 写：retrieve
    # 读：compose、verify、前端
    # 检索到的公告/年报片段，包含 doc_id、page、text、score 等字段。
    docs: Annotated[list[dict[str, Any]], append_list]

    # 写：act
    # 读：compose、verify、前端、评测
    # 工具调用记录与结果，包含工具名、参数、结果/错误、耗时等字段。
    tool_results: Annotated[list[dict[str, Any]], append_list]

    # 写：retrieve（compose/verify 可按需补充或校验）
    # 读：verify、compose、前端
    # 可展示和校验的引用定位信息，如 doc_id、page、company_name、report_year。
    citations: Annotated[list[dict[str, Any]], append_list]

    # 写：compose
    # 读：API/前端、评测
    # 最终给用户看的答案文本。
    answer: str

    # 写：入口/API
    # 读：各节点日志、可观测性记录
    # 串联一次完整请求的链路 ID，便于 Trace 和问题排查。
    trace_id: str

    # 写：入口初始化，LLM/工具节点累加
    # 读：评测、成本统计、可观测性
    # 记录 token 用量、耗时等数值统计，使用 merge_usage 累加。
    usage: Annotated[dict[str, Any], merge_usage]


__all__ = [
    "PlanStep",
    "ResearchState",
    "append_list",
    "merge_usage",
]
