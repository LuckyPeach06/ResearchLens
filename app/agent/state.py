"""LangGraph 工作流状态定义。"""

from typing import Annotated, TypedDict

from langgraph.graph.message import add_messages


def append_list(old: list, new: list) -> list:
        """列表追加 reducer：用于 docs / tool_results / citations 等累积字段。

        节点返回 {"docs": [doc1]} 时，LangGraph 会调用 append_list(old_docs, [doc1])，
        避免覆盖之前节点写入的文档。
        """
        if old is None:
            old = []
        if new is None:
            return list(old)
        return list(old) + list(new)


def merge_usage(old: dict, new: dict) -> dict:
    """usage 字典累加 reducer：每个节点写入自己的 token/耗时增量。

    old = {"prompt_tokens": 100, "completion_tokens": 20}
    new = {"prompt_tokens": 50, "completion_tokens": 10}
    => {"prompt_tokens": 150, "completion_tokens": 30}
    """
    result = dict(old or {})
    for key, value in (new or {}).items():
        if isinstance(value, (int, float)) and isinstance(result.get(key), (int, float)):
            result[key] = result[key] + value
        else:
            result[key] = value
    return result


class ResearchState(TypedDict, total=False):
    """投研工作流的共享状态。

    节点只返回自己更新的字段，LangGraph 会合并。
    """

    # 写：入口
    # 读：router、planner、compose
    # 增量字段，不覆盖历史，记录用户提出的问题
    messages: Annotated[list, add_messages]

    # 写：入口
    # 读：router、planner、retrieve、compose
    # 用户的原始问题
    question: str

    # 写：入口
    # 读：retrieve、act
    # 股票代码
    code: str

    # 写：router
    # 读：planner
    # 意图分类：fact / compare / analyze / screen / backtest
    intent: str

    # 写：planner
    # 读：retrieve、act、compose、verify
    # 执行步骤列表
    plan: list[dict]

    # 写：retrieve
    # 读：compose、verify、前端
    # 检索到的公告片段和页面引用信息
    docs: Annotated[list[dict], append_list]

    # 写：act
    # 读：compose、verify、前端、评测
    # 检索到的公告片段和页面引用信息
    tool_results: Annotated[list[dict], append_list]

    # 写：retrieve
    # 读：verify、前端
    # 页面引用信息
    citations: Annotated[list[dict], append_list]

    # 写：compose
    # 读：前端、评测
    # 给用户看的答案
    answer: str

    # 写：入口
    # 读：日志、各个节点
    # 一次完整链路
    trace_id: str

    # 写：入口、LLM、工具
    # 读：评测
    # 记录token消耗、耗时
    usage: Annotated[dict, merge_usage]


    
