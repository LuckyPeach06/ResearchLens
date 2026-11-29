"""LangGraph 工作流状态定义。"""

from typing import Annotated, TypedDict

from langgraph.graph.message import add_messages


class ResearchState(TypedDict, total=False):
    """投研工作流的共享状态。

    节点只返回自己更新的字段，LangGraph 会合并。
    """

    messages: Annotated[list, add_messages]
    question: str
    plan: list[str]
    docs: list[dict]
    tool_results: list[dict]
    citations: list[dict]
    answer: str
    trace_id: str
    usage: dict
