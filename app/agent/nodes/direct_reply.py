"""范围/合规类问题与显式长期记忆指令的固定回复节点。

当 ``router`` 判定问题属于以下三类之一时，图不会进入
``plan → parse_params → retrieve → act → answer → verify`` 链路，而是
直接进入本节点返回固定文案并结束：

- ``chitchat``：问候、感谢、告别、能力询问；
- ``out_of_scope``：与 A 股投研无关的请求；
- ``restricted``：索要买卖建议、目标价、涨跌预测、荐股等合规红线。

此外，``/chat`` 路由识别到显式“记住/忘记/清空长期记忆”指令时会执行
记忆操作，并把结果文案写入 ``memory_command_reply``；``prepare_turn`` 后的
条件边会直接把本轮送到本节点，此时优先返回该文案并清空字段。

本节点不调用 LLM、不检索、不执行工具、不做数字/引用校验，只写入
``answer``、一条 ``AIMessage`` 与 ``direct_reply=True`` 标记；固定回复同样
经过 checkpointer 写入会话历史，后续追问可以继续正常投研分析。
"""

from __future__ import annotations

from typing import Any

from langchain_core.messages import AIMessage

from app.agent.state import ResearchState

# 三类直接回复的固定文案；措辞避免提供任何投资建议或价格预测。
DIRECT_REPLY_TEMPLATES: dict[str, str] = {
    "chitchat": (
        "你好，我是研镜，专注 A 股财报、公告与投研分析。\n\n"
        "我可以帮你做：诊股分析、条件选股、公司对比、公告检索。\n"
        "例如可以问：「分析中国神华 2025 年的盈利能力」或"
        "「找出 2025 年 ROE 大于 15% 的股票」。"
    ),
    "out_of_scope": (
        "你当前的问题不属于 A 股投研分析范围，我暂时无法回答。\n\n"
        "我可以帮你做：诊股分析、条件选股、公司对比、公告检索。\n"
        "你可以参考首页下方的投研问题分类提问，例如：\n"
        "- 分析中国神华 2025 年的盈利能力\n"
        "- 找出 2025 年 ROE 大于 15% 的股票"
    ),
    "restricted": (
        "抱歉，我不能提供买入/卖出建议、目标价或股价预测。\n\n"
        "我可以继续基于财报和公告帮你分析公司的财务与经营情况，"
        "例如 ROE、毛利率、营收变化、现金流和估值水平。\n"
        "你可以接着问：「那它 2024 年的毛利率是多少？」或"
        "「对比它的 ROE 和 PB」。"
    ),
}

__all__ = [
    "DIRECT_REPLY_TEMPLATES",
    "direct_reply",
]


def direct_reply(state: ResearchState) -> dict[str, Any]:
    """根据 router 判定的范围/合规意图生成固定回复。

    参数
    ----
    state:
        LangGraph 共享状态；读取 ``intent``（应为 ``chitchat`` /
        ``out_of_scope`` / ``restricted`` 之一）。

    返回
    ----
    dict[str, Any]
        增量状态字典：

        - ``answer``：固定回复文案（长期记忆指令优先使用
          ``memory_command_reply``）；未知意图时退回非投研提示；
        - ``messages``：追加一条包含相同文案的 ``AIMessage``，保持会话历史
          完整（下一轮可继续投研对话）；
        - ``direct_reply``：固定为 True，供 API payload 与前端识别
          “固定回复”，隐藏校验徽标与引用区；
        - ``memory_command_reply``：仅处理显式记忆指令时返回空字符串，
          清空输入标记避免下一轮误再次进入固定回复分支。

    说明
    ----
    本节点不访问 LLM、检索、工具或外部服务；``prepare_turn`` 已在本轮
    开始时重置 docs / citations / tool_results / notices 等字段。
    """
    raw_memory_reply = state.get("memory_command_reply")
    if isinstance(raw_memory_reply, str) and raw_memory_reply.strip():
        # 长期记忆指令已在 /chat 路由执行，这里只负责返回文案并清空标记。
        reply = raw_memory_reply.strip()
        return {
            "answer": reply,
            "messages": [AIMessage(content=reply)],
            "direct_reply": True,
            "memory_command_reply": "",
        }

    # 非投研/未知意图统一退回 out_of_scope 文案，避免暴露空白回复。
    intent = state.get("intent")
    template = DIRECT_REPLY_TEMPLATES.get(
        intent if isinstance(intent, str) else "",
        DIRECT_REPLY_TEMPLATES["out_of_scope"],
    )
    return {
        "answer": template,
        "messages": [AIMessage(content=template)],
        "direct_reply": True,
    }
