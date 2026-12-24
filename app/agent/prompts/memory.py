"""会话记忆压缩使用的 Prompt 模板。

当多轮对话历史超过上下文预算时，更早的消息会被交给 LLM 压缩成滚动
摘要，供后续轮次理解指代、时间口径和用户偏好。模板内容与版本独立保存
于此，便于版本对比和回滚。

当前内置版本
------------
- ``v1``：初始版本，要求保留实体、时间口径、用户偏好、关键结论和带
  单位的重要数字，禁止编造与推测。
"""

from __future__ import annotations

from app.agent.prompts.template import PromptTemplate


# 对话记忆压缩 Prompt 的第一个版本。
# 将已有摘要与新增旧对话合并，输出简洁可复用的中文摘要。
MEMORY_SUMMARY_V1 = PromptTemplate(
    name="memory_summary",
    version="v1",
    description="会话内历史对话滚动摘要 Prompt",
    template="""你是投研分析 Agent 的对话记忆压缩器。请把已有摘要与新增历史对话合并为一段简洁的中文摘要，供后续多轮问答理解上下文使用。

要求：
1. 保留公司名称/股票代码、报告期与时间口径、用户偏好与约束、关键问题、核心结论和带单位的重要数字；
2. 不要编造、不要推测、不要添加对话中没有的信息；
3. 不要输出免责声明、引用列表或推理过程；
4. 控制在 300 字以内；若已有摘要与新增对话冲突，以新增对话为准。

已有摘要：
{existing_summary}

新增历史对话：
{messages_text}

合并摘要：""",
)


__all__ = ["MEMORY_SUMMARY_V1"]
