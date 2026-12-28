"""记忆上下文工具：token 估算、确定性截断与历史文本格式化。

本模块负责会话内记忆的“预算与展示”层：

- 启发式 token 估算与按预算截断文本；
- 从消息历史中排除当前轮，提取之前轮次消息；
- 把滚动摘要与最近对话格式化为注入 compose Prompt 的文本，并硬截断到
  ``HISTORY_TOKEN_BUDGET``。

混合压缩策略（保留最近轮、旧消息摘要、LLM 失败兜底）在 ``app.agent.memory``
中实现，本模块不访问 LLM、数据库或网络。
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

from langchain_core.messages import AIMessage, HumanMessage


# 注入 compose Prompt 的记忆上下文总预算：滚动摘要 + 最近对话。
# 2,000 token 约占常见模型 32k~128k 窗口的很小一部分，为公告片段、
# 工具结果和输出预留足够空间。
HISTORY_TOKEN_BUDGET = 2000

# 保留原文的最近对话轮数上限。
KEEP_RECENT_TURNS = 2

# 滚动摘要允许占用的最大 token 数；超出后确定性截断。
SUMMARY_TOKEN_BUDGET = 600

# 传给摘要 LLM 的“已有摘要 + 新增旧对话”文本上限，防止压缩调用本身
# 消耗过多上下文；模板固定说明和变量标签会额外占用少量 token。
SUMMARY_INPUT_TOKEN_BUDGET = 6000

# 每条消息在正文 token 之外的固定开销（角色、分隔符等）。
MESSAGE_OVERHEAD_TOKENS = 4

# 确定性截断时追加的标记，提示模型和调用方内容已被截断。
TRUNCATION_MARKER = "…（已截断）"


def estimate_tokens(text: str) -> int:
    """按启发式规则估算文本的 token 数。

    参数
    ----
    text:
        待估算的文本；非字符串或空字符串按 0 处理。

    返回
    ----
    int
        估算 token 数：非 ASCII 字符每个按 1 token，ASCII 字符按
        ``ceil(字符数 / 4)`` 计算。中文字符占多数时结果偏保守（偏高），
        适合做上下文预算控制。
    """
    if not isinstance(text, str) or not text:
        return 0

    # 中文等非 ASCII 字符按 1 token，英文按 4 字符约 1 token 估算，结果偏保守。
    non_ascii = sum(1 for char in text if ord(char) > 127)
    ascii_count = len(text) - non_ascii
    return non_ascii + math.ceil(ascii_count / 4)


def _message_content_text(message: Any) -> str:
    """提取消息对象中的文本内容。

    参数
    ----
    message:
        LangChain 消息对象、普通字符串或其他带 ``content`` 属性的对象。

    返回
    ----
    str
        可参与估算/格式化的文本；无法提取时退回 ``str(content)``，
        缺失内容返回空字符串。
    """
    if isinstance(message, str):
        return message

    content = getattr(message, "content", None)
    if isinstance(content, str):
        return content
    if content is None:
        return ""
    return str(content)


def _message_role(message: Any) -> str:
    """返回消息在记忆文本中的角色标签。"""
    if isinstance(message, HumanMessage):
        return "用户"
    if isinstance(message, AIMessage):
        return "助手"
    return "消息"


def estimate_message_tokens(message: Any) -> int:
    """估算单条消息的 token 数（正文 + 固定角色开销）。

    参数
    ----
    message:
        消息对象；为 None 时返回 0。

    返回
    ----
    int
        正文估算 token 数加上 ``MESSAGE_OVERHEAD_TOKENS``。
    """
    if message is None:
        return 0
    return MESSAGE_OVERHEAD_TOKENS + estimate_tokens(
        _message_content_text(message)
    )


def estimate_messages_tokens(messages: Sequence[Any] | None) -> int:
    """估算消息列表的总 token 数。

    参数
    ----
    messages:
        消息序列；为 None 或空序列时返回 0。

    返回
    ----
    int
        所有消息估算 token 数之和。
    """
    if not messages:
        return 0
    return sum(estimate_message_tokens(message) for message in messages)


def _fit_prefix(text: str, max_tokens: int) -> str:
    """取满足 token 预算的最长文本前缀。

    参数
    ----
    text:
        原始文本。
    max_tokens:
        允许的最大估算 token 数。

    返回
    ----
    str
        从开头截取的最长前缀，保证 ``estimate_tokens(结果) <= max_tokens``。

    说明
    ----
    逐字符累加 ASCII/非 ASCII 计数并实时计算估算值，避免依赖二分
    或反复拆分字符串，截断结果精确且确定。
    """
    if max_tokens <= 0 or not text:
        return ""

    # 逐字符累计预算，找到第一个超出预算的位置即返回其前缀，避免二分与重复估算。
    ascii_count = 0
    non_ascii_count = 0
    for index, char in enumerate(text):
        if ord(char) > 127:
            next_non_ascii = non_ascii_count + 1
            next_ascii = ascii_count
        else:
            next_non_ascii = non_ascii_count
            next_ascii = ascii_count + 1

        tokens = next_non_ascii + math.ceil(next_ascii / 4)
        if tokens > max_tokens:
            return text[:index]
        non_ascii_count = next_non_ascii
        ascii_count = next_ascii
    return text


def truncate_text(text: str, max_tokens: int) -> str:
    """按 token 预算确定性截断文本。

    参数
    ----
    text:
        待截断文本；非字符串或空字符串返回空字符串。
    max_tokens:
        最大估算 token 数；小于等于 0 时返回空字符串。

    返回
    ----
    str
        截断后的文本，保证 ``estimate_tokens(结果) <= max_tokens``。
        发生截断时尽量在末尾追加 ``TRUNCATION_MARKER``；若预算连标记
        都放不下，则只保留能容纳的前缀。

    说明
    ----
    本函数不调用 LLM、不抛异常，是摘要失败或摘要超长时的确定性兜底。
    """
    if not isinstance(text, str) or not text or max_tokens <= 0:
        return ""
    if estimate_tokens(text) <= max_tokens:
        return text

    marker_tokens = estimate_tokens(TRUNCATION_MARKER)
    if max_tokens <= marker_tokens:
        return _fit_prefix(text, max_tokens)

    prefix = _fit_prefix(text, max_tokens - marker_tokens)
    return prefix + TRUNCATION_MARKER


def previous_turn_messages(messages: Sequence[Any] | None) -> list[Any]:
    """返回当前轮之前的历史消息列表。

    参数
    ----
    messages:
        共享状态中的消息列表；按时间顺序排列。

    返回
    ----
    list[Any]
        当前轮之前的消息副本。当前轮从最后一条 ``HumanMessage`` 开始，
        其后可能包含 compose 重试产生的草稿 ``AIMessage``，这些属于本轮
        的消息都会被排除；找不到 ``HumanMessage`` 时返回空列表。

    说明
    ----
    graph 的 ``prepare_turn`` 每轮会追加一条 ``HumanMessage``，因此
    “最后一条 HumanMessage”就是当前轮起点。compose 读取历史时用本函数
    排除当前问题与重试草稿，避免把本轮内容当作上文。
    """
    if not messages:
        return []

    items = list(messages)
    index = len(items) - 1
    while index >= 0 and not isinstance(items[index], HumanMessage):
        index -= 1
    if index < 0:
        return []
    return items[:index]


def _format_messages_text(messages: Sequence[Any]) -> str:
    """把消息列表格式化为“角色：内容”的多行文本。

    参数
    ----
    messages:
        消息序列。

    返回
    ----
    str
        每条非空消息一行，例如 ``用户：中国神华营收多少？``；内容为空的
        消息会被跳过。
    """
    lines: list[str] = []
    for message in messages:
        text = _message_content_text(message).strip()
        if not text:
            continue
        lines.append(f"{_message_role(message)}：{text}")
    return "\n".join(lines)


def format_memory_context(
    summary: str | None,
    messages: Sequence[Any] | None,
    *,
    max_tokens: int = HISTORY_TOKEN_BUDGET,
) -> str:
    """把滚动摘要与最近对话格式化为注入 compose Prompt 的文本。

    参数
    ----
    summary:
        会话滚动摘要；为空或非字符串时忽略。
    messages:
        需要展示的最近历史消息（调用方应已排除当前轮）。
    max_tokens:
        记忆上下文允许的最大估算 token 数，默认
        ``HISTORY_TOKEN_BUDGET``。

    返回
    ----
    str
        - 摘要和消息都为空时返回 ``"无"``；
        - 有摘要时包含 ``历史摘要：`` 段落；
        - 有消息时包含 ``最近对话：`` 段落，每行一条消息；
        - 最终结果通过 ``truncate_text`` 硬截断到 ``max_tokens``，
          保证注入 Prompt 的历史上下文绝不超过预算。

    说明
    ----
    本函数只做格式化和确定性截断，不修改传入的消息对象，也不调用 LLM。
    """
    if max_tokens <= 0:
        return ""

    summary_text = summary.strip() if isinstance(summary, str) else ""
    message_lines: list[str] = []
    for message in messages or []:
        text = _message_content_text(message).strip()
        if not text:
            continue
        message_lines.append(f"{_message_role(message)}：{text}")

    sections: list[str] = []
    if summary_text:
        sections.append(f"历史摘要：\n{summary_text}")
    if message_lines:
        sections.append("最近对话：\n" + "\n".join(message_lines))

    if not sections:
        return truncate_text("无", max_tokens)

    return truncate_text("\n\n".join(sections), max_tokens)
