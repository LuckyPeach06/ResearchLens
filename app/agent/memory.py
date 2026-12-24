"""会话内记忆与混合上下文压缩。

本模块负责同一个 LangGraph thread 内的多轮历史管理，不涉及跨会话
持久化。设计目标是在多轮长对话中既保留必要上下文，又让注入 Prompt 的
记忆内容严格受预算约束：

1. **最近对话保留原文**：从新到旧保留最近 ``KEEP_RECENT_TURNS`` 轮
   （一轮从一条 ``HumanMessage`` 开始，直到下一条 ``HumanMessage`` 之前），
   保证追问指代和细节最准确；
2. **更早对话压缩成滚动摘要**：超出预算的更早消息交给 LLM 合并进
   ``memory_summary``，摘要长度受 ``SUMMARY_TOKEN_BUDGET`` 限制；
3. **混合兜底**：摘要 LLM 抛异常、返回非字符串或空白时，退回“已有摘要
   + 旧对话确定性摘录”并截断到摘要预算，保证主流程不中断；
4. **预算内零开销**：历史总 token 未超出 ``HISTORY_TOKEN_BUDGET`` 时直接
   返回原消息与摘要，不调用 LLM。

token 估算采用启发式规则（不依赖额外 tokenizer）：非 ASCII 字符按
1 token/字符，ASCII 字符按 ``ceil(字符数 / 4)``，每条消息额外增加
``MESSAGE_OVERHEAD_TOKENS`` 个 token 作为角色和分隔开销。估算偏保守，
用于控制 Prompt 体积而非精确计费。
"""

from __future__ import annotations

import logging
import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

from langchain_core.messages import AIMessage, HumanMessage

from app.agent.prompts import render_prompt
from app.llm import invoke_llm


logger = logging.getLogger(__name__)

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

__all__ = [
    "HISTORY_TOKEN_BUDGET",
    "KEEP_RECENT_TURNS",
    "MESSAGE_OVERHEAD_TOKENS",
    "SUMMARY_INPUT_TOKEN_BUDGET",
    "SUMMARY_TOKEN_BUDGET",
    "TRUNCATION_MARKER",
    "MemoryCompressionResult",
    "compress_history",
    "estimate_messages_tokens",
    "estimate_tokens",
    "format_memory_context",
    "previous_turn_messages",
    "summarize_messages_with_llm",
    "truncate_text",
]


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


def _split_turns(messages: Sequence[Any]) -> list[list[Any]]:
    """把消息列表按 ``HumanMessage`` 切分为轮次分组。

    参数
    ----
    messages:
        按时间顺序排列的消息列表。

    返回
    ----
    list[list[Any]]
        每个元素是一轮的消息列表：通常以一条 ``HumanMessage`` 开头，
        后跟该轮的 AI 回复。若列表开头存在不属于任何 Human 的消息，
        会单独成组，保证消息不会在压缩时丢失。

    说明
    ----
    切分只创建列表引用，不复制、不修改消息对象。
    """
    turns: list[list[Any]] = []
    current: list[Any] = []
    for message in messages:
        if isinstance(message, HumanMessage):
            if current:
                turns.append(current)
            current = [message]
        else:
            current.append(message)
    if current:
        turns.append(current)
    return turns


def summarize_messages_with_llm(
    existing_summary: str,
    messages_text: str,
) -> str:
    """调用 LLM 合并已有摘要与新增历史对话。

    参数
    ----
    existing_summary:
        已有的滚动摘要；为空时模板中传入 ``"无"``。
    messages_text:
        本次需要压缩的更早对话文本；为空时模板中传入 ``"无"``。

    返回
    ----
    str
        LLM 返回摘要文本去除首尾空白后的结果。

    异常
    ----
    RuntimeError
        透传自 ``app.llm.invoke_llm`` 的配置缺失或模型调用失败。
    ValueError
        模板渲染异常（正常情况下不会出现）。
    """
    normalized_summary = (
        existing_summary.strip() if isinstance(existing_summary, str) else ""
    ) or "无"
    normalized_messages = (
        messages_text.strip() if isinstance(messages_text, str) else ""
    ) or "无"

    prompt = render_prompt(
        "memory_summary",
        existing_summary=normalized_summary,
        messages_text=normalized_messages,
    )
    response = invoke_llm(prompt)
    content = getattr(response, "content", "")
    if not isinstance(content, str):
        content = "" if content is None else str(content)
    return content.strip()


@dataclass(frozen=True)
class MemoryCompressionResult:
    """一次历史压缩的结果。

    属性
    ----
    summary:
        压缩后的滚动摘要；未压缩时保持原摘要。
    recent_messages:
        保留原文的最近消息列表（按时间顺序）。
    removed_messages:
        被压缩进摘要、应从上下文中移除的更早消息列表（按时间顺序）；
        未压缩时为空列表。
    compressed:
        本次是否触发了压缩（超预算为 True）。
    fallback_used:
        是否使用了确定性截断兜底（LLM 异常、返回空或非字符串时为 True）。
    summarized_message_count:
        被合并进摘要的消息数量，等于 ``len(removed_messages)``。
    """

    summary: str
    recent_messages: list[Any]
    removed_messages: list[Any]
    compressed: bool
    fallback_used: bool
    summarized_message_count: int


def _fallback_summary(
    existing_summary: str,
    removed_messages: Sequence[Any],
    max_summary_tokens: int,
) -> str:
    """在摘要 LLM 不可用时构造确定性摘要文本。

    参数
    ----
    existing_summary:
        已有滚动摘要。
    removed_messages:
        需要压缩的更早消息。
    max_summary_tokens:
        摘要最大估算 token 数。

    返回
    ----
    str
        由已有摘要与旧对话文本拼接并截断到预算内的确定性结果，不调用
        LLM、不编造信息。
    """
    parts: list[str] = []
    if existing_summary:
        parts.append(existing_summary)
    transcript = _format_messages_text(removed_messages)
    if transcript:
        parts.append(transcript)
    return truncate_text("\n".join(parts).strip(), max_summary_tokens)


def _select_recent_turns(
    turns: Sequence[list[Any]],
    *,
    recent_turns: int,
    recent_budget: int,
) -> list[list[Any]]:
    """从新到旧选择保留原文的最近轮次。

    参数
    ----
    turns:
        按时间顺序排列的轮次分组。
    recent_turns:
        最多保留的轮数；小于等于 0 时不保留任何轮次。
    recent_budget:
        最近对话允许占用的估算 token 数。

    返回
    ----
    list[list[Any]]
        按时间顺序排列的保留轮次；最新一轮即使单轮超出预算也会保留，
        由后续格式化阶段做硬截断兜底；更早轮次不再加入。
    """
    if recent_turns <= 0 or not turns:
        return []

    kept: list[list[Any]] = []
    kept_tokens = 0
    for turn in reversed(turns):
        if len(kept) >= recent_turns:
            break
        turn_tokens = estimate_messages_tokens(turn)
        if kept and kept_tokens + turn_tokens > recent_budget:
            break
        kept.append(turn)
        kept_tokens += turn_tokens
        if kept_tokens > recent_budget:
            break
    kept.reverse()
    return kept


def compress_history(
    messages: Sequence[Any] | None,
    *,
    summary: str = "",
    max_tokens: int = HISTORY_TOKEN_BUDGET,
    max_summary_tokens: int = SUMMARY_TOKEN_BUDGET,
    recent_turns: int = KEEP_RECENT_TURNS,
    max_input_tokens: int = SUMMARY_INPUT_TOKEN_BUDGET,
    summarizer: Callable[[str, str], str] | None = None,
) -> MemoryCompressionResult:
    """按混合策略压缩会话历史。

    参数
    ----
    messages:
        当前历史消息列表（按时间顺序）；不修改原列表和消息对象。
    summary:
        已有的滚动摘要；首次压缩时为空字符串。
    max_tokens:
        摘要 + 历史消息的总预算，默认 ``HISTORY_TOKEN_BUDGET``。
    max_summary_tokens:
        摘要最大 token 数，默认 ``SUMMARY_TOKEN_BUDGET``。
    recent_turns:
        保留原文的最近轮数，默认 ``KEEP_RECENT_TURNS``。
    max_input_tokens:
        传给摘要器的“已有摘要 + 旧对话”最大 token 数，默认
        ``SUMMARY_INPUT_TOKEN_BUDGET``。
    summarizer:
        可选的摘要函数，签名为
        ``(existing_summary, messages_text) -> str``；为 None 时使用
        ``summarize_messages_with_llm``。测试可注入假函数避免访问真实 LLM。

    返回
    ----
    MemoryCompressionResult
        压缩结果：新摘要、保留的最近消息、被移除的旧消息以及是否压缩/
        是否走了兜底。

    异常
    ----
    ValueError
        任一预算为负数，或 ``max_input_tokens <= 0`` 时抛出。

    说明
    ----
    - 预算内直接返回原摘要和全部消息，不调用摘要器；
    - 超预算时按轮次从新到旧保留最近的 ``recent_turns`` 轮，且最近轮
      总 token 尽量不超过 ``max_tokens - max_summary_tokens``；其余更早
      消息交给摘要器与已有摘要滚动合并；
    - 摘要器抛异常、返回非字符串或空白时退回确定性截断兜底；
    - 最终摘要保证不超过 ``max_summary_tokens``。
    """
    if max_tokens < 0:
        raise ValueError("max_tokens 不能为负数")
    if max_summary_tokens < 0:
        raise ValueError("max_summary_tokens 不能为负数")
    if recent_turns < 0:
        raise ValueError("recent_turns 不能为负数")
    if max_input_tokens <= 0:
        raise ValueError("max_input_tokens 必须为正整数")

    existing_summary = summary.strip() if isinstance(summary, str) else ""
    items = list(messages) if messages else []
    total_tokens = estimate_tokens(existing_summary) + estimate_messages_tokens(
        items
    )

    # 预算内：不压缩、不调用摘要器，原样返回。
    if total_tokens <= max_tokens:
        return MemoryCompressionResult(
            summary=existing_summary,
            recent_messages=items,
            removed_messages=[],
            compressed=False,
            fallback_used=False,
            summarized_message_count=0,
        )

    turns = _split_turns(items)
    recent_budget = max(0, max_tokens - max_summary_tokens)
    kept_turns = _select_recent_turns(
        turns,
        recent_turns=recent_turns,
        recent_budget=recent_budget,
    )
    older_turn_count = len(turns) - len(kept_turns)
    removed_messages = [
        message for turn in turns[:older_turn_count] for message in turn
    ]
    recent_messages = [
        message for turn in kept_turns for message in turn
    ]

    fallback_used = False
    if not removed_messages:
        # 超预算但没有可压缩的更早消息（例如原有摘要过长，或仅一轮消息
        # 本身超出预算）：只对原摘要做确定性截断，消息交由格式化阶段截断。
        new_summary = truncate_text(existing_summary, max_summary_tokens)
    else:
        existing_for_prompt = truncate_text(
            existing_summary,
            max_input_tokens,
        )
        remaining_input_budget = max(
            0,
            max_input_tokens - estimate_tokens(existing_for_prompt),
        )
        messages_text = truncate_text(
            _format_messages_text(removed_messages),
            remaining_input_budget,
        )

        summarize_fn = summarizer or summarize_messages_with_llm
        try:
            raw_summary = summarize_fn(existing_for_prompt, messages_text)
            if not isinstance(raw_summary, str) or not raw_summary.strip():
                raise ValueError("摘要器返回空结果或非字符串")
        except Exception as exc:  # noqa: BLE001 - 摘要失败不能中断主流程
            logger.warning("历史对话摘要失败，使用确定性截断兜底：%s", exc)
            fallback_used = True
            new_summary = _fallback_summary(
                existing_for_prompt,
                removed_messages,
                max_summary_tokens,
            )
        else:
            new_summary = truncate_text(
                raw_summary.strip(),
                max_summary_tokens,
            )

    return MemoryCompressionResult(
        summary=new_summary,
        recent_messages=recent_messages,
        removed_messages=removed_messages,
        compressed=True,
        fallback_used=fallback_used,
        summarized_message_count=len(removed_messages),
    )
