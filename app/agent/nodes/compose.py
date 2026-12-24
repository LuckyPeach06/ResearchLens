"""Compose 节点：生成带引用与免责声明的最终答案。

本模块负责把检索到的公告片段、工具结果和系统提示组织成 Prompt 交给
LLM 生成结论正文，再由代码统一拼装口径说明、提示、参考引用列表和
固定免责声明，保证最终答案格式稳定、引用可追溯：

1. **结论正文**由 LLM 生成，Prompt 中只允许使用工具结果与公告片段中的
   信息，并要求在引用公告处标注对应引用编号；
2. **口径说明 / 提示 / 参考引用 / 免责声明**由代码生成，编号严格对应
   ``state.citations`` 的下标 + 1，避免模型伪造引用元数据；
3. **多轮消息**：同一轮内 compose 被重试时，通过 ``RemoveMessage`` 移除
   上一份草稿 ``AIMessage`` 后再追加最终消息，保证每轮只有一条
   ``AIMessage`` 进入对话历史。
"""

from __future__ import annotations

import json
from typing import Any

from langchain_core.messages import AIMessage, HumanMessage, RemoveMessage

from app.agent.state import ResearchState
from app.llm import invoke_llm


__all__ = ["compose"]


# 固定免责声明：由代码统一追加，保证每次输出都包含且文案稳定。
DEFAULT_DISCLAIMER = (
    "免责声明：以上内容基于公开财务数据与公告自动生成，"
    "仅供参考，不构成任何投资建议。投资有风险，决策需谨慎。"
)

# LLM 未返回有效正文时使用的占位文案。
EMPTY_ANSWER_PLACEHOLDER = "暂时无法生成有效回答。"

# Compose 节点使用的 Prompt 模板。规则约束在模板中集中声明，后续
# Prompt 模板化任务会迁移到统一的模板目录与版本管理。
_COMPOSE_PROMPT_TEMPLATE = """你是 A 股投研分析助手。请严格根据下方提供的公告片段和工具结果回答用户问题。

要求：
1. 只能使用公告片段和工具结果中的信息，不得编造数字或事实；
2. 引用公告片段时在相关句末标注对应编号，例如 [1]；只能使用下方公告片段给出的编号；
3. 财务数字使用阿拉伯数字并带单位或百分号，与工具结果和公告原文口径一致；
4. 信息不足、工具调用失败或检索为空时，明确说明限制，不要猜测；
5. 不要输出免责声明、参考引用列表、口径说明或“提示”章节，这些由系统统一追加；
6. 直接输出结论正文，不要重复用户问题。

用户问题：
{question}

时间口径：
{assumption}

可用公告片段：
{docs_context}

工具结果：
{tool_results}

系统提示：
{notices}"""


def _format_citations(citations: list[dict[str, Any]] | None) -> str:
    """把引用列表格式化为带编号的参考引用文本。

    参数
    ----
    citations:
        ``ResearchState.citations`` 列表；每个元素包含 doc_id、page、
        company_name、report_year 等引用定位字段。

    返回
    ----
    str
        按引用列表顺序、以 ``[下标 + 1]`` 编号的多行文本；每条格式为
        ``[1] 中国神华《2025年年度报告》第 42 页（doc_id: 1225064293）``。
        缺失字段使用占位文案兜底；citations 为空或不是列表时返回空字符串。

    说明
    ----
    编号严格等于引用在列表中的下标 + 1，与 compose Prompt 中公告片段
    标注的编号、verify 引用校验使用的编号保持一致。
    """
    if not isinstance(citations, (list, tuple)) or not citations:
        return ""

    lines: list[str] = []
    for index, item in enumerate(citations, start=1):
        citation = item if isinstance(item, dict) else {}

        company = citation.get("company_name") or "公司"
        report_year = citation.get("report_year")
        if report_year is None or report_year == "":
            report_title = "《年度报告》"
        else:
            report_title = f"《{report_year}年年度报告》"

        page = citation.get("page")
        page_text = (
            f"第 {page} 页" if page is not None and page != "" else "第 未知 页"
        )
        doc_id = citation.get("doc_id")
        doc_id = doc_id if doc_id is not None and doc_id != "" else "未知"

        lines.append(
            f"[{index}] {company}{report_title}{page_text}"
            f"（doc_id: {doc_id}）"
        )
    return "\n".join(lines)


def _format_tool_results(tool_results: list[dict[str, Any]] | None) -> str:
    """把成功的工具调用结果整理成供 Prompt 使用的文本。

    参数
    ----
    tool_results:
        ``ResearchState.tool_results`` 列表；每个元素包含 tool、status、
        result 等字段。

    返回
    ----
    str
        每行一个成功工具结果，格式为
        ``工具名：<result 的 JSON 文本>``；只包含 ``status == "ok"`` 且
        ``result`` 非 None 的记录；没有可用结果时返回 ``"无"``。

    说明
    ----
    JSON 序列化使用 ``ensure_ascii=False`` 保留中文；若结果包含无法
    JSON 序列化的对象，则退回使用 ``str(result)``，避免 Prompt 构造失败。
    """
    if not isinstance(tool_results, (list, tuple)) or not tool_results:
        return "无"

    lines: list[str] = []
    for item in tool_results:
        if not isinstance(item, dict):
            continue
        if item.get("status") != "ok":
            continue
        result = item.get("result")
        if result is None:
            continue

        tool_name = item.get("tool") or "unknown_tool"
        try:
            payload = json.dumps(result, ensure_ascii=False)
        except (TypeError, ValueError):
            payload = str(result)
        lines.append(f"{tool_name}：{payload}")
    return "\n".join(lines) if lines else "无"


def _build_docs_context(
    docs: list[dict[str, Any]] | None,
    citations: list[dict[str, Any]] | None,
) -> str:
    """构造带引用编号的公告/年报片段上下文。

    参数
    ----
    docs:
        ``ResearchState.docs`` 列表，每个元素为包含 doc_id、page、text、
        company_name、report_year、section 等字段的片段字典。
    citations:
        ``ResearchState.citations`` 列表，用于把 ``(doc_id, page)`` 映射到
        引用编号（下标 + 1）。

    返回
    ----
    str
        每个可用片段由标题行和原文组成，片段之间用空行分隔，例如::

            [1] 中国神华 2025年 第42页（第三节 管理层讨论与分析）
            原文片段内容

        没有可匹配 ``citations`` 的片段时返回 ``"无可用公告片段"``。

    说明
    ----
    - 找不到对应引用编号的 doc 会被跳过，避免给片段标注不存在的编号；
    - 同一页的多个 chunk 映射到同一个引用编号，与 retrieve 的页级引用
      去重规则一致。
    """
    valid_citations = (
        citations if isinstance(citations, (list, tuple)) else []
    )
    citation_map: dict[tuple[Any, Any], int] = {}
    for index, citation in enumerate(valid_citations, start=1):
        if isinstance(citation, dict):
            citation_map[(citation.get("doc_id"), citation.get("page"))] = index

    valid_docs = docs if isinstance(docs, (list, tuple)) else []
    blocks: list[str] = []
    for doc in valid_docs:
        if not isinstance(doc, dict):
            continue
        number = citation_map.get((doc.get("doc_id"), doc.get("page")))
        if number is None:
            continue

        company = doc.get("company_name") or "公司"
        report_year = doc.get("report_year")
        year_text = (
            f"{report_year}年"
            if report_year is not None and report_year != ""
            else "年份未知"
        )
        page = doc.get("page")
        page_text = (
            f"第{page}页"
            if page is not None and page != ""
            else "第未知页"
        )
        header = f"[{number}] {company} {year_text} {page_text}"
        section = doc.get("section")
        if section:
            header += f"（{section}）"

        text = doc.get("text")
        text = text if isinstance(text, str) else ""
        blocks.append(f"{header}\n{text}")

    return "\n\n".join(blocks) if blocks else "无可用公告片段"


def _extract_assumption(state: ResearchState) -> str:
    """从状态的时间范围上下文中读取口径说明。

    参数
    ----
    state:
        LangGraph 共享状态；读取 ``time_scope.assumption``。

    返回
    ----
    str
        去除首尾空白后的口径说明；``time_scope`` 缺失、不是字典或说明
        为空时返回空字符串。
    """
    time_scope = state.get("time_scope")
    if not isinstance(time_scope, dict):
        return ""
    assumption = time_scope.get("assumption")
    if not isinstance(assumption, str):
        return ""
    return assumption.strip()


def _format_notices(notices: list[str] | None) -> str:
    """把系统提示列表格式化为 Prompt 中的多行文本。

    参数
    ----
    notices:
        ``ResearchState.notices`` 列表；可能包含 None 或空白字符串。

    返回
    ----
    str
        每条有效提示格式化为 ``- 提示内容`` 并以换行连接；没有有效
        提示或输入不是列表时返回 ``"无"``。
    """
    if not isinstance(notices, (list, tuple)) or not notices:
        return "无"

    lines: list[str] = []
    for notice in notices:
        if notice is None:
            continue
        text = str(notice).strip()
        if text:
            lines.append(f"- {text}")
    return "\n".join(lines) if lines else "无"


def _build_prompt(state: ResearchState) -> str:
    """根据共享状态构造发送给 LLM 的 Compose Prompt。

    参数
    ----
    state:
        LangGraph 共享状态；读取 ``question``、``time_scope.assumption``、
        ``docs``、``citations``、``tool_results`` 和 ``notices``。

    返回
    ----
    str
        由固定模板填充后的完整 Prompt，包含角色规则、用户问题、时间
        口径、带引用编号的公告片段、工具结果和系统提示。

    说明
    ----
    - 公告片段上下文复用 ``_build_docs_context``，确保片段编号与
      ``citations`` 下标 + 1 一致；
    - 工具结果复用 ``_format_tool_results``，只包含成功的工具返回值；
    - 缺失的问题、口径说明和提示使用明确的占位文案，避免模板出现
      空白或未替换的占位符。
    """
    raw_question = state.get("question")
    question = (
        raw_question.strip()
        if isinstance(raw_question, str) and raw_question.strip()
        else "（无）"
    )
    assumption = _extract_assumption(state) or "无特殊说明"
    docs_context = _build_docs_context(
        state.get("docs"),
        state.get("citations"),
    )
    tool_results = _format_tool_results(state.get("tool_results"))
    notices = _format_notices(state.get("notices"))

    return _COMPOSE_PROMPT_TEMPLATE.format(
        question=question,
        assumption=assumption,
        docs_context=docs_context,
        tool_results=tool_results,
        notices=notices,
    )


def _render_answer(
    llm_content: str,
    *,
    citations: list[dict[str, Any]] | None,
    assumption: str,
    notices: list[str] | None,
) -> str:
    """按固定格式拼装最终答案。

    参数
    ----
    llm_content:
        LLM 生成的结论正文。
    citations:
        引用列表，用于生成“参考引用”章节。
    assumption:
        时间口径说明（``time_scope.assumption``）；为空时不输出口径章节。
    notices:
        系统提示列表（检索为空、工具失败等）；为空时不输出提示章节。

    返回
    ----
    str
        固定结构的答案文本，依次包含：

        1. 结论正文（为空时使用 ``EMPTY_ANSWER_PLACEHOLDER``）；
        2. ``**口径说明**：...``（assumption 非空时）；
        3. ``**提示**：`` + 每条 ``- 提示内容``（notices 非空时）；
        4. ``**参考引用**`` + ``_format_citations`` 输出（citations 非空时）；
        5. 分隔线 ``---`` 与固定 ``DEFAULT_DISCLAIMER``。

        各章节之间使用空行分隔，同一输入始终得到相同输出。

    说明
    ----
    引用列表、口径说明、提示和免责声明都由代码生成，不依赖 LLM 是否
    遵守格式要求。
    """
    body = llm_content.strip() if isinstance(llm_content, str) else ""
    if not body:
        body = EMPTY_ANSWER_PLACEHOLDER

    parts: list[str] = [body]

    if isinstance(assumption, str) and assumption.strip():
        parts.append(f"**口径说明**：{assumption.strip()}")

    notice_lines: list[str] = []
    if isinstance(notices, (list, tuple)):
        for notice in notices:
            text = str(notice).strip() if notice is not None else ""
            if text:
                notice_lines.append(f"- {text}")
    if notice_lines:
        parts.append("**提示**：\n" + "\n".join(notice_lines))

    citations_text = _format_citations(citations)
    if citations_text:
        parts.append(f"**参考引用**\n{citations_text}")

    parts.append(f"---\n{DEFAULT_DISCLAIMER}")
    return "\n\n".join(parts)


def _replace_draft_messages(
    state: ResearchState,
    answer: str,
) -> list[Any]:
    """生成替换本轮草稿 AI 消息的消息增量。

    参数
    ----
    state:
        LangGraph 共享状态；读取 ``messages`` 历史。
    answer:
        本次 compose 生成的最新最终答案文本。

    返回
    ----
    list[Any]
        需要交给 ``add_messages`` reducer 的消息列表：先是对本轮已有
        ``AIMessage``（上一次重试草稿）的 ``RemoveMessage``，最后是包含
        ``answer`` 的新 ``AIMessage``。

    说明
    ----
    - 从消息列表末尾向前扫描，遇到本轮 ``HumanMessage`` 即停止，因此只
      移除当前轮产生的 AI 草稿，不影响历史轮次的对话记录；
    - 没有历史草稿时只返回一条新的 ``AIMessage``；
    - 不修改传入的 state 或消息对象。
    """
    raw_messages = state.get("messages")
    messages = raw_messages if isinstance(raw_messages, (list, tuple)) else []

    removals: list[RemoveMessage] = []
    for message in reversed(messages):
        if isinstance(message, HumanMessage):
            break
        if isinstance(message, AIMessage):
            message_id = getattr(message, "id", None)
            if message_id:
                removals.append(RemoveMessage(id=message_id))

    removals.reverse()
    return [*removals, AIMessage(content=answer)]


def compose(state: ResearchState) -> dict[str, Any]:
    """Compose 节点入口：调用 LLM 生成带引用与免责声明的最终答案。

    参数
    ----
    state:
        LangGraph 共享状态；读取 ``question``、``docs``、``citations``、
        ``tool_results``、``notices``、``time_scope`` 和 ``messages``。

    返回
    ----
    dict[str, Any]
        增量状态字典：

        - ``answer``：由 LLM 正文与代码拼装的口径说明、提示、参考引用、
          免责声明组成的最终答案；
        - ``messages``：移除本轮已有草稿 ``AIMessage`` 后追加的新
          ``AIMessage`` 列表，供 ``add_messages`` reducer 合并；
        - ``usage``：LLM 返回非空 token 用量时附带其副本，空字典时不写
          该字段。

    异常
    ----
    ValueError
        构造出的 Prompt 为空（正常情况下不会出现）。
    RuntimeError
        透传自 ``invoke_llm`` 的配置缺失或模型调用失败。

    说明
    ----
    - LLM 只负责结论正文；参考引用、提示、口径说明和免责声明由
      ``_render_answer`` 用代码统一拼装，格式不依赖模型输出；
    - 本节点不修改传入的 state，不调用数据库或检索服务；
    - 重试时通过 ``_replace_draft_messages`` 替换本轮草稿消息，保证
      每轮对话只保留一条最终 ``AIMessage``。
    """
    prompt = _build_prompt(state)
    response = invoke_llm(prompt)

    citations = state.get("citations")
    assumption = _extract_assumption(state)
    notices = state.get("notices")
    answer = _render_answer(
        response.content,
        citations=citations,
        assumption=assumption,
        notices=notices if isinstance(notices, (list, tuple)) else None,
    )

    update: dict[str, Any] = {
        "answer": answer,
        "messages": _replace_draft_messages(state, answer),
    }
    if response.usage:
        update["usage"] = dict(response.usage)
    return update
