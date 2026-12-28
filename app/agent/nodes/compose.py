"""Compose 节点：生成带引用与免责声明的最终答案。

本模块负责把检索到的公告片段、工具结果和系统提示组织成模板变量，
通过 ``app.agent.prompts`` 注册表渲染 Prompt 交给 LLM 生成结论正文，
再由代码统一拼装口径说明、提示、参考引用列表和固定免责声明，保证
最终答案格式稳定、引用可追溯：

1. **结论正文**由 LLM 生成，Prompt 中只允许使用工具结果与公告片段中的
   信息，并要求在引用公告处标注对应引用编号；
2. **口径说明 / 提示 / 参考引用 / 免责声明**由代码生成，编号严格对应
   ``state.citations`` 的下标 + 1，避免模型伪造引用元数据；
3. **多轮消息**：同一轮内 compose 被重试时，通过 ``RemoveMessage`` 移除
   上一份草稿 ``AIMessage`` 后再追加最终消息，保证每轮只有一条
   ``AIMessage`` 进入对话历史；
4. **会话历史**：会话内滚动摘要与最近对话经 ``app.agent.memory`` 格式化
   后注入 Prompt，仅用于理解指代、用户偏好和时间口径；Prompt 明确约束
   历史不能作为本轮数字或事实依据，verify 的校验范围仍只认本轮证据；
5. **流式正文**：当调用方通过 ``app.agent.streaming.capture_answer_stream``
   注入答案流上下文时，compose 先用 ``reset`` 通知重新开始，再调用
   ``stream_llm`` 把 LLM 结论正文逐块推送；未注入上下文时仍调用
   ``invoke_llm``。流式只影响展示，最终 ``answer`` 与校验逻辑不变。
"""

from __future__ import annotations

import json
from typing import Any

from langchain_core.messages import AIMessage, HumanMessage, RemoveMessage

from app.agent.memory import format_memory_context, previous_turn_messages
from app.agent.prompts import render_prompt
from app.agent.state import ResearchState
from app.agent.streaming import get_current_answer_stream
from app.llm import invoke_llm, stream_llm


__all__ = ["compose"]


# 固定免责声明：由代码统一追加，保证每次输出都包含且文案稳定。
DEFAULT_DISCLAIMER = (
    "免责声明：以上内容基于公开财务数据与公告自动生成，"
    "仅供参考，不构成任何投资建议。投资有风险，决策需谨慎。"
)

# LLM 未返回有效正文时使用的占位文案。
EMPTY_ANSWER_PLACEHOLDER = "暂时无法生成有效回答。"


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
    # 引用编号固定使用列表下标 + 1，与 Prompt 中 [n] 和 verify 校验保持一致。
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


def _summarize_backtest_result(result: Any) -> Any:
    """把回测工具完整结果压缩成给 LLM 使用的摘要。

    完整结果包含每个交易日的 ``nav_curve`` 与全部 ``rebalances`` 明细，
    体积很大；Prompt 只需要核心指标、基准对比与最近一次调仓，因此这里
    剔除逐日净值曲线与历史调仓明细。完整结果仍保留在
    ``state.tool_results`` 中，供 verify 做数字回查。

    参数
    ----
    result:
        ``run_factor_backtest`` 的返回值；非字典时原样返回。

    返回
    ----
    Any
        精简后的回测摘要字典，包含参数、区间、净值、绩效指标、基准指标、
        超额收益、告警、调仓次数与最近一次调仓。
    """
    if not isinstance(result, dict):
        return result

    # 只保留最近一次调仓的精简持仓，逐日净值和历史调仓明细留给 state 供校验。
    rebalances = result.get("rebalances")
    rebalance_count = len(rebalances) if isinstance(rebalances, list) else 0
    latest_rebalance: dict[str, Any] | None = None
    if isinstance(rebalances, list) and rebalances:
        last = rebalances[-1]
        if isinstance(last, dict):
            selected = last.get("selected")
            compact_selected: list[dict[str, Any]] = []
            if isinstance(selected, list):
                for item in selected:
                    if not isinstance(item, dict):
                        continue
                    compact_selected.append(
                        {
                            "code": item.get("code"),
                            "company_name": item.get("company_name"),
                            "weight": item.get("weight"),
                        }
                    )
            latest_rebalance = {
                "date": last.get("date"),
                "selected": compact_selected,
                "turnover": last.get("turnover"),
                "cost": last.get("cost"),
                "nav": last.get("nav"),
            }

    # 基准信息只保留 Prompt 需要的指数标识、净值和核心指标。
    raw_benchmark = result.get("benchmark")
    benchmark_summary: dict[str, Any] | None = None
    if isinstance(raw_benchmark, dict):
        benchmark_summary = {
            "index_code": raw_benchmark.get("index_code"),
            "index_name": raw_benchmark.get("index_name"),
            "initial_nav": raw_benchmark.get("initial_nav"),
            "final_nav": raw_benchmark.get("final_nav"),
            "metrics": raw_benchmark.get("metrics"),
        }

    return {
        "factor": result.get("factor"),
        "top_n": result.get("top_n"),
        "rebalance_frequency": result.get("rebalance_frequency"),
        "transaction_cost": result.get("transaction_cost"),
        "report_lag_days": result.get("report_lag_days"),
        "risk_free_rate": result.get("risk_free_rate"),
        "start_date": result.get("start_date"),
        "end_date": result.get("end_date"),
        "initial_nav": result.get("initial_nav"),
        "final_nav": result.get("final_nav"),
        "codes": result.get("codes"),
        "metrics": result.get("metrics"),
        "benchmark": benchmark_summary,
        "excess_return": result.get("excess_return"),
        "warnings": result.get("warnings"),
        "rebalance_count": rebalance_count,
        "latest_rebalance": latest_rebalance,
    }


def _summarize_factor_map(factors: Any) -> Any:
    """压缩因子字典：仅保留 value / formula / reason，去掉 inputs 明细。"""
    if not isinstance(factors, dict):
        return factors
    summary: dict[str, Any] = {}
    for name, entry in factors.items():
        if isinstance(entry, dict):
            summary[name] = {
                "value": entry.get("value"),
                "formula": entry.get("formula"),
                "reason": entry.get("reason"),
            }
        else:
            summary[name] = entry
    return summary


def _summarize_factor_result(tool_name: str, result: Any) -> Any:
    """把因子计算工具结果压缩成适合 Prompt 的精简结构。

    ``calc_factors`` 保留单股票元数据与因子摘要；``calc_factor_panel``
    保留面板元数据与每只股票的因子摘要；``inputs`` 追溯明细不出现在
    Prompt 中，完整结果仍在 ``state.tool_results`` 供校验使用。
    """
    if not isinstance(result, dict):
        return result
    if tool_name == "calc_factors":
        return {
            "code": result.get("code"),
            "company_name": result.get("company_name"),
            "industry": result.get("industry"),
            "as_of": result.get("as_of"),
            "trade_date": result.get("trade_date"),
            "report_period": result.get("report_period"),
            "report_lag_days": result.get("report_lag_days"),
            "factors": _summarize_factor_map(result.get("factors")),
        }
    if tool_name == "calc_factor_panel":
        compact_items: list[dict[str, Any]] = []
        raw_items = result.get("items")
        if isinstance(raw_items, list):
            for item in raw_items:
                if not isinstance(item, dict):
                    continue
                compact_items.append(
                    {
                        "code": item.get("code"),
                        "company_name": item.get("company_name"),
                        "industry": item.get("industry"),
                        "as_of": item.get("as_of"),
                        "trade_date": item.get("trade_date"),
                        "report_period": item.get("report_period"),
                        "report_lag_days": item.get("report_lag_days"),
                        "factors": _summarize_factor_map(
                            item.get("factors")
                        ),
                    }
                )
        return {
            "as_of": result.get("as_of"),
            "trade_date": result.get("trade_date"),
            "factors": result.get("factors"),
            "report_lag_days": result.get("report_lag_days"),
            "items": compact_items,
        }
    return result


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
    - JSON 序列化使用 ``ensure_ascii=False`` 保留中文；若结果包含无法
      JSON 序列化的对象，则退回使用 ``str(result)``，避免 Prompt 构造失败；
    - 回测结果只向 Prompt 提供摘要（不含逐日 ``nav_curve`` 与完整调仓
      明细），因子结果去掉 ``inputs`` 深层明细，控制 Prompt 体积；
    - 只有传进 Prompt 的内容被裁剪；``state.tool_results`` 中的完整结果
      保持不变，供 verify 数字回查。
    """
    if not isinstance(tool_results, (list, tuple)) or not tool_results:
        return "无"

    lines: list[str] = []
    for item in tool_results:
        if not isinstance(item, dict):
            continue
        # 只把成功且有返回值的工具结果交给 LLM，失败记录留给 notices/校验。
        if item.get("status") != "ok":
            continue
        result = item.get("result")
        if result is None:
            continue

        tool_name = item.get("tool") or "unknown_tool"
        # 回测/因子大结果先裁剪再 JSON 化，避免 Prompt 被逐日明细撑爆。
        try:
            if tool_name == "run_factor_backtest" and isinstance(result, dict):
                payload_result = _summarize_backtest_result(result)
            elif tool_name in ("calc_factors", "calc_factor_panel") and isinstance(
                result, dict
            ):
                payload_result = _summarize_factor_result(tool_name, result)
            else:
                payload_result = result
            payload = json.dumps(payload_result, ensure_ascii=False)
        except (TypeError, ValueError):
            # 兜底降级为字符串，保证 Prompt 构造不会因为单个结果失败。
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
    # 先建立 (doc_id, page) -> 引用编号映射，保证同一页多个 chunk 复用同一编号。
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
        # 不在引用列表里的片段不展示，避免 Prompt 出现无法追溯的 [n] 编号。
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


def _build_memory_context(state: ResearchState) -> str:
    """构造注入 Compose Prompt 的会话历史上下文。

    参数
    ----
    state:
        LangGraph 共享状态；读取 ``memory_summary`` 和 ``messages``。

    返回
    ----
    str
        由 ``app.agent.memory.format_memory_context`` 生成的记忆上下文：
        有滚动摘要时包含“历史摘要”段，有更早轮次消息时包含“最近对话”
        段；两者都为空时返回 ``"无"``。最终长度受历史 token 预算硬截断。

    说明
    ----
    - 通过 ``previous_turn_messages`` 跳过本轮 ``HumanMessage`` 及其后的
      重试草稿 ``AIMessage``，只把此前轮次作为历史，避免当前问题与草稿
      被重复当作上下文；
    - 历史内容只用于理解指代、用户偏好和时间口径，不作为本轮数字/引用
      证据；该约束由 compose Prompt 模板声明，verify 仍只校验本轮证据。
    """
    summary = state.get("memory_summary")
    raw_messages = state.get("messages")
    messages = raw_messages if isinstance(raw_messages, (list, tuple)) else []
    # 只取本轮问题之前的消息，跳过当前问题与其重试草稿。
    history_messages = previous_turn_messages(messages)
    return format_memory_context(summary, history_messages)


def _build_prompt(state: ResearchState) -> str:
    """根据共享状态构造发送给 LLM 的 Compose Prompt。

    参数
    ----
    state:
        LangGraph 共享状态；读取 ``question``、``time_scope.assumption``、
        ``long_term_memory``、``docs``、``citations``、``tool_results``、
        ``notices``、``memory_summary`` 和 ``messages``。

    返回
    ----
    str
        由注册表中 ``compose`` 模板（默认版本）填充后的完整 Prompt，
        包含角色规则、用户问题、时间口径、会话历史上下文、长期记忆上下文、
        带引用编号的公告片段、工具结果和系统提示。

    说明
    ----
    - Prompt 文本由 ``app.agent.prompts`` 统一管理，节点只负责准备
      模板变量并调用注册表渲染；
    - 长期记忆直接读取 ``state.long_term_memory``，缺失/空白时渲染为
      ``"无"``；Prompt 明确其只作偏好与上下文，不作为本轮数字或引用证据；
    - 会话历史上下文复用 ``_build_memory_context``，只包含更早轮次与
      滚动摘要；
    - 公告片段上下文复用 ``_build_docs_context``，确保片段编号与
      ``citations`` 下标 + 1 一致；
    - 工具结果复用 ``_format_tool_results``，只包含成功的工具返回值；
    - 缺失的问题、口径说明、历史上下文和提示使用明确的占位文案，
      避免模板出现空白或未替换的占位符。
    """
    raw_question = state.get("question")
    question = (
        raw_question.strip()
        if isinstance(raw_question, str) and raw_question.strip()
        else "（无）"
    )
    assumption = _extract_assumption(state) or "无特殊说明"
    memory_context = _build_memory_context(state)
    raw_long_term_memory = state.get("long_term_memory")
    long_term_memory = (
        raw_long_term_memory.strip()
        if isinstance(raw_long_term_memory, str)
        and raw_long_term_memory.strip()
        else "无"
    )
    docs_context = _build_docs_context(
        state.get("docs"),
        state.get("citations"),
    )
    tool_results = _format_tool_results(state.get("tool_results"))
    notices = _format_notices(state.get("notices"))

    return render_prompt(
        "compose",
        question=question,
        assumption=assumption,
        memory_context=memory_context,
        long_term_memory=long_term_memory,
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
        # LLM 返回空正文时使用固定占位文案，避免最终答案只剩元信息。
        body = EMPTY_ANSWER_PLACEHOLDER

    parts: list[str] = [body]

    # 口径说明、提示、参考引用和免责声明均由代码拼装，不依赖模型遵守格式。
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
    # 从末尾回扫到本轮 HumanMessage 为止，只清理本轮重试产生的 AI 草稿。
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
        ``tool_results``、``notices``、``time_scope``、``memory_summary``
        和 ``messages``。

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
        透传自 ``invoke_llm`` / ``stream_llm`` 的配置缺失或模型调用失败。

    说明
    ----
    - LLM 只负责结论正文；参考引用、提示、口径说明和免责声明由
      ``_render_answer`` 用代码统一拼装，格式不依赖模型输出；
    - 当前上下文存在 ``AnswerStream``（``/chat`` 流式请求）时，先发送
      ``reset`` 清空旧草稿，再调用 ``stream_llm`` 逐块推送正文；不存在
      时仍调用 ``invoke_llm``，demo / 评测 / 普通单测行为不变；
    - 本节点不修改传入的 state，不调用数据库或检索服务；
    - 重试时通过 ``_replace_draft_messages`` 替换本轮草稿消息，保证
      每轮对话只保留一条最终 ``AIMessage``。
    """
    prompt = _build_prompt(state)

    # 流式展示是旁路能力：只有调用方显式捕获答案流时才走 stream_llm；
    # 每次进入 compose（含 verify 失败后的重试）都先 reset，让上层丢弃
    # 上一次生成但尚未校验通过的草稿文本。
    answer_stream = get_current_answer_stream()
    if answer_stream is not None:
        # 先通知前端清空旧草稿，再逐块转发模型正文；最终答案仍以 answer 为准。
        answer_stream.reset()
        response = stream_llm(prompt, on_delta=answer_stream.emit)
    else:
        response = invoke_llm(prompt)

    citations = state.get("citations")
    assumption = _extract_assumption(state)
    notices = state.get("notices")
    # 代码拼装最终 answer，保证引用元数据、口径和免责声明不被模型改写。
    answer = _render_answer(
        response.content,
        citations=citations,
        assumption=assumption,
        notices=notices if isinstance(notices, (list, tuple)) else None,
    )

    update: dict[str, Any] = {
        "answer": answer,
        # 同一轮重试时移除旧草稿，保证消息历史每轮只有一条最终 AIMessage。
        "messages": _replace_draft_messages(state, answer),
    }
    if response.usage:
        update["usage"] = dict(response.usage)
    return update
