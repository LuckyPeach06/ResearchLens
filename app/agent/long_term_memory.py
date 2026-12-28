"""跨会话长期记忆的规则与文本处理工具。

本模块位于长期记忆存储（``app.storage.memory_store``）与 Agent 节点之间，
负责把自然语言指令、图状态与存储记录转换成稳定的业务结构，不直接访问
数据库连接、LLM 或网络：

1. **偏好分类**：根据用户“记住”内容的关键词把偏好归入固定类别
   （默认时间口径、关注指标、输出格式、风险偏好或通用笔记），相同类别
   重复写入时由存储层覆盖为最新值；
2. **显式指令解析**：识别“记住/记一下”“忘记/忘掉”“清除所有记忆”等前缀，
   生成 ``MemoryCommand``；非指令问题返回 None，正常进入投研问答；
3. **指令执行**：``execute_memory_command`` 调用注入的 ``SqliteMemoryStore``
   完成偏好 upsert / 删除 / 清空，并生成面向用户的中文回复；
4. **分析摘要提取**：从成功且已验证的最终图状态中提取公司、报告期、问题、
   结论正文与引用定位，供调用方保存为历史分析记忆；
5. **上下文格式化**：把偏好与历史分析摘要整理为注入 compose Prompt 的
   文本，并复用 ``app.agent.memory_context`` 的 token 估算与截断工具控制
   长度；无记忆时返回空字符串。

本模块采用确定性规则而非 LLM 抽取，避免额外 token 成本与抽取漂移；后续如
需要 LLM 抽取可在本模块之上新增独立入口，不影响现有数据结构。
"""

from __future__ import annotations

import hashlib
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from app.agent.memory_context import estimate_tokens, truncate_text
from app.data.pool import POOL_BY_CODE
from app.storage.memory_store import MEMORY_KIND_ANALYSIS, MEMORY_KIND_PREFERENCE


# 偏好的固定分类 key 与中文标签（用于回复与 Prompt 展示）。
PREFERENCE_KEY_LABELS: dict[str, str] = {
    "default_period": "默认时间口径",
    "focus_metrics": "关注指标",
    "output_format": "输出格式",
    "risk_preference": "风险偏好",
}

# 通用笔记 key 前缀：内容哈希拼在冒号后，保证同内容幂等、不同内容可并存。
NOTE_KEY_PREFIX = "note:"

# 指令解析正则：记住 / 记一下 前缀；允许“请”“帮我”与冒号/空格分隔。
_REMEMBER_PREFIX_RE = re.compile(
    r"^(?:请\s*)?(?:帮我\s*)?(?:记住|记一下)\s*[：:，,]?\s*(?P<content>.*)$"
)

# 清空全部记忆的正则：支持 清除/清空/删除 + 所有/全部/长期 + 记忆，
# 或 忘记/忘掉 + 所有/全部 + 记忆。
_CLEAR_ALL_RE = re.compile(
    r"^(?:请\s*)?(?:帮我\s*)?(?:"
    r"(?:清除|清空|删除)\s*(?:我的)?\s*(?:所有|全部)?\s*(?:长期)?记忆"
    r"|(?:忘记|忘掉)\s*(?:我的)?\s*(?:所有|全部)\s*(?:长期)?记忆"
    r")\s*[。.!！]*$"
)

# 忘记单个偏好的前缀：忘记/忘掉/删除/清除 + 目标描述。
_FORGET_PREFIX_RE = re.compile(
    r"^(?:请\s*)?(?:帮我\s*)?(?:忘记|忘掉|删除|清除)\s*(?P<content>.+)$"
)

# 输出格式关键词。
_OUTPUT_FORMAT_KEYWORDS = (
    "简洁",
    "详细",
    "表格",
    "分点",
    "先给结论",
    "格式",
    "回答风格",
    "不要啰嗦",
    "列点",
)

# 风险偏好关键词。
_RISK_KEYWORDS = (
    "风险偏好",
    "稳健",
    "保守",
    "激进",
    "风险承受",
)

# 默认时间口径关键词（需同时出现时间/报告期词，避免误伤“以后回答简洁”）。
_DEFAULT_TIME_CONTEXT_KEYWORDS = (
    "年报",
    "报告期",
    "季度",
    "年份",
    "时间口径",
)
_DEFAULT_FUTURE_KEYWORDS = ("默认", "以后", "今后")

# 关注指标关键词。
_METRIC_KEYWORDS = (
    "ROE",
    "roe",
    "毛利率",
    "净利率",
    "净利润",
    "营收",
    "营业收入",
    "现金流",
    "估值",
    "PE",
    "PB",
    "分红",
)

# 四年年份数字，例如 2025；用于识别“默认看 2025 年报”。
_YEAR_TOKEN_RE = re.compile(r"(?:19|20)\d{2}")

# 上下文格式化限制。
MAX_FORMAT_PREFERENCES = 20
MAX_FORMAT_ANALYSIS = 10
MAX_PREFERENCE_ITEM_CHARS = 160
MAX_ANALYSIS_ITEM_CHARS = 300
DEFAULT_LONG_TERM_MEMORY_TOKEN_BUDGET = 800

# 提取分析结论时用于截断代码拼装章节的标记。
_ANSWER_SECTION_MARKERS = (
    "\n\n**口径说明**",
    "\n\n**提示**",
    "\n\n**参考引用**",
    "\n\n---",
)

__all__ = [
    "DEFAULT_LONG_TERM_MEMORY_TOKEN_BUDGET",
    "MAX_FORMAT_ANALYSIS",
    "MAX_FORMAT_PREFERENCES",
    "MEMORY_KIND_ANALYSIS",
    "MEMORY_KIND_PREFERENCE",
    "MemoryCommand",
    "MemoryCommandResult",
    "NOTE_KEY_PREFIX",
    "PREFERENCE_KEY_LABELS",
    "classify_preference_key",
    "execute_memory_command",
    "extract_analysis_memory",
    "format_long_term_memory",
    "parse_memory_command",
]


# ---------------------------------------------------------------------------
# 偏好分类
# ---------------------------------------------------------------------------

def _normalize_text(value: object) -> str:
    """把输入文本合并连续空白并去首尾空白；非字符串返回空字符串。"""
    if not isinstance(value, str):
        return ""
    return " ".join(value.split())


def _preference_label(key: str) -> str:
    """返回偏好 key 对应的中文标签。"""
    if key in PREFERENCE_KEY_LABELS:
        return PREFERENCE_KEY_LABELS[key]
    if key.startswith(NOTE_KEY_PREFIX):
        return "通用笔记"
    return "偏好"


def classify_preference_key(content: str) -> str:
    """按关键词把偏好内容归类为固定 key 或通用笔记 key。

    参数
    ----
    content:
        用户偏好内容文本（已去除指令前缀）。

    返回
    ----
    str
        偏好分类 key：
        - ``output_format``：输出格式/风格；
        - ``risk_preference``：风险偏好；
        - ``default_period``：默认时间口径/报告期；
        - ``focus_metrics``：关注指标；
        - ``note:<hash8>``：其余通用笔记（按内容 SHA1 前 8 位生成）。

    说明
    ----
    分类只做确定性关键词匹配，不调用 LLM；
    优先级为 输出格式 → 风险偏好 → 默认时间口径 → 关注指标 → 通用笔记，
    避免“以后回答先给结论”被误判为时间口径。
    """
    text = _normalize_text(content)
    if not text:
        # 空内容也生成稳定 note key，避免调用方拿到空 key 无法写入数据库。
        return NOTE_KEY_PREFIX + hashlib.sha1(b"").hexdigest()[:8]

    # 固定优先级匹配，避免“以后回答先给结论”被误判成时间口径偏好。
    if any(keyword in text for keyword in _OUTPUT_FORMAT_KEYWORDS):
        return "output_format"
    if any(keyword in text for keyword in _RISK_KEYWORDS):
        return "risk_preference"
    if (
        any(keyword in text for keyword in _DEFAULT_FUTURE_KEYWORDS)
        and (
            any(keyword in text for keyword in _DEFAULT_TIME_CONTEXT_KEYWORDS)
            or _YEAR_TOKEN_RE.search(text)
        )
    ):
        return "default_period"
    if "关注" in text or any(keyword in text for keyword in _METRIC_KEYWORDS):
        return "focus_metrics"

    # 未命中固定类别的笔记用内容哈希作为 key：同内容幂等覆盖、不同内容并存。
    digest = hashlib.sha1(text.encode("utf-8")).hexdigest()[:8]
    return f"{NOTE_KEY_PREFIX}{digest}"


# ---------------------------------------------------------------------------
# 显式记忆指令
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class MemoryCommand:
    """解析后的长期记忆指令。

    属性
    ----
    action:
        指令动作：``remember``（记住偏好）/ ``forget``（忘记某类偏好）/
        ``clear``（清空全部长期记忆）。
    key:
        目标偏好分类 key；仅 ``forget`` / ``remember`` 时可能有值。
    content:
        原始指令内容（已去掉前缀与首尾空白）；``clear`` 时为空字符串。
    """

    action: str
    key: str | None = None
    content: str | None = None


@dataclass(frozen=True)
class MemoryCommandResult:
    """显式记忆指令的执行结果。

    属性
    ----
    handled:
        是否识别为记忆指令；正常投研问题为 False 时 execute 返回 None。
    reply:
        面向用户的固定回复文案，直接作为 ``direct_reply`` 答案返回。
    memory:
        本次写入/更新的记忆记录（仅记住偏好成功时有值）。
    """

    handled: bool
    reply: str
    memory: dict[str, Any] | None = None


def parse_memory_command(question: str) -> MemoryCommand | None:
    """解析用户问题中的显式长期记忆指令。

    参数
    ----
    question:
        用户原始问题文本。

    返回
    ----
    MemoryCommand | None
        识别为记忆指令时返回对应命令；普通问题或空文本返回 None。

    说明
    ----
    支持：
    - ``记住/请记住/帮我记住/记一下`` + 偏好内容；
    - ``忘记/忘掉/删除/清除`` + 偏好类别描述；
    - ``清除所有记忆/清空记忆/忘记全部记忆`` 等清空指令。
    指令必须是问题开头，避免把正常投研问题中的“记住”误判。
    """
    text = _normalize_text(question)
    if not text:
        return None

    clear_match = _CLEAR_ALL_RE.match(text)
    if clear_match:
        return MemoryCommand(action="clear", content="")

    remember_match = _REMEMBER_PREFIX_RE.match(text)
    if remember_match:
        content = remember_match.group("content").strip()
        content = content.strip("。.!！").strip()
        key = classify_preference_key(content) if content else None
        return MemoryCommand(action="remember", key=key, content=content)

    forget_match = _FORGET_PREFIX_RE.match(text)
    if forget_match:
        content = forget_match.group("content").strip()
        content = content.strip("。.!！").strip()
        key = classify_preference_key(content) if content else None
        return MemoryCommand(action="forget", key=key, content=content)

    return None


def execute_memory_command(
    store: Any,
    user_id: str,
    question: str,
) -> MemoryCommandResult | None:
    """执行显式长期记忆指令并返回面向用户的回复。

    参数
    ----
    store:
        具备 ``upsert_preference / delete_preference / clear_memories`` 方法
        的存储对象（通常为 ``SqliteMemoryStore``）。
    user_id:
        当前登录用户 ID，用于隔离记忆。
    question:
        用户原始问题。

    返回
    ----
    MemoryCommandResult | None
        非记忆指令返回 None；识别为指令时返回执行结果。
        记忆操作异常由调用方捕获并转化为降级回复。

    说明
    ----
    - 记住偏好：调用 ``upsert_preference``，同类别 key 覆盖为最新内容；
    - 忘记偏好：按类别 key 删除；没有该类别时回复“没有找到”；
    - 清空记忆：调用 ``clear_memories`` 清空当前用户全部记忆并返回删除数。
    """
    command = parse_memory_command(question)
    if command is None:
        return None

    if command.action == "clear":
        deleted = store.clear_memories(user_id)
        if deleted:
            reply = f"已清空你的长期记忆（共 {deleted} 条）。"
        else:
            reply = "你的长期记忆已经是空的。"
        return MemoryCommandResult(handled=True, reply=reply)

    if command.action == "remember":
        content = command.content or ""
        if not content:
            return MemoryCommandResult(
                handled=True,
                reply="请告诉我要记住的具体偏好内容，例如：记住回答先给结论、保持简洁。",
            )
        key = command.key or classify_preference_key(content)
        memory = store.upsert_preference(user_id, key, content)
        label = _preference_label(key)
        reply = f"已记住偏好（{label}）：{content}。"
        return MemoryCommandResult(
            handled=True,
            reply=reply,
            memory=memory,
        )

    if command.action == "forget":
        key = command.key
        if key is None:
            return MemoryCommandResult(
                handled=True,
                reply=(
                    "请说明要忘记哪类偏好，例如：忘记输出格式偏好、"
                    "忘记关注指标。"
                ),
            )
        label = _preference_label(key)
        deleted = store.delete_preference(user_id, key)
        if deleted:
            reply = f"已忘记偏好（{label}）。"
        else:
            reply = f"没有找到偏好（{label}）。"
        return MemoryCommandResult(handled=True, reply=reply)

    # 未知动作按未处理返回，避免误吞正常问题。
    return None


# ---------------------------------------------------------------------------
# 分析摘要提取
# ---------------------------------------------------------------------------

def _extract_answer_body(answer: str) -> str:
    """截取最终答案中由 LLM 生成的结论正文（不包含代码拼装章节）。"""
    text = answer.strip()
    if not text:
        return ""
    # 如果答案直接以代码拼装章节开头（没有正文），不能把章节标题当作结论。
    for marker in ("**口径说明**", "**提示**", "**参考引用**", "---"):
        if text.startswith(marker):
            return ""
    cut_index = len(text)
    for marker in _ANSWER_SECTION_MARKERS:
        index = text.find(marker)
        if index != -1 and index < cut_index:
            cut_index = index
    body = text[:cut_index].strip()
    return body


def _clip_citations(citations: object) -> list[dict[str, Any]]:
    """裁剪引用列表为定位字段（最多 5 条）。"""
    if not isinstance(citations, (list, tuple)):
        return []
    clipped: list[dict[str, Any]] = []
    for item in citations:
        if not isinstance(item, Mapping):
            continue
        entry: dict[str, Any] = {}
        for field in ("doc_id", "company_name", "report_year", "page"):
            value = item.get(field)
            if value is not None and value != "":
                entry[field] = value
        if not entry:
            continue
        clipped.append(entry)
        if len(clipped) >= 5:
            break
    return clipped


def extract_analysis_memory(
    state: Mapping[str, Any],
) -> dict[str, Any] | None:
    """从最终图状态提取可保存的历史分析摘要。

    参数
    ----
    state:
        LangGraph 图最终状态（``graph.get_state(config).values``）。

    返回
    ----
    dict[str, Any] | None
        满足保存条件时返回 ``code / company_name / period / question /
        conclusion / citations / trace_id``；以下情况返回 None：
        - state 不是映射；
        - ``direct_reply`` 为 True（固定回复/记忆指令）；
        - ``verify_passed`` 不是 True（未通过校验的答案不进入长期记忆）；
        - 答案正文为空。

    说明
    ----
    - 结论正文只取最终答案中口径说明 / 提示 / 参考引用 / 免责声明之前的
      部分，最多 500 字；
    - 公司名从股票池按 code 映射；citations 只保留定位字段，最多 5 条；
    - 不保存完整公告原文、完整答案或 Prompt。
    """
    if not isinstance(state, Mapping):
        return None
    if state.get("direct_reply") is True:
        return None
    if state.get("verify_passed") is not True:
        return None

    raw_answer = state.get("answer")
    if not isinstance(raw_answer, str):
        return None
    body = _extract_answer_body(raw_answer)
    if not body:
        return None

    code: str | None = None
    raw_code = state.get("code")
    if isinstance(raw_code, str) and raw_code.strip():
        code = raw_code.strip()
    else:
        raw_codes = state.get("codes")
        if isinstance(raw_codes, (list, tuple)):
            for item in raw_codes:
                if isinstance(item, str) and item.strip():
                    code = item.strip()
                    break

    company_name: str | None = None
    if code and code in POOL_BY_CODE:
        pool_name = POOL_BY_CODE[code].get("name")
        if isinstance(pool_name, str) and pool_name.strip():
            company_name = pool_name.strip()

    period: str | None = None
    time_scope = state.get("time_scope")
    if isinstance(time_scope, Mapping):
        periods = time_scope.get("periods")
        if isinstance(periods, (list, tuple)):
            for item in periods:
                if isinstance(item, str) and item.strip():
                    period = item.strip()
                    break

    raw_question = state.get("question")
    question = (
        raw_question.strip()
        if isinstance(raw_question, str) and raw_question.strip()
        else None
    )
    if question is not None and len(question) > 200:
        question = question[:200].rstrip()

    conclusion = body[:500].rstrip()
    citations = _clip_citations(state.get("citations"))
    raw_trace_id = state.get("trace_id")
    trace_id = (
        raw_trace_id.strip()
        if isinstance(raw_trace_id, str) and raw_trace_id.strip()
        else None
    )

    return {
        "code": code,
        "company_name": company_name,
        "period": period,
        "question": question,
        "conclusion": conclusion,
        "citations": citations,
        "trace_id": trace_id,
    }


# ---------------------------------------------------------------------------
# 上下文格式化
# ---------------------------------------------------------------------------

def _truncate_line(text: object, limit: int) -> str:
    """单行化并截断文本，超长时追加省略号；非字符串按空字符串处理。"""
    normalized = _normalize_text(text)
    if len(normalized) <= limit:
        return normalized
    return normalized[: max(limit - 1, 0)].rstrip() + "…"


def _format_preference_lines(preferences: object) -> list[str]:
    """把偏好记录格式化为 ``- 标签：内容`` 行列表。"""
    if not isinstance(preferences, (list, tuple)):
        return []
    lines: list[str] = []
    for item in preferences:
        if len(lines) >= MAX_FORMAT_PREFERENCES:
            break
        if not isinstance(item, Mapping):
            continue
        raw_key = item.get("key")
        key = raw_key if isinstance(raw_key, str) and raw_key else ""
        label = _preference_label(key)
        content = _truncate_line(
            item.get("content"),
            MAX_PREFERENCE_ITEM_CHARS,
        )
        if not content:
            continue
        lines.append(f"- {label}：{content}")
    return lines


def _format_analysis_lines(analysis: object) -> list[str]:
    """把历史分析摘要格式化为单行条目列表。"""
    if not isinstance(analysis, (list, tuple)):
        return []
    lines: list[str] = []
    for item in analysis:
        if len(lines) >= MAX_FORMAT_ANALYSIS:
            break
        if not isinstance(item, Mapping):
            continue
        conclusion = _truncate_line(
            item.get("content"),
            MAX_ANALYSIS_ITEM_CHARS,
        )
        if not conclusion:
            continue

        company = _normalize_text(item.get("company_name")) or "公司"
        code = _normalize_text(item.get("code"))
        period = _normalize_text(item.get("period"))
        subject = f"{company}({code})" if code else company
        if period:
            subject = f"{subject} {period}"

        question = _truncate_line(item.get("question"), 120)
        parts = [f"- {subject}："]
        if question:
            parts.append(f"问：{question}；")
        parts.append(f"结论：{conclusion}")

        meta_parts: list[str] = []
        raw_citations = item.get("citations")
        if isinstance(raw_citations, (list, tuple)) and raw_citations:
            cite_parts: list[str] = []
            for citation in raw_citations[:3]:
                if not isinstance(citation, Mapping):
                    continue
                doc_id = citation.get("doc_id")
                page = citation.get("page")
                if doc_id is None and page is None:
                    continue
                if doc_id is not None and page is not None:
                    cite_parts.append(f"{doc_id} p{page}")
                elif doc_id is not None:
                    cite_parts.append(str(doc_id))
                else:
                    cite_parts.append(f"p{page}")
            if cite_parts:
                meta_parts.append("引用：" + "，".join(cite_parts))
        trace_id = _normalize_text(item.get("trace_id"))
        if trace_id:
            meta_parts.append(f"trace_id：{trace_id}")
        if meta_parts:
            parts.append("（" + "；".join(meta_parts) + "）")

        line = _truncate_line("".join(parts), MAX_ANALYSIS_ITEM_CHARS + 120)
        if line:
            lines.append(line)
    return lines


def format_long_term_memory(
    preferences: Sequence[Mapping[str, Any]] | None,
    analysis: Sequence[Mapping[str, Any]] | None,
    *,
    max_tokens: int = DEFAULT_LONG_TERM_MEMORY_TOKEN_BUDGET,
) -> str:
    """把偏好与历史分析摘要格式化为注入 compose Prompt 的长期记忆上下文。

    参数
    ----
    preferences:
        偏好记录列表（``kind='preference'``），通常由存储层按更新时间倒序返回。
    analysis:
        历史分析摘要记录列表（``kind='analysis'``）。
    max_tokens:
        上下文最大估算 token 数；默认 800，非正数时返回空字符串。

    返回
    ----
    str
        格式化后的上下文文本；没有可用记忆或预算为 0 时返回空字符串。
        超过预算时使用 ``truncate_text`` 在末尾追加截断标记。
    """
    if (
        isinstance(max_tokens, bool)
        or not isinstance(max_tokens, int)
        or max_tokens <= 0
    ):
        return ""

    pref_lines = _format_preference_lines(preferences)
    analysis_lines = _format_analysis_lines(analysis)
    sections: list[str] = []
    if pref_lines:
        sections.append("用户偏好：\n" + "\n".join(pref_lines))
    if analysis_lines:
        sections.append("历史分析摘要：\n" + "\n".join(analysis_lines))
    if not sections:
        return ""

    text = "\n\n".join(sections)
    if estimate_tokens(text) <= max_tokens:
        return text
    return truncate_text(text, max_tokens)
