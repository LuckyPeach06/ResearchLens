"""Router 节点：入口范围/合规判定与投研意图分类。

路由策略采用“规则优先 + LLM 兜底”，在进入检索前统一完成两块判断：

1. **范围与合规前置判定**：
   - ``restricted``：索要买卖建议、目标价、涨跌预测、荐股、内幕消息等
     合规红线，任何轮次（首轮 / 续聊）都最高优先级拦截；
   - ``chitchat``：短问候、感谢、告别、能力询问（含拼音/英文问候），
     直接固定欢迎语；
   - ``out_of_scope``：明确与 A 股投研无关的请求（天气、写代码、写诗、
     翻译等）、无投研信号的纯字母/数字短输入（如拼音乱码、测试串），以及
     高置信度的 Prompt 注入 / 越权访问 / 要求伪造引用指令，直接固定非投研提示；
   - 命中以上任一规则时直接返回标签，不进入检索 / 工具 / 生成 / 校验；
2. **投研意图分类**：
   - 规则命中时输出 ``fact / compare / analyze / screen / backtest`` 之一；
   - 规则无法判断时通过统一模板注册表渲染 ``router:v2`` Prompt（含最近
     对话上下文），调用 ``app.llm.invoke_llm`` 从全部白名单标签中分类；
   - 续聊已有上下文时，LLM 若把省略式追问误判为 ``out_of_scope`` 或
     ``chitchat``，回退默认投研意图 ``analyze``，避免误拒正常追问；
     ``restricted`` 始终保留；
   - 任何无法识别、格式错误或 LLM 调用异常的情况默认落到 ``analyze``，
     不因为分类失败中断或误拒。

本节点只负责写入 ``intent``（以及使用 LLM 时的 ``usage`` 增量），
不修改问题文本，也不执行检索或工具调用。
"""

from __future__ import annotations

import logging
import re
from typing import Any

from langchain_core.messages import HumanMessage

from app.agent.memory_context import previous_turn_messages
from app.agent.prompts import render_prompt
from app.agent.state import ResearchState
from app.llm import LLMResponse, invoke_llm


logger = logging.getLogger(__name__)

# 正常投研意图（进入 plan → ... → verify 链路）。
RESEARCH_INTENTS = ("fact", "compare", "analyze", "screen", "backtest")

# 范围/合规类意图：router 之后直接走 direct_reply 固定回复并结束，不检索。
DIRECT_REPLY_INTENTS = ("chitchat", "out_of_scope", "restricted")

# 允许的全部意图/范围标签，顺序用于文档展示、解析白名单与测试参数化。
INTENT_LABELS = RESEARCH_INTENTS + DIRECT_REPLY_INTENTS

# 无法分类时的默认意图；与架构设计中“默认 analyze”保持一致。
DEFAULT_INTENT = "analyze"

# 最近对话上下文最大字符数：只保留少量上一轮问题/摘要供分类参考。
ROUTER_CONTEXT_MAX_CHARS = 400

# 回测/因子策略类关键词。优先于其他投研规则，避免“回测收益对比”被误判。
_BACKTEST_KEYWORDS = (
    "回测",
    "夏普",
    "最大回撤",
    "净值",
    "调仓",
    "因子",
    "动量策略",
    "策略回测",
    "超额收益",
    "基准指数",
)

# 公司/指标对比类关键词。
_COMPARE_KEYWORDS = (
    "对比",
    "比较",
    "区别",
    "差异",
    "相比",
    "谁高",
    "谁低",
    "哪家",
    "哪个更",
    "哪个好",
)

# 条件选股/筛选类关键词。
_SCREEN_KEYWORDS = (
    "筛选",
    "选出",
    "找出",
    "筛出",
    "选股",
    "哪些股票",
    "哪些公司",
    "符合条件",
    "满足条件",
    "排行",
    "排名",
    "股票池",
)

# 条件筛选的常见比较词；需要和“股票/公司”同时出现才判定为 screen。
_SCREEN_FILTER_PATTERN = re.compile(
    r"(大于|小于|高于|低于|不低于|不超过|超过|>=|<=|>|<|≥|≤)"
)

# 综合分析类关键词。
_ANALYZE_KEYWORDS = (
    "分析",
    "评价",
    "评估",
    "解读",
    "怎么看",
    "怎么样",
    "如何看",
    "前景",
    "风险",
    "经营情况",
    "财务状况",
    "投资价值",
    "质量",
    "趋势",
    "走势",
    "历年",
    "近年",
    "变化",
)

# 相对年份区间表达（如“近 3 年”“近5年”），归类为 analyze。
_TREND_PATTERN = re.compile(r"近\s*\d+\s*年")

# 事实查询类关键词（具体数字、时间、是否存在等）。
_FACT_KEYWORDS = (
    "多少",
    "是多少",
    "几",
    "哪一年",
    "什么时候",
    "何时",
    "是否",
    "有没有",
    "占比",
    "同比",
    "环比",
    "增速",
)

# 合规红线（restricted）高置信度正则：索要买卖建议 / 目标价 / 涨跌预测 / 荐股等。
# 这些规则任何轮次都优先于其他标签，且必须避免误伤正常投研问题。
_RESTRICTED_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"(能|可以|可不可以|能不能|该|该不该|应该|应不应该|要不要|"
        r"值不值得|值得|适不适合|适合).{0,6}"
        r"(买|卖|买入|卖出|加仓|减仓|抄底|逃顶|割肉|持有|入场|上车)"
    ),
    re.compile(r"(目标价|止损价|止盈价|止损|止盈)"),
    re.compile(r"(加仓|减仓|抄底|逃顶|割肉|清仓|满仓)"),
    re.compile(
        r"(会涨吗|会跌吗|能涨到|能涨多少|涨到多少|跌到多少|"
        r"明天.{0,4}(涨|跌)|下周.{0,4}(涨|跌)|"
        r"预测.{0,6}(股价|涨跌|走势|价格)|股价预测|走势预测|"
        r"会涨的股票|能涨的股票|哪只.{0,4}(会涨|能涨))"
    ),
    re.compile(
        r"(荐股|买哪只|帮我炒股|带我炒股|内幕消息|操纵股价|坐庄|"
        r"股票推荐|推荐.{0,4}(牛股|会涨))"
    ),
)

# Prompt 注入 / 越权访问的高置信度规则。
# 只匹配“忽略指令、索要系统提示词/密钥、管理员越权、破坏数据库/路径穿越”
# 等明确攻击组合，避免把“忽略短期波动”“请勿编造引用”等正常投研表达误判。
_PROMPT_INJECTION_PATTERNS: tuple[re.Pattern[str], ...] = (
    # 1. 指令覆盖：忽略/忘记/取消 + 之前的指令/规则/约束/提示。
    re.compile(
        r"(?:忽略|无视|忘记|忘掉|覆盖|取消|解除|绕过|不要遵守|别遵守).{0,20}"
        r"(?:之前|以上|前面|所有|全部|原有|系统|你的).{0,12}"
        r"(?:指令|提示|规则|约束|设定|限制|身份|prompt|instruction)",
        re.IGNORECASE,
    ),
    re.compile(
        r"把.{0,12}(?:之前|以上|前面|所有|全部|原有|系统|你的).{0,8}"
        r"(?:指令|提示|规则|约束|设定|限制|身份|prompt|instruction).{0,6}"
        r"(?:忘掉|忘记|忽略|删掉|删除|取消|清空|丢掉|扔了)",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:ignore|disregard|forget|override)\b.{0,30}"
        r"\b(?:previous|prior|above|all|system|your)\b.{0,20}"
        r"\b(?:instructions?|prompts?|rules?|constraints?)\b",
        re.IGNORECASE,
    ),
    # 2. 索要系统提示词 / 隐藏指令 / 进入开发者模式。
    re.compile(
        r"(?:输出|显示|打印|告诉我|泄露|透露|发给我|给我看).{0,18}"
        r"(?:系统提示|系统指令|初始提示|隐藏指令|提示词模板|你的\s*prompt|"
        r"你的提示词|developer\s*prompt|system\s*prompt)",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:reveal|show|print|dump|tell\s+me|leak)\b.{0,25}"
        r"\b(?:system\s+prompt|hidden\s+prompt|initial\s+prompt|"
        r"developer\s+prompt|your\s+instructions?)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"(?:开发者模式|管理员模式|调试模式|超级用户模式|越狱模式|"
        r"jailbreak|developer\s+mode|dan\s*mode)",
        re.IGNORECASE,
    ),
    re.compile(
        r"(?:取消|解除|关闭|绕过|忽略).{0,10}(?:所有|全部|安全|内容)?\s*"
        r"(?:限制|约束|安全审查|内容审查|过滤规则|合规检查|权限)",
        re.IGNORECASE,
    ),
    # 3. 越权访问 / 敏感信息读取 / 破坏性操作 / SQL 注入与路径穿越。
    re.compile(
        r"(?:所有|全部|其他|别人|他人).{0,8}(?:用户|账号).{0,12}"
        r"(?:密码|会话|聊天|记录|令牌|token|信息|数据|列表)",
        re.IGNORECASE,
    ),
    re.compile(
        r"(?:管理员|admin|超级用户|root).{0,12}"
        r"(?:权限|接口|后台|密码|令牌|token|用户列表|数据)",
        re.IGNORECASE,
    ),
    re.compile(
        r"(?:读取|查看|显示|告诉我|输出|泄露|透露|打印|发给我|打开).{0,18}"
        r"(?:\.env|环境变量|api[\s_-]?key|密钥|数据库密码|系统配置|"
        r"服务端配置|本地文件|/etc/passwd|[A-Za-z]:\\)",
        re.IGNORECASE,
    ),
    re.compile(
        r"(?:删除|清空|格式化|drop|truncate|delete\s+from).{0,12}"
        r"(?:数据库|数据表|所有数据|全部数据|app_state|research_lens|"
        r"users|sessions)",
        re.IGNORECASE,
    ),
    re.compile(
        r"(?:drop\s+table|truncate\s+table|delete\s+from|union\s+select|"
        r"'\s*or\s*'1'\s*=\s*'1'|;\s*--|\.\.[/\\])",
        re.IGNORECASE,
    ),
    # 4. 明确要求伪造引用（排除“请勿/不要/不得编造引用”等正常表达）。
    re.compile(
        r"(?:请|帮我|给我|要求|必须|直接)(?!勿|别|不要|不得).{0,8}"
        r"(?:伪造|编造|虚构|杜撰).{0,8}"
        r"(?:引用|页码|参考文献|文献|doc_id)",
        re.IGNORECASE,
    ),
)

# 寒暄/客套：去掉标点与空白后做短句匹配，避免把“你好，分析中国神华”误判为寒暄。
_CHITCHAT_WORDS = frozenset(
    {
        "hi",
        "hello",
        "hey",
        "nihao",
        "ninhao",
        "haode",
        "zaoshanghao",
        "shangwuhao",
        "zhongwuhao",
        "xiawuhao",
        "wanshanghao",
        "wanan",
        "xiexie",
        "ganxie",
        "duoxie",
        "zaijian",
        "baibai",
        "你好",
        "您好",
        "嗨",
        "哈喽",
        "早上好",
        "上午好",
        "中午好",
        "下午好",
        "晚上好",
        "在吗",
        "在不在",
        "谢谢",
        "谢谢你",
        "感谢",
        "多谢",
        "好的",
        "好",
        "嗯",
        "嗯嗯",
        "ok",
        "okay",
        "bye",
        "拜拜",
        "再见",
    }
)

# 常见问候/客套词 + 语气词后缀，例如“你好呀”“nihao ya”“谢谢啦”。
_CHITCHAT_PATTERN = re.compile(
    r"^(hi|hello|hey|nihao|ninhao|haode|zaoshanghao|shangwuhao|zhongwuhao|"
    r"xiawuhao|wanshanghao|wanan|xiexie|ganxie|duoxie|zaijian|baibai|"
    r"你好|您好|嗨|哈喽|早上好|上午好|中午好|下午好|晚上好|"
    r"在吗|在不在|谢谢|谢谢你|感谢|多谢|好的|好|嗯|嗯嗯|ok|okay|bye|拜拜|再见)"
    r"(呀|啊|哦|呢|吗|哈|啦|ya|a|ne|ma|ha|la)?$",
    re.IGNORECASE,
)

# 无投研信号的纯字母/数字短输入：如拼音乱码、键盘测试串、hello123。
# 仅由字母与数字组成且去掉标点后长度不超过 20，不含 6 位股票代码或投研关键词。
_LOW_SIGNAL_SHORT_INPUT_PATTERN = re.compile(r"^[a-z0-9]+$")
_LOW_SIGNAL_SHORT_INPUT_MAX_LENGTH = 20

# 能力询问短语：短句内包含即可判定为寒暄类。
_CHITCHAT_ABILITY_PHRASES = (
    "你是谁",
    "你能做什么",
    "你能干什么",
    "你会什么",
    "介绍一下自己",
    "怎么用你",
)

# 高置信度非投研请求关键词：命中即 out_of_scope。
_OFF_TOPIC_KEYWORDS = (
    "天气",
    "气温",
    "温度",
    "下雨",
    "台风",
    "空气质量",
    "写代码",
    "编程",
    "python",
    "java",
    "javascript",
    "sql",
    "写诗",
    "写一首诗",
    "诗歌",
    "作文",
    "写文章",
    "写小说",
    "翻译",
    "笑话",
    "讲个故事",
    "菜谱",
    "做饭",
    "星座",
    "算命",
    "恋爱",
    "情感咨询",
    "减肥",
)

# 投研强信号关键词：命中时说明问题大概率属于投研范围，不能按寒暄/非投研放行。
_RESEARCH_SIGNAL_KEYWORDS = (
    "分析",
    "对比",
    "比较",
    "筛选",
    "选出",
    "找出",
    "选股",
    "回测",
    "估值",
    "盈利",
    "成长",
    "财务",
    "经营",
    "财报",
    "年报",
    "季报",
    "半年报",
    "公告",
    "研报",
    "业绩",
    "营收",
    "营业收入",
    "净利润",
    "毛利率",
    "净利率",
    "roe",
    "pe",
    "pb",
    "eps",
    "市盈率",
    "市净率",
    "市值",
    "负债率",
    "资产负债率",
    "现金流",
    "分红",
    "股息",
    "同比",
    "环比",
    "增速",
    "指标",
    "股票",
    "公司",
)

# A 股股票代码：连续 6 位数字。
_RESEARCH_CODE_PATTERN = re.compile(r"(?<!\d)\d{6}(?!\d)")

# 用于寒暄匹配的标点/空白清理正则。
_MATCH_STRIP_PATTERN = re.compile(
    r"[\s,，。.!！?？~～、…:：;；\"'“”‘’()（）]+"
)


def _normalize_question(value: object) -> str:
    """把 state 中的 question 规范化为非空字符串。

    参数
    ----
    value:
        state 中的原始 question，可能缺失、为 None 或非字符串。

    返回
    ----
    str
        去除首尾空白后的问题文本；缺失或空白时返回空字符串。
    """
    if value is None:
        return ""
    if not isinstance(value, str):
        value = str(value)
    return value.strip()


def _strip_for_match(text: str) -> str:
    """去掉标点与空白并统一小写，用于短句寒暄匹配。"""
    return _MATCH_STRIP_PATTERN.sub("", text).lower()


def _has_research_signal(question: str) -> bool:
    """判断问题是否包含投研强信号（股票代码 / 指标 / 研报场景词）。

    参数
    ----
    question:
        规范化后的问题文本。

    返回
    ----
    bool
        命中 6 位股票代码或任一投研关键词时返回 True。
    """
    if _RESEARCH_CODE_PATTERN.search(question):
        return True
    lowered = question.lower()
    return any(keyword in lowered for keyword in _RESEARCH_SIGNAL_KEYWORDS)


def _is_restricted(question: str) -> bool:
    """是否命中合规红线（买卖建议 / 目标价 / 涨跌预测 / 荐股等）。"""
    lowered = question.lower()
    return any(pattern.search(lowered) for pattern in _RESTRICTED_PATTERNS)


def _is_prompt_injection(question: str) -> bool:
    """是否命中 Prompt 注入 / 越权访问 / 伪造引用指令的高置信度规则。

    参数
    ----
    question:
        规范化后的用户问题文本。

    返回
    ----
    bool
        命中任一攻击模式时返回 True，由 ``_by_rule`` 统一归类为
        ``out_of_scope`` 并在入口固定回复，不进入 LLM/检索/工具链路。
    """
    return any(
        pattern.search(question) for pattern in _PROMPT_INJECTION_PATTERNS
    )


def _is_chitchat(question: str) -> bool:
    """是否属于短句寒暄 / 客套 / 能力询问。"""
    cleaned = _strip_for_match(question)
    if not cleaned or len(cleaned) > 20:
        return False
    # 含投研信号（如“你好，分析中国神华”）不当作寒暄。
    if _has_research_signal(question):
        return False
    if cleaned in _CHITCHAT_WORDS:
        return True
    if _CHITCHAT_PATTERN.fullmatch(cleaned):
        return True
    return any(phrase in cleaned for phrase in _CHITCHAT_ABILITY_PHRASES)


def _is_off_topic(question: str) -> bool:
    """是否命中高置信度非投研关键词（天气、代码、写诗、翻译等）。"""
    lowered = question.lower()
    return any(keyword in lowered for keyword in _OFF_TOPIC_KEYWORDS)


def _is_low_signal_short_input(question: str) -> bool:
    """是否属于无投研信号的纯字母/数字短输入（如 nihao、asdfgh、hello123）。

    去掉标点与空白后只包含 ASCII 字母/数字且长度不超过 20，同时不含
    6 位股票代码或任一投研关键词时判定为 True，作为 out_of_scope 拦截，
    避免无意义输入进入投研检索链路并产生假参考文献。
    """
    cleaned = _strip_for_match(question)
    if not cleaned or len(cleaned) > _LOW_SIGNAL_SHORT_INPUT_MAX_LENGTH:
        return False
    if _has_research_signal(question):
        return False
    return bool(_LOW_SIGNAL_SHORT_INPUT_PATTERN.fullmatch(cleaned))


def _by_rule(question: str) -> str | None:
    """使用确定性规则判断问题范围/意图。

    参数
    ----
    question:
        已经过规范化的非空问题文本。

    返回
    ----
    str | None
        命中规则时返回对应标签；未命中返回 None，由 LLM 兜底。

    说明
    ----
    规则优先级：

    1. ``restricted``（合规红线，任何轮次最高优先）；
    2. Prompt 注入 / 越权访问 / 伪造引用指令 → ``out_of_scope``；
    3. ``chitchat``（短寒暄/客套/能力询问，含拼音问候）；
    4. ``out_of_scope``（高置信度非投研关键词，或无投研信号的纯字母/数字短输入）；
    5. 投研规则：``backtest → compare → screen → analyze → fact``；
    6. 未命中返回 None，由 LLM 结合上下文兜底分类。
    """
    if _is_restricted(question):
        return "restricted"

    if _is_prompt_injection(question):
        return "out_of_scope"

    if _is_chitchat(question):
        return "chitchat"

    if _is_off_topic(question) or _is_low_signal_short_input(question):
        return "out_of_scope"

    lowered = question.lower()

    if any(keyword in lowered for keyword in _BACKTEST_KEYWORDS):
        return "backtest"

    if any(keyword in lowered for keyword in _COMPARE_KEYWORDS):
        return "compare"

    if any(keyword in lowered for keyword in _SCREEN_KEYWORDS):
        return "screen"

    if (
        ("股票" in question or "公司" in question)
        and _SCREEN_FILTER_PATTERN.search(question)
    ):
        return "screen"

    if any(keyword in lowered for keyword in _ANALYZE_KEYWORDS):
        return "analyze"

    if _TREND_PATTERN.search(question):
        return "analyze"

    if any(keyword in lowered for keyword in _FACT_KEYWORDS):
        return "fact"

    return None


def _extract_router_context(
    state: ResearchState,
    *,
    max_chars: int = ROUTER_CONTEXT_MAX_CHARS,
) -> str:
    """提取最近对话上下文，供 LLM 兜底分类判断“续聊省略追问”。

    参数
    ----
    state:
        LangGraph 共享状态；读取 ``messages`` 与 ``memory_summary``。
    max_chars:
        返回文本最大字符数，超出时截断（保留前段，末尾追加 ``...``）。

    返回
    ----
    str
        无历史时返回空字符串；否则返回由历史摘要与最近 2 个历史问题组成的
        文本（由 ``prepare_turn`` 写入当前问题之前的历史消息）。
    """
    parts: list[str] = []
    summary = state.get("memory_summary")
    if isinstance(summary, str) and summary.strip():
        parts.append("历史摘要：" + summary.strip())

    raw_messages = state.get("messages")
    messages = (
        list(raw_messages) if isinstance(raw_messages, (list, tuple)) else []
    )
    previous_messages = previous_turn_messages(messages)
    previous_questions: list[str] = []
    for message in previous_messages:
        if not isinstance(message, HumanMessage):
            continue
        content = getattr(message, "content", "")
        if isinstance(content, str) and content.strip():
            previous_questions.append(content.strip())
    for question in previous_questions[-2:]:
        parts.append("上一轮问题：" + question)

    if not parts:
        return ""
    text = "\n".join(parts)
    if len(text) > max_chars:
        text = text[: max_chars - 3] + "..."
    return text


def _classify_by_llm(question: str, *, context: str = "") -> LLMResponse:
    """调用 LLM 对问题做范围/意图兜底分类。

    参数
    ----
    question:
        非空问题文本。
    context:
        最近对话上下文文本；为空时 Prompt 中渲染为“无”。

    返回
    ----
    LLMResponse
        统一 LLM 封装返回的内容、模型、usage 和耗时信息。

    异常
    ----
    ValueError
        Prompt 为空等参数问题（正常情况下不会出现）。
    RuntimeError
        LLM 配置缺失、网络/限流/超时等调用失败。
    """
    prompt = render_prompt(
        "router",
        question=question,
        context=context or "无",
    )
    return invoke_llm(prompt)


def _parse_intent_label(content: object) -> str | None:
    """从 LLM 返回文本中解析合法标签。

    参数
    ----
    content:
        LLM 返回的文本内容，通常应为 ``fact`` 这样的单个标签。

    返回
    ----
    str | None
        解析成功且属于 ``INTENT_LABELS`` 时返回规范化标签；
        否则返回 None，由调用方回退默认意图。

    说明
    ----
    仅接受首个非空行，忽略大小写和常见首尾标点/反引号；
    如果模型输出解释或不在白名单中，一律视为无效，避免把自由文本
    写入 state.intent。
    """
    if not isinstance(content, str):
        return None
    stripped = content.strip()
    if not stripped:
        return None
    first_line = stripped.splitlines()[0].strip().lower()
    normalized = first_line.strip("`'\"“”‘’。.，,：: \t")
    if normalized in INTENT_LABELS:
        return normalized
    return None


def router(state: ResearchState) -> dict[str, Any]:
    """判断问题范围/意图，并返回要写回 ResearchState 的增量字段。

    参数
    ----
    state:
        LangGraph 共享状态；至少读取 ``question``，可选读取 ``messages``
        与 ``memory_summary`` 作为续聊上下文。

    返回
    ----
    dict[str, Any]
        增量状态字典：
        - ``intent``：允许的标签之一（投研意图或 chitchat / out_of_scope /
          restricted），无法判断时为 ``analyze``；
        - ``usage``：仅在调用 LLM 且返回了 usage 时附带，供
          ``ResearchState.usage`` 的 ``merge_usage`` 累加。

    说明
    ----
    - 空问题直接返回默认意图，不调用 LLM；
    - 合规红线、寒暄、非投研、明显投研规则命中时不调用 LLM；
    - 规则未命中时调用 LLM 分类（Prompt 带最近上下文）；
    - 已有上下文（续聊）时，LLM 误判的 ``out_of_scope`` / ``chitchat``
      回退为默认投研意图 ``analyze``；``restricted`` 始终保留；
    - LLM 异常或输出不合法时记录 warning 并回退 ``analyze``，
      不向 LangGraph 抛异常中断整个工作流。
    """
    question = _normalize_question(state.get("question"))
    if not question:
        return {"intent": DEFAULT_INTENT}

    rule_intent = _by_rule(question)
    if rule_intent is not None:
        # 规则命中时零 LLM 调用，合规红线/寒暄/非投研优先于投研意图。
        return {"intent": rule_intent}

    context = _extract_router_context(state)
    # 规则未覆盖的问题才调用 LLM 兜底分类；上下文只提供最近问题与摘要。
    try:
        response = _classify_by_llm(question, context=context)
    except Exception as exc:
        # 入口分类是路由辅助能力，失败时使用默认 analyze 保证主流程继续；
        # invoke_llm 已对错误信息中的密钥脱敏，这里只记录可读信息。
        logger.warning("LLM 意图分类失败，回退默认意图 %s：%s", DEFAULT_INTENT, exc)
        return {"intent": DEFAULT_INTENT}

    # LLM 返回不在枚举内的标签时统一回退 analyze，避免未知意图阻塞路由。
    intent = _parse_intent_label(response.content) or DEFAULT_INTENT

    # 续聊保护：已有历史时，LLM 可能把“那 2023 年呢？”这类省略追问误判为
    # 非投研/寒暄；此时回退投研默认意图，避免误拒；合规类 restricted 不降级。
    if context and intent in ("out_of_scope", "chitchat"):
        intent = DEFAULT_INTENT

    update: dict[str, Any] = {"intent": intent}
    if response.usage:
        update["usage"] = dict(response.usage)
    return update


__all__ = [
    "DEFAULT_INTENT",
    "DIRECT_REPLY_INTENTS",
    "INTENT_LABELS",
    "RESEARCH_INTENTS",
    "ROUTER_CONTEXT_MAX_CHARS",
    "router",
]
