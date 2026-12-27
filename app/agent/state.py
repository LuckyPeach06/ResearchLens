"""LangGraph 工作流状态定义。

本模块定义投研 Agent 各节点共享的 ``ResearchState``，以及用于列表/字典
累积字段的 reducer。设计原则：

1. **节点只返回增量字段**：每个节点读取需要的字段，返回自己负责更新的
   字段字典，LangGraph 负责把增量合并进共享 State；
2. **需要累积的字段使用 reducer**：消息、检索片段、工具结果、引用和
   usage 不能简单覆盖，分别通过 ``add_messages``、``append_list`` 和
   ``merge_usage`` 合并；
3. **字段职责清晰**：每个字段都标注写入方、读取方和存在原因，避免后续
   节点随意写入或依赖未定义的隐式结构；
4. **total=False**：工作流可以从只含 ``question`` 的最小初始状态启动，
   其余字段由各节点逐步写入，不要求调用方一开始提供所有键。
"""

from collections.abc import Mapping
from typing import Annotated, Any, NotRequired, TypedDict

from langgraph.graph.message import add_messages


def append_list(
    old: list[Any] | None,
    new: list[Any] | None,
) -> list[Any]:
    """列表追加 reducer：把节点新增的列表合并到已有列表后面。

    参数
    ----
    old:
        状态中已有的列表；首次写入可能为 None。
    new:
        当前节点要追加的列表；为 None 或空列表时保持旧值不变。

    返回
    ----
    list[Any]
        合并后的新列表。函数不修改 ``old``，避免多个节点共享同一个
        列表对象时相互污染。

    说明
    ----
    用于 ``docs``、``tool_results``、``citations`` 等需要跨节点累积的字段。
    节点返回 ``{"docs": [doc1]}`` 时，LangGraph 会调用
    ``append_list(old_docs, [doc1])``，不会覆盖之前节点已经写入的数据。
    """
    old_items = list(old) if old else []
    if not new:
        return old_items
    return old_items + list(new)


def merge_usage(
    old: Mapping[str, Any] | None,
    new: Mapping[str, Any] | None,
) -> dict[str, Any]:
    """usage 字典累加 reducer：对数值统计项求和，非数值项覆盖。

    参数
    ----
    old:
        状态中已有的 usage 字典；首次写入可能为 None。
    new:
        当前节点贡献的 usage 增量；为 None 时保持旧值。

    返回
    ----
    dict[str, Any]
        合并后的新字典，不修改 ``old``。

    说明
    ----
    例如两个节点分别贡献 ``{"prompt_tokens": 100, "completion_tokens": 20}``
    和 ``{"prompt_tokens": 50, "completion_tokens": 10}``，最终得到
    ``{"prompt_tokens": 150, "completion_tokens": 30}``。
    布尔值不按数字累加，按普通值覆盖，避免 True/False 被误当 1/0。
    """
    result: dict[str, Any] = dict(old or {})
    for key, value in (new or {}).items():
        old_value = result.get(key)
        if (
            isinstance(value, (int, float))
            and not isinstance(value, bool)
            and isinstance(old_value, (int, float))
            and not isinstance(old_value, bool)
        ):
            result[key] = old_value + value
        else:
            result[key] = value
    return result


class TimeScope(TypedDict, total=False):
    """工作流统一的时间范围上下文。

    多年度趋势扩展启用前，各节点不会强制写入该字段；先预留统一结构，
    避免后续把年份/报告期信息散落在多个临时字段中。

    属性
    ----
    mode:
        时间范围解析模式，例如 explicit / latest_annual / latest /
        range / open。
    years:
        用于公告检索的年度列表，与 search_disclosures 的 year 过滤对应。
    periods:
        用于财务指标计算的报告期列表（YYYY-MM-DD），与 calc_metrics /
        screen_stocks 的 period 对应。
    assumption:
        使用默认时间口径时的说明文案，供 compose 在答案中显式告知用户。
    """

    mode: str
    years: list[int]
    periods: list[str]
    assumption: str


class ToolResult(TypedDict, total=False):
    """单条工具调用结果的结构约定。

    记录在 ResearchState.tool_results 中，供 verify 回查数字、compose
    引用结果以及后续多公司/多年度扩展使用。

    属性
    ----
    tool:
        工具函数名，例如 get_financials / calc_metrics / screen_stocks。
    code:
        本次调用针对的股票代码；非单公司工具可以为 None。
    period:
        本次调用针对的报告期（YYYY-MM-DD）；非报告期工具可以为 None。
    args:
        规范化后的工具调用参数，便于审计和问题排查。
    result:
        工具返回结果；失败时可为 None。
    status:
        调用状态，约定为 ok / error。
    error:
        调用失败时的错误信息；成功时为 None。
    duration_ms:
        工具调用耗时（毫秒）。
    """

    tool: str
    code: str | None
    period: str | None
    args: dict[str, Any]
    result: Any
    status: str
    error: str | None
    duration_ms: float


class PlanStep(TypedDict):
    """Planner 输出的单个计划步骤。

    属性
    ----
    step:
        计划执行阶段，取值约定为 ``retrieve``、``act`` 或 ``compose``。
    tool:
        该步骤要调用的工具名；不调用工具时（例如 compose 阶段）为 None。
        工具名应与 ``app/tools`` 中真实函数名保持一致。
    reason:
        选择该步骤/工具的理由，用于解释计划并方便后续评测。
    args:
        可选工具调用参数，为后续多公司/多年度动态计划预留；当前静态
        计划暂不填充该字段。
    """

    step: str
    tool: str | None
    reason: str
    args: NotRequired[dict[str, Any]]


class ResearchState(TypedDict, total=False):
    """投研工作流的共享状态。

    节点只返回自己更新的字段，LangGraph 会按字段的 reducer 合并。
    """

    # 写：入口/API 写入用户消息，compose 写入助手消息
    # 读：router、planner、compose、checkpointer
    # 用 add_messages 累加多轮消息，是短期记忆和上下文的基础。
    messages: Annotated[list[Any], add_messages]

    # 写：prepare_turn（历史超出预算时由混合压缩更新）
    # 读：compose（注入历史摘要，与最近对话一起组成记忆上下文）
    # 跨轮保留的会话内滚动摘要；短对话未触发压缩时为空字符串，
    # 只在当前 thread 内有效，不做跨会话持久化。
    memory_summary: str

    # 写：入口/API
    # 读：router、planner、retrieve、compose
    # 当前要处理的用户问题；单独保留便于节点直接读取，不必解析消息列表。
    question: str

    # 写：入口/API 或前置解析节点
    # 读：retrieve、act、compose
    # 可选股票代码，用于把检索和工具查询限定在指定公司。
    code: str

    # 写：入口/API 或后续实体解析节点
    # 读：retrieve、act、compose
    # 多公司对比时的股票代码列表；当前单公司流程继续使用 code，
    # 多公司扩展优先读取 codes，避免后续单值改列表导致全链路改动。
    codes: list[str]

    # 写：入口/API 或后续时间范围解析节点
    # 读：retrieve、act、verify、compose
    # 统一承载年度、报告期和默认时间口径说明；当前流程暂不强制填充。
    time_scope: TimeScope

    # 写：retrieve（仅在触发查询改写时写入，清晰问题不写）
    # 读：日志、前端调试、评测
    # 本轮检索前查询改写的元信息：原始问题、改写后主查询、子查询、
    # 命中规则、是否使用 LLM 与是否缓存命中；每轮由 prepare_turn 重置。
    query_rewrite: dict[str, Any]

    # 写：/chat worker 每轮从长期记忆库加载后写入图输入
    # 读：compose（渲染 Prompt 的 long_term_memory 变量）
    # 跨会话长期记忆上下文（用户偏好 + 历史分析摘要）；仅作偏好与上下文，
    # 不得作为本轮数字/事实/引用证据。无记忆或未启用时为空字符串。
    long_term_memory: str

    # 写：/chat 路由执行显式记忆指令后写入图输入
    # 读：route_after_prepare_turn、direct_reply、API payload
    # 显式“记住/忘记/清空记忆”指令的固定回复文案；非空时图跳过 router
    # 直接进入 direct_reply，处理完成后由 direct_reply 清空。
    memory_command_reply: str

    # 写：router
    # 读：planner、graph 条件路由、direct_reply、API/前端
    # 范围/意图分类结果：投研意图 fact / compare / analyze / screen / backtest，
    # 或直接回复意图 chitchat / out_of_scope / restricted。
    intent: str

    # 写：direct_reply 节点
    # 读：prepare_turn 重置、API answer payload、前端展示
    # 是否为范围/合规类问题的固定回复；为 True 时不进入检索/工具/校验链路，
    # 前端隐藏“已通过数字与引用校验”徽标与引用区。
    direct_reply: bool

    # 写：planner
    # 读：retrieve、act、compose、verify、前端
    # 结构化执行计划，每一步包含阶段、工具名和选择理由。
    plan: list[PlanStep]

    # 写：retrieve
    # 读：compose、verify、前端
    # 检索到的公告/年报片段，包含 doc_id、page、text、score 等字段。
    docs: Annotated[list[dict[str, Any]], append_list]

    # 写：act
    # 读：compose、verify、前端、评测
    # 工具调用记录与结果，按 ToolResult 结构记录工具名、公司代码、
    # 报告期、参数、结果/错误和耗时等字段。
    tool_results: Annotated[list[ToolResult], append_list]

    # 写：retrieve（compose/verify 可按需补充或校验）
    # 读：verify、compose、前端
    # 可展示和校验的引用定位信息，如 doc_id、page、company_name、report_year。
    citations: Annotated[list[dict[str, Any]], append_list]

    # 写：compose
    # 读：API/前端、评测
    # 最终给用户看的答案文本。
    answer: str

    # 写：入口/API，或 TracedGraph（开启 Trace 时自动生成或沿用输入 trace_id）
    # 读：各节点日志、可观测性记录
    # 串联一次完整请求的链路 ID，便于 Trace 和问题排查；Trace 默认关闭时
    # 不主动写入该字段。
    trace_id: str

    # 写：入口初始化，LLM/工具节点累加
    # 读：评测、成本统计、可观测性
    # 记录 token 用量、耗时等数值统计，使用 merge_usage 累加。
    usage: Annotated[dict[str, Any], merge_usage]

    # 写：retrieve（后续 act 降级、verify 不通过等节点也可追加）
    # 读：compose、前端、评测
    # 面向用户的提示信息，例如检索为空或问题缺少有效文本；使用 append_list
    # 追加，避免覆盖其他节点写入的提示。
    notices: Annotated[list[str], append_list]

    # 写：prepare_turn 每轮重置为 0，prepare_retry 每次重试 +1
    # 读：路由函数（判断是否还有重试次数）、compose/评测
    # 本轮已经重试的次数；达到上限后不再回环，直接结束。
    retry_count: int

    # 写：verify
    # 读：路由函数、compose/前端
    # 最近一次校验是否通过。
    verify_passed: bool

    # 写：verify
    # 读：路由函数、后续重试与调试
    # 最近一次校验未通过的原因列表；每次校验覆盖为最新结果，不做跨轮累积。
    verify_errors: list[str]

    # 写：verify
    # 读：路由函数、prepare_retry
    # 校验失败后应回到的阶段："retrieve" 或 "act"；校验通过时为空字符串。
    retry_target: str

__all__ = [
    "PlanStep",
    "ResearchState",
    "TimeScope",
    "ToolResult",
    "append_list",
    "merge_usage",
]
