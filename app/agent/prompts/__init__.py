"""Agent Prompt 模板包。

对外提供不可变的模板模型、多版本注册表以及内置 Prompt 的默认注册表。
具体业务 Prompt 常量由本包各业务模块定义，节点只通过名称和变量调用
``render_prompt`` 渲染 Prompt，不直接依赖模板文本。

默认注册表内容
--------------
- ``router:v1`` / ``router:v2``：Router 节点 LLM 兜底分类；v2 增加范围/合规标签
  与最近对话上下文；
- ``compose:v1`` / ``compose:v2`` / ``compose:v3`` / ``compose:v4`` / ``compose:v5`` / ``compose:v6`` / ``compose:v7`` / ``compose:v8`` / ``compose:v9`` / ``compose:v10`` / ``compose:v11``：
  Compose 节点答案生成，v2 增加历史对话上下文变量，v3 增加按指标类型的展示精度规则，
  v4 增加对比类问题差值输出要求，v5 增加因子与回测结果解读规则，v6 增加因子展示精度规则，
  v7 强制因子查询同时列出公式，v8 增加 Prompt 注入安全边界，v9 增加跨会话长期记忆变量
  ``{long_term_memory}`` 与“仅作偏好/上下文、不作数字与引用证据”约束，v10 增加
  ``calc_metrics_series`` 多年度趋势逐年展示、缺失不补 0、数字只取工具结果与引用年份约束，
  v11 增加精确数值约束：不得用未提供的近似阈值/口语化约数代替工具或公告给出的精确数值；
- ``memory_summary:v1``：会话内历史对话滚动摘要。

后续新增版本时，只需在本包对应模块注册新版本并显式切换默认版本，
节点代码无需改动。
"""

from __future__ import annotations

from app.agent.prompts.compose import (
    COMPOSE_V1,
    COMPOSE_V2,
    COMPOSE_V3,
    COMPOSE_V4,
    COMPOSE_V5,
    COMPOSE_V6,
    COMPOSE_V7,
    COMPOSE_V8,
    COMPOSE_V9,
    COMPOSE_V10,
    COMPOSE_V11,
)
from app.agent.prompts.memory import MEMORY_SUMMARY_V1
from app.agent.prompts.registry import PromptRegistry
from app.agent.prompts.router import ROUTER_V1, ROUTER_V2
from app.agent.prompts.template import PromptTemplate


# 进程级默认注册表：装配全部内置业务 Prompt。
# 首次注册的版本自动成为默认版本，之后新增版本需显式调用
# default_registry.set_default(name, version) 才会切换默认行为。
# 进程级默认注册表：按版本顺序注册内置模板，再由 set_default 显式切换默认版本。
default_registry = PromptRegistry()
default_registry.register(ROUTER_V1)
default_registry.register(ROUTER_V2)
default_registry.register(COMPOSE_V1)
default_registry.register(COMPOSE_V2)
default_registry.register(COMPOSE_V3)
default_registry.register(COMPOSE_V4)
default_registry.register(COMPOSE_V5)
default_registry.register(COMPOSE_V6)
default_registry.register(COMPOSE_V7)
default_registry.register(COMPOSE_V8)
default_registry.register(COMPOSE_V9)
default_registry.register(COMPOSE_V10)
default_registry.register(COMPOSE_V11)
default_registry.register(MEMORY_SUMMARY_V1)
# router v2 增加范围/合规标签与最近上下文，显式切换为默认版本。
default_registry.set_default("router", "v2")
# compose v11 在 v10 基础上禁止用近似阈值/口语化约数替代精确数值，显式切换为默认版本。
default_registry.set_default("compose", "v11")


def get_template(name: str, version: str | None = None) -> PromptTemplate:
    """从默认注册表获取指定模板。

    参数
    ----
    name:
        Prompt 模板名称，例如 ``router``、``compose``。
    version:
        模板版本号；为 None 时返回默认版本。

    返回
    ----
    PromptTemplate
        对应的不可变模板对象。

    异常
    ----
    ValueError
        名称或版本不存在时抛出。
    """
    return default_registry.get(name, version)


def render_prompt(
    name: str,
    version: str | None = None,
    **values: object,
) -> str:
    """使用默认注册表渲染指定模板。

    参数
    ----
    name:
        Prompt 模板名称。
    version:
        模板版本号；为 None 时使用默认版本。
    **values:
        模板占位符变量名到取值的映射。

    返回
    ----
    str
        渲染后的完整 Prompt 文本。

    异常
    ----
    ValueError
        模板/版本不存在，或缺失/多余变量时抛出。
    """
    return default_registry.render(name, version, **values)


def diff_prompt(
    name: str,
    from_version: str,
    to_version: str,
) -> str:
    """比较默认注册表中同一模板两个版本的差异。

    参数
    ----
    name:
        Prompt 模板名称。
    from_version:
        作为基线的旧版本号。
    to_version:
        作为对比的新版本号。

    返回
    ----
    str
        标准 unified diff 文本；两版模板原文一致时返回空字符串。

    异常
    ----
    ValueError
        名称或任一版本不存在时抛出。
    """
    return default_registry.diff(name, from_version, to_version)


def list_prompt_names() -> tuple[str, ...]:
    """返回默认注册表中全部模板名称（按注册顺序）。"""
    return default_registry.list_names()


def list_prompt_versions(name: str) -> tuple[str, ...]:
    """返回默认注册表中指定模板的全部版本号（按注册顺序）。

    参数
    ----
    name:
        Prompt 模板名称。

    返回
    ----
    tuple[str, ...]
        该模板已注册的版本号元组。

    异常
    ----
    ValueError
        名称不存在时抛出。
    """
    return default_registry.list_versions(name)


__all__ = [
    "COMPOSE_V1",
    "COMPOSE_V2",
    "COMPOSE_V3",
    "COMPOSE_V4",
    "COMPOSE_V5",
    "COMPOSE_V6",
    "COMPOSE_V7",
    "COMPOSE_V8",
    "COMPOSE_V9",
    "COMPOSE_V10",
    "COMPOSE_V11",
    "MEMORY_SUMMARY_V1",
    "ROUTER_V1",
    "ROUTER_V2",
    "PromptRegistry",
    "PromptTemplate",
    "default_registry",
    "diff_prompt",
    "get_template",
    "list_prompt_names",
    "list_prompt_versions",
    "render_prompt",
]
