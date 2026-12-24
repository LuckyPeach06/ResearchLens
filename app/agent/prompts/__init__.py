"""Agent Prompt 模板包。

对外提供不可变的模板模型与多版本注册表。具体业务 Prompt 常量由本包
各业务模块定义，并由默认注册表统一装配，节点只通过名称和变量渲染
Prompt，不直接依赖模板文本。
"""

from app.agent.prompts.registry import PromptRegistry
from app.agent.prompts.template import PromptTemplate

__all__ = [
    "PromptRegistry",
    "PromptTemplate",
]
