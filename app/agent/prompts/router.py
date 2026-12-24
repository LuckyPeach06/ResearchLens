"""Router 意图分类节点的 Prompt 模板。

模板用于规则无法判断意图时，让 LLM 从五个白名单标签中选出最匹配的
一个。模板内容与版本独立保存于此，节点只通过注册表按名称渲染，便于
后续新增版本、对比改动和回滚。

当前内置版本
------------
- ``v1``：初始版本，依据五类意图的简短示例输出单个英文标签。
"""

from __future__ import annotations

from app.agent.prompts.template import PromptTemplate


# Router 意图分类 Prompt 的第一个版本。
# 只要求模型输出一个英文标签，便于节点用白名单解析并过滤自由文本。
ROUTER_V1 = PromptTemplate(
    name="router",
    version="v1",
    description="Router 节点 LLM 兜底意图分类 Prompt",
    template="""你是投研分析 Agent 的意图分类器。请根据用户问题判断意图，只输出一个英文标签，不要解释、不要标点。
可选标签：
- fact: 事实查询，例如“中国神华 2025 年营收多少？”
- compare: 公司或指标对比，例如“中国神华和陕西煤业毛利率谁高？”
- analyze: 综合分析，例如“分析一下中国神华的盈利能力”
- screen: 条件选股，例如“找出 ROE 大于 10%、PE 小于 20 的股票”
- backtest: 回测或因子策略，例如“按动量因子做回测”

用户问题：{question}
标签：""",
)


__all__ = ["ROUTER_V1"]
