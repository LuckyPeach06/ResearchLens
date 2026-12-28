"""Verify 节点入口：组合数字回查与引用校验并写入校验结果。

本模块保留 verify 节点的对外入口 ``verify(state)``；具体校验逻辑拆分为：

- ``verify_numbers``：非财务数字屏蔽、候选数字提取、单位归一与方向词符号推断；
- ``verify_grounding``：收集允许数字来源、容差匹配与数字错误生成；
- ``verify_citations``：引用编号提取、范围/元数据/文档一致性校验。

节点根据两类校验结果写入 ``verify_passed / verify_errors / retry_target``：
数字错误回 ``act`` 重新取数，引用错误回 ``retrieve`` 重新检索（两者同时
存在时优先 ``retrieve``）。本节点不访问数据库、检索服务或 LLM。
"""

from __future__ import annotations

from typing import Any

from app.agent.nodes.verify_citations import _check_citations
from app.agent.nodes.verify_grounding import _check_numbers
from app.agent.state import ResearchState


__all__ = ["verify"]


def verify(state: ResearchState) -> dict[str, Any]:
    """校验节点入口：执行数字回查与引用校验并写入校验结果。

    参数
    ----
    state:
        LangGraph 共享状态；读取 ``answer``、``tool_results``、``docs``、
        ``citations`` 和 ``question`` 进行数字回查与引用校验。

    返回
    ----
    dict[str, Any]
        增量状态字典，固定包含三个字段：

        - ``verify_passed``：数字回查与引用校验均无错误时为 True；
        - ``verify_errors``：本次校验发现的问题列表，通过时为空列表；
        - ``retry_target``：失败后的重试目标。数字错误需要回到
          ``"act"`` 重新取数；引用错误需要回到 ``"retrieve"`` 重新检索，
          两者同时存在时优先回 ``"retrieve"``（该路径后续也会经过 act）；
          通过时为空字符串。

    说明
    ----
    - 不修改传入的 state，不调用工具或检索服务；
    - ``answer`` 缺失或没有财务数字时数字回查通过；
    - 校验错误会传给路由函数 ``route_after_verify`` 决定重试或终止。
    """
    # 两类校验都只读状态且互相独立，分别收集错误后统一汇总。
    number_errors = _check_numbers(state)
    citation_errors = _check_citations(state)
    errors = [*number_errors, *citation_errors]

    if errors:
        # 引用问题需要重新检索，且 retrieve 之后仍会经过 act；数字问题
        # 只需回到 act 重新取数。两类错误并存时优先走 retrieve。
        retry_target = "retrieve" if citation_errors else "act"
        return {
            "verify_passed": False,
            "verify_errors": errors,
            "retry_target": retry_target,
        }

    # 全部通过时清空重试目标和错误列表，避免残留上一轮状态。
    return {
        "verify_passed": True,
        "verify_errors": [],
        "retry_target": "",
    }
