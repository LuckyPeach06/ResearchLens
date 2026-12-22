import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parents[2]))

from app.agent.state import ResearchState
from app.common.validation import validate_non_empty_str
from app.llm import LLMResponse, invoke_llm

INTENT_LABELS = ("fact", "compare", "analyze", "screen", "backtest")

def router(state: ResearchState) -> str:
    # 通过规则判断意图
    # 如果规则判断不出来，则调用LLM分析意图
    question = state.get("question", "")
    intent = _by_rule(question)
    if isinstance(intent, str) and intent.strip():
        return intent
    else:
        print("调用LLM分析\n")
        response = _by_LLM(question)
        intent = response.content
        if isinstance(intent, str) and intent.strip():
            return intent

    raise ValueError("无法识别意图")


def _by_rule(question: str) -> str:
    intent = None
    if any(k in question for k in ["对比", "比较", "区别", "vs"]):
        intent = "compare"
    elif any(k in question for k in ["筛选", "选出", "找出", "哪些公司", "符合条件"]):
        intent = "screen"
    elif any(k in question for k in ["回测", "收益率", "夏普", "回撤"]):
        intent = "backtest"
    elif any(k in question for k in ["分析", "评价", "风险", "质量", "怎么样"]):
        intent = "analyze"
    elif any(k in question for k in ["多少", "是多少"]):
        return {"intent": "fact"}

    return intent


def _by_LLM(question: str) -> LLMResponse:
    prompt = f"""判断下面问题的意图，只输出一个标签，不要解释。
    可选标签：
    - fact: 事实查询，比如“中国神华 2025 年营收多少？”
    - compare: 公司/指标对比，比如“中国神华和陕西煤业毛利率谁高？”
    - analyze: 综合分析，比如“分析一下中国神华的盈利能力”
    - screen: 条件选股，比如“找出 ROE 大于 10%、PE 小于 20 的股票”
    - backtest: 回测/因子策略，比如“按动量因子做回测”
    
    问题：{question}
    标签：
"""
    return invoke_llm(prompt = prompt)


if __name__ == "__main__":
    state: ResearchState = {
        "question": "给我整一些 ROE 大于 10%、PE 小于 20 的股票看看",
        "code": "601088",
        "messages": [("user", "给我整一些 ROE 大于 10%、PE 小于 20 的股票看看")],
        "trace_id": "trc_20261222_001",
        "retry_count": 0,
        "usage": {},
    }
    print(router(state))