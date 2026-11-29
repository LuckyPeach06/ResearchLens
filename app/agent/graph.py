"""最小可运行的 LangGraph 工作流骨架。

流程：plan → retrieve（mock）→ answer

后续替换点：
- retrieve_node：换成 BM25 + Qdrant + Rerank
- answer_node：接入 ChatOpenAI/DeepSeek，并要求引用
- 增加 verify_node：数字回查、引用校验
"""

from langgraph.graph import END, START, StateGraph

from .state import ResearchState


def plan_node(state: ResearchState) -> dict:
    question = state.get("question", "")
    return {
        "plan": [
            f"检索与「{question}」相关的财报/公告",
            "调用财务指标工具核对数字",
            "生成带引用的结论",
        ]
    }


def retrieve_node(state: ResearchState) -> dict:
    """TODO: 替换为真实混合检索。"""
    question = state.get("question", "")
    docs = [
        {
            "doc_id": "mock-001",
            "text": f"（mock 检索结果）与「{question}」相关的财报片段。",
            "score": 0.9,
        }
    ]
    return {
        "docs": docs,
        "citations": [{"doc_id": "mock-001", "page": 1}],
    }


def answer_node(state: ResearchState) -> dict:
    question = state.get("question", "")
    docs = state.get("docs", [])
    evidence = docs[0]["text"] if docs else "无"
    return {"answer": f"[mock answer]\n问题：{question}\n依据：{evidence}"}


def build_graph():
    graph = StateGraph(ResearchState)
    graph.add_node("plan", plan_node)
    graph.add_node("retrieve", retrieve_node)
    graph.add_node("answer", answer_node)
    graph.add_edge(START, "plan")
    graph.add_edge("plan", "retrieve")
    graph.add_edge("retrieve", "answer")
    graph.add_edge("answer", END)
    return graph.compile()
