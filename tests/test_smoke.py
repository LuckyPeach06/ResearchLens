from app.agent.graph import build_graph


def test_graph_runs():
    result = build_graph().invoke(
        {"question": "测试问题"},
        config={"configurable": {"thread_id": "smoke-1"}},
    )
    assert result["plan"]
    assert result["docs"]
    assert result["answer"]
    assert result["citations"]
