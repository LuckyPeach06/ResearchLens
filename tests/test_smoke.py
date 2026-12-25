import app.agent.graph as graph_module
import scripts.smoke.smoke_graph as smoke_graph_module
from app.agent.graph import build_graph


def test_graph_runs(monkeypatch):
    monkeypatch.setattr(graph_module, "router", lambda state: {"intent": "fact"})
    monkeypatch.setattr(
        graph_module,
        "plan_node",
        lambda state: {
            "plan": [
                {
                    "step": "retrieve",
                    "tool": "search_disclosures",
                    "reason": "smoke 检索",
                }
            ]
        },
    )
    monkeypatch.setattr(graph_module, "parse_params", lambda state: {})

    def fake_retrieve(state):
        question = state.get("question", "")
        return {
            "docs": [
                {
                    "doc_id": "mock-001",
                    "text": f"（mock 检索结果）与「{question}」相关的财报片段。",
                    "score": 0.9,
                }
            ],
            "citations": [{"doc_id": "mock-001", "page": 1}],
        }

    monkeypatch.setattr(graph_module, "retrieve_node", fake_retrieve)
    monkeypatch.setattr(graph_module, "act_node", lambda state: {"tool_results": []})
    monkeypatch.setattr(
        graph_module,
        "answer_node",
        lambda state: {"answer": "mock answer"},
    )

    result = build_graph().invoke(
        {"question": "测试问题"},
        config={"configurable": {"thread_id": "smoke-1"}},
    )
    assert result["plan"]
    assert result["docs"]
    assert result["answer"]
    assert result["citations"]


def test_smoke_graph_enables_trace_and_prints_trace_id(monkeypatch, capsys):
    """冒烟入口显式开启 Trace，并打印本次 trace_id。"""
    captured = {}

    class FakeGraph:
        def invoke(self, payload, config=None):
            captured["payload"] = payload
            captured["config"] = config
            return {
                "plan": [{"step": "retrieve", "tool": "search_disclosures"}],
                "answer": "冒烟答案",
                "verify_passed": True,
                "retry_count": 0,
                "trace_id": "smoke-trace-1",
            }

    def fake_build_graph(**kwargs):
        captured["build_kwargs"] = kwargs
        return FakeGraph()

    monkeypatch.setattr(smoke_graph_module, "build_graph", fake_build_graph)

    smoke_graph_module.main()

    output = capsys.readouterr().out
    assert captured["build_kwargs"] == {"trace_enabled": True}
    assert captured["config"] == {"configurable": {"thread_id": "smoke-graph"}}
    assert "trace_id: smoke-trace-1" in output
