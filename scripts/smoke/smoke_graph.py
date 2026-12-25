"""LangGraph 冒烟测试：真实图流程（检索与 LLM 由 .env 配置决定）。

入口显式开启 Trace：节点/工具 span 与 run 摘要会写入主库 ``logs`` schema，
可用 ``python -m app.observe.trace list`` / ``show <trace_id>`` 查看。
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")

from app.agent.graph import build_graph


def main() -> None:
    graph = build_graph(trace_enabled=True)
    result = graph.invoke(
        {"question": "贵州茅台 2024 年 ROE 是多少？"},
        config={"configurable": {"thread_id": "smoke-graph"}},
    )
    print("=== plan ===")
    for step in result.get("plan", []):
        print("-", step)
    print("\n=== answer ===")
    print(result.get("answer"))
    print("\n=== verification ===")
    print("verify_passed:", result.get("verify_passed"))
    print("retry_count:", result.get("retry_count"))
    print("trace_id:", result.get("trace_id"))


if __name__ == "__main__":
    main()
