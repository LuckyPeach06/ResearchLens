"""LangGraph 冒烟测试：不依赖网络和 LLM。"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")

from app.agent.graph import build_graph


def main() -> None:
    graph = build_graph()
    result = graph.invoke({"question": "贵州茅台 2024 年 ROE 是多少？"})
    print("=== plan ===")
    for step in result.get("plan", []):
        print("-", step)
    print("\n=== answer ===")
    print(result.get("answer"))


if __name__ == "__main__":
    main()
