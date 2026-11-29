"""LLM 冒烟测试：验证 DeepSeek OpenAI 兼容端点可用。"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")

from langchain_openai import ChatOpenAI

from app.config import settings


def main() -> None:
    llm = ChatOpenAI(
        model=settings.llm_model_id,
        api_key=settings.llm_api_key,
        base_url=settings.llm_base_url,
        temperature=0,
    )
    message = llm.invoke("用一句话说明什么是投研 Agent。")
    print(message.content)


if __name__ == "__main__":
    main()
