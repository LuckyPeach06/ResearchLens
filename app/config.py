"""全局配置：从 .env 读取，字段名与 ENV 变量大小写不敏感。"""

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # LLM（DeepSeek OpenAI 兼容端点）
    llm_api_key: str = ""
    llm_base_url: str = "https://api.deepseek.com"
    llm_model_id: str = "deepseek-v4-flash"
    # Token 成本单价（单位：元 / 百万 token；0 表示未配置，cost 记 0）
    llm_input_price_per_1m: float = 0.0
    llm_output_price_per_1m: float = 0.0

    # Embedding（DashScope OpenAI 兼容端点）
    embed_api_key: str = ""
    embed_base_url: str = ""
    embed_model: str = "text-embedding-v4"

    # Qdrant
    qdrant_url: str = ""
    qdrant_api_key: str = ""
    qdrant_collection: str = "research_lens_docs"

    # App
    app_name: str = "ResearchLens"
    app_version: str = "0.1.0"
    # API 服务监听地址与端口（用于 python -m app.main / uvicorn 启动）
    app_host: str = "127.0.0.1"
    app_port: int = Field(default=8000, ge=1, le=65535)

    # API / SSE 流式
    # 单次 /chat SSE 请求的最长持续时间（秒）与心跳间隔（秒）
    chat_timeout_seconds: float = Field(default=120.0, gt=0)
    chat_heartbeat_seconds: float = Field(default=10.0, gt=0)

    # Rerank（DashScope 原生 text-rerank 接口）
    # rerank_api_key 为空时回退使用 embed_api_key，便于复用同一个 DashScope 账号。
    rerank_api_key: str = ""
    rerank_base_url: str = (
        "https://dashscope.aliyuncs.com/api/v1/services/rerank/text-rerank/text-rerank"
    )
    rerank_model: str = "gte-rerank-v2"


settings = Settings()
