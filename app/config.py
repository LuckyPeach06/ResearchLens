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
    # 应用状态 SQLite 文件（用户、登录令牌、会话元数据与多轮上下文）
    app_db_path: str = "data/app_state.db"
    # 可观测性 Trace：FastAPI 应用是否默认用 TracedGraph 构建图（覆盖流式
    # /chat 入口），以及 Trace 持久化 DuckDB 路径；空路径使用默认主库
    # data/research_lens.duckdb。build_graph() 自身默认仍为关闭，不受影响。
    trace_enabled: bool = True
    trace_db_path: str = ""
    # 跨会话长期记忆：按用户隔离保存偏好与历史分析摘要（app_state.db）；
    # 条数上限按类别分别计数，超过 TTL 的记录读取时过滤、写入时清理。
    memory_enabled: bool = True
    memory_max_preferences: int = Field(default=20, ge=1)
    memory_max_analysis: int = Field(default=50, ge=1)
    memory_ttl_seconds: float = Field(default=7776000.0, gt=0)

    # API / SSE 流式
    # 单次 /chat SSE 请求的最长持续时间（秒）与心跳间隔（秒）
    chat_timeout_seconds: float = Field(default=120.0, gt=0)
    chat_heartbeat_seconds: float = Field(default=10.0, gt=0)

    # 网络：本机 IPv6 出口异常时设为 true，项目内 Embedding / Rerank / LLM
    # 的 HTTP 请求会优先使用 IPv4；默认 false，保持系统默认地址选择行为。
    network_prefer_ipv4: bool = False

    # API 请求守卫：传输层校验、限流与首次进度前重试
    api_rate_limit_enabled: bool = True
    api_rate_limit_requests: int = Field(default=30, ge=1)
    api_rate_limit_window_seconds: float = Field(default=60.0, gt=0)
    api_max_request_bytes: int = Field(default=16384, ge=1)
    api_max_retries: int = Field(default=1, ge=0, le=5)
    api_retry_backoff_seconds: float = Field(default=0.5, ge=0)

    # 会话管理：SQLite 会话注册表的空闲过期时间（秒）与每用户最大会话数量
    session_ttl_seconds: float = Field(default=2592000.0, gt=0)
    session_max_sessions: int = Field(default=1000, ge=1)
    # 登录 Cookie 令牌有效期（秒），默认 7 天
    auth_token_ttl_seconds: float = Field(default=604800.0, gt=0)

    # RAG 查询改写：检索前规则改写、可选 LLM 改写与进程内结果缓存。
    # query_transform_enabled 控制规则改写总开关；query_transform_llm_enabled
    # 默认关闭，仅在检测到模糊/复合问题时才调用 LLM 改写，失败自动回退规则。
    query_transform_enabled: bool = True
    query_transform_llm_enabled: bool = False
    query_transform_cache_size: int = Field(default=256, ge=1)
    query_transform_cache_ttl_seconds: float = Field(default=1800.0, gt=0)

    # Rerank（DashScope 原生 text-rerank 接口）
    # rerank_api_key 为空时回退使用 embed_api_key，便于复用同一个 DashScope 账号。
    rerank_api_key: str = ""
    rerank_base_url: str = (
        "https://dashscope.aliyuncs.com/api/v1/services/rerank/text-rerank/text-rerank"
    )
    rerank_model: str = "gte-rerank-v2"


settings = Settings()
