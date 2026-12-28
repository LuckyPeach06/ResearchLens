"""应用状态 SQLite 存储：用户、登录令牌、会话元数据与多轮上下文。

本模块使用 Python 标准库 ``sqlite3``（不引入第三方依赖）保存：

1. **用户**（``users``）：用户名（大小写不敏感唯一）、PBKDF2 密码哈希；
2. **登录令牌**（``auth_tokens``）：只保存令牌的 SHA-256 哈希与过期时间，
   原始令牌只在登录/注册响应中返回给客户端 Cookie；
3. **会话**（``sessions``）：会话元数据（归属用户、标题、最近问题、轮次、
   创建/活跃时间）以及跨轮恢复用的状态快照 ``state_json``；
4. **长期记忆**（``user_memories``）：用户偏好与历史分析摘要，按 ``user_id``
   隔离；具体读写逻辑位于 ``app.storage.memory_store``。

连接与权限策略
--------------
- 每次操作创建短连接，用完即关；本实现面向本地单机使用，不处理并发写入；
- 表结构由 ``init_app_schema()`` 幂等创建，``create_app()`` 启动时调用；
- 所有会话读写都按 ``user_id`` 过滤，实现用户隔离；
- ``users.is_admin`` 标记管理员，第一个注册的用户自动成为管理员。

多轮上下文保存
--------------
``state_json`` 只保存跨轮需要延续的字段：

- ``messages``：``[{id, role, content}, ...]``（人类/AI 消息，保留 id）；
- ``memory_summary``、``code``、``codes``、``time_scope``。

本轮临时字段（docs / citations / tool_results / notices / answer 等）由
``prepare_turn`` 在每轮开始重置，不写入状态快照。
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import logging
import math
import re
import secrets
import sqlite3
import time
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from uuid import uuid4

from langchain_core.messages import AIMessage, HumanMessage

from app.config import settings

logger = logging.getLogger(__name__)

# 项目根目录：app/storage/app_db.py -> parents[0]=storage, [1]=app, [2]=项目根。
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_APP_DB_PATH = "data/app_state.db"

# 用户名校验：3~32 位字母、数字、下划线或连字符。
USERNAME_PATTERN = re.compile(r"^[A-Za-z0-9_-]{3,32}$")
PASSWORD_MIN_LENGTH = 6
PASSWORD_MAX_LENGTH = 128
PBKDF2_ITERATIONS = 200_000

# 登录令牌随机字节数（secrets.token_urlsafe 生成约 43 位字符串）。
AUTH_TOKEN_BYTES = 32

# 会话标题 / 最近问题预览长度限制（与历史实现保持一致）。
MAX_SESSION_TITLE_LENGTH = 100
AUTO_TITLE_LENGTH = 50
MAX_LAST_QUESTION_LENGTH = 200

# 持久化后的会话默认空闲过期时间：30 天；每用户最多保留 1000 个会话。
DEFAULT_SESSION_TTL_SECONDS = 2592000.0
DEFAULT_MAX_SESSIONS = 1000
DEFAULT_SESSION_LIST_LIMIT = 20
MAX_SESSION_LIST_LIMIT = 100

# thread_id 白名单：字母、数字、下划线、连字符，长度 1~128。
THREAD_ID_PATTERN = re.compile(r"^[A-Za-z0-9_-]{1,128}$")
MAX_THREAD_ID_LENGTH = 128

# 标题允许的空白控制字符；NUL 与其他 C0 控制字符会被拒绝。
_ALLOWED_CONTROL_CHARS = frozenset({"\t", "\n", "\r"})

# SQLite 表结构：用户、登录令牌、会话元数据与长期记忆。
# SQLite 不支持 DuckDB 的 COMMENT ON 语法，字段说明统一使用 SQL ``--`` 行内注释，
# 既随建表脚本一起维护，也便于直接阅读和排查数据库结构。
APP_DB_SCHEMA_SQL = """
-- 1. 用户表：本地账号体系；用户名大小写不敏感唯一，首个注册用户自动成为管理员。
CREATE TABLE IF NOT EXISTS users (
    user_id TEXT PRIMARY KEY,                        -- 用户唯一 ID（登录令牌、会话、记忆的归属键）
    username TEXT NOT NULL COLLATE NOCASE UNIQUE,    -- 登录用户名，大小写不敏感唯一
    password_hash TEXT NOT NULL,                     -- PBKDF2-HMAC-SHA256 密码哈希（不保存明文密码）
    created_at TEXT NOT NULL,                        -- 注册时间（ISO 8601 文本）
    is_admin INTEGER NOT NULL DEFAULT 0              -- 是否管理员：1 是 / 0 否
);

-- 2. 登录令牌表：Cookie 令牌只保存 SHA-256 哈希，原始令牌不落库。
CREATE TABLE IF NOT EXISTS auth_tokens (
    token_hash TEXT PRIMARY KEY,                     -- 令牌 SHA-256 哈希（主键；不保存原始令牌）
    user_id TEXT NOT NULL,                           -- 所属用户 ID
    created_at REAL NOT NULL,                        -- 令牌创建时间（Unix 秒）
    expires_at REAL NOT NULL,                        -- 令牌过期时间（Unix 秒）
    FOREIGN KEY (user_id) REFERENCES users(user_id) ON DELETE CASCADE -- 删除用户时级联删除令牌
);

-- 登录令牌按用户查询与级联清理索引。
CREATE INDEX IF NOT EXISTS idx_auth_tokens_user
    ON auth_tokens(user_id);

-- 3. 会话表：会话归属用户，保存列表展示元数据与跨轮上下文快照。
CREATE TABLE IF NOT EXISTS sessions (
    session_id TEXT PRIMARY KEY,                     -- 会话 ID（同时作为 LangGraph thread_id）
    user_id TEXT NOT NULL,                           -- 所属用户 ID（会话隔离边界）
    title TEXT NOT NULL,                             -- 会话标题（通常由首个问题生成）
    last_question TEXT NOT NULL,                     -- 最近一次用户问题预览（列表展示与搜索）
    turn_count INTEGER NOT NULL DEFAULT 0,           -- 累计对话轮数
    created_at REAL NOT NULL,                        -- 会话创建时间（Unix 秒）
    updated_at REAL NOT NULL,                        -- 最近活跃时间（Unix 秒；TTL 与排序依据）
    state_json TEXT NOT NULL DEFAULT '{}',           -- 多轮上下文快照 JSON（messages/memory_summary/code/codes/time_scope）
    FOREIGN KEY (user_id) REFERENCES users(user_id) ON DELETE CASCADE -- 删除用户时级联删除会话
);

-- 会话列表按用户与最近活跃时间查询索引。
CREATE INDEX IF NOT EXISTS idx_sessions_user_updated
    ON sessions(user_id, updated_at DESC);

-- 4. 长期记忆表：用户偏好与历史分析摘要，按 user_id 严格隔离。
CREATE TABLE IF NOT EXISTS user_memories (
    memory_id TEXT PRIMARY KEY,                      -- 记忆唯一 ID
    user_id TEXT NOT NULL,                           -- 所属用户 ID（隔离边界）
    kind TEXT NOT NULL,                              -- 记忆类别：preference 偏好 / analysis 历史分析摘要
    memory_key TEXT NOT NULL,                        -- 分类键：偏好为固定 key，分析为 code+period+问题指纹
    content TEXT NOT NULL,                           -- 记忆正文：偏好内容或分析结论摘要（已清洗、截断、脱敏）
    code TEXT,                                       -- 分析涉及股票代码（偏好类为 NULL）
    company_name TEXT,                               -- 分析涉及公司名称（偏好类为 NULL）
    period TEXT,                                     -- 分析报告期（YYYY-MM-DD，偏好类为 NULL）
    question TEXT,                                   -- 分析对应的用户问题（偏好类为 NULL）
    citations_json TEXT NOT NULL DEFAULT '[]',       -- 引用定位列表 JSON（doc_id/company_name/report_year/page）
    trace_id TEXT,                                   -- 关联的 Trace 链路 ID（可选）
    session_id TEXT,                                 -- 来源会话 ID（可选）
    created_at REAL NOT NULL,                        -- 首次创建时间（Unix 秒）
    updated_at REAL NOT NULL,                        -- 最近更新时间（Unix 秒；排序与条数淘汰依据）
    expires_at REAL,                                 -- 过期时间（Unix 秒；NULL 表示不过期）
    FOREIGN KEY (user_id) REFERENCES users(user_id) ON DELETE CASCADE, -- 删除用户时级联删除记忆
    UNIQUE (user_id, kind, memory_key)               -- 同一用户同类记忆按 key 唯一，重复写入覆盖更新
);

-- 长期记忆按用户、类别与更新时间查询/淘汰索引。
CREATE INDEX IF NOT EXISTS idx_user_memories_user_kind_updated
    ON user_memories(user_id, kind, updated_at DESC);
"""

__all__ = [
    "AUTO_TITLE_LENGTH",
    "DEFAULT_APP_DB_PATH",
    "DEFAULT_MAX_SESSIONS",
    "DEFAULT_SESSION_LIST_LIMIT",
    "DEFAULT_SESSION_TTL_SECONDS",
    "MAX_LAST_QUESTION_LENGTH",
    "MAX_SESSION_LIST_LIMIT",
    "MAX_SESSION_TITLE_LENGTH",
    "PASSWORD_MAX_LENGTH",
    "PASSWORD_MIN_LENGTH",
    "SessionOwnershipError",
    "SessionRecord",
    "SqliteSessionStore",
    "UsernameExistsError",
    "authenticate",
    "connect_app_db",
    "create_auth_token",
    "create_user",
    "delete_auth_token",
    "delete_user",
    "list_users",
    "update_user",
    "derive_session_title",
    "deserialize_graph_state",
    "extract_messages_from_saved_state",
    "generate_thread_id",
    "get_user_by_id",
    "get_user_by_token",
    "get_user_by_username",
    "hash_password",
    "hash_token",
    "init_app_schema",
    "normalize_question_preview",
    "open_app_db",
    "purge_expired_tokens",
    "resolve_app_db_path",
    "serialize_graph_state",
    "validate_password",
    "validate_session_title",
    "validate_username",
    "verify_password",
]


# ---------------------------------------------------------------------------
# 数据库路径、连接与初始化
# ---------------------------------------------------------------------------


def resolve_app_db_path(path: str | Path | None = None) -> Path:
    """解析应用状态 SQLite 文件的绝对路径并确保父目录存在。

    参数
    ----
    path:
        数据库路径；传 None 时使用 ``settings.app_db_path``（默认
        ``data/app_state.db``）。相对路径按项目根目录解析。

    返回
    ----
    Path
        解析后的绝对路径；父目录会自动创建。
    """
    raw = path if path is not None else getattr(settings, "app_db_path", DEFAULT_APP_DB_PATH)
    candidate = Path(raw)
    if not candidate.is_absolute():
        candidate = PROJECT_ROOT / candidate
    candidate.parent.mkdir(parents=True, exist_ok=True)
    return candidate


def connect_app_db(path: str | Path | None = None) -> sqlite3.Connection:
    """创建到应用状态 SQLite 的短连接并设置常用 PRAGMA。

    参数
    ----
    path:
        数据库路径；None 使用配置的 ``app_db_path``。

    返回
    ----
    sqlite3.Connection
        已设置 ``row_factory`` 与外键约束的连接；调用方负责关闭。
    """
    resolved = resolve_app_db_path(path)
    conn = sqlite3.connect(str(resolved))
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys=ON")
    return conn


@contextmanager
def open_app_db(path: str | Path | None = None) -> Iterator[sqlite3.Connection]:
    """以上下文管理器方式打开应用状态数据库：成功提交、异常回滚并关闭连接。"""
    conn = connect_app_db(path)
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def _ensure_admin_column(conn: sqlite3.Connection) -> None:
    """兼容旧数据库：users 表缺少 is_admin 字段时补上。"""
    columns = {row["name"] for row in conn.execute("PRAGMA table_info(users)")}
    if "is_admin" not in columns:
        conn.execute(
            "ALTER TABLE users ADD COLUMN is_admin INTEGER NOT NULL DEFAULT 0"
        )
        conn.commit()


def init_app_schema(path: str | Path | None = None) -> None:
    """幂等创建用户、令牌、会话、长期记忆表及索引。"""
    with open_app_db(path) as conn:
        conn.executescript(APP_DB_SCHEMA_SQL)
        _ensure_admin_column(conn)


# ---------------------------------------------------------------------------
# 用户与密码 / 令牌
# ---------------------------------------------------------------------------


class UsernameExistsError(ValueError):
    """用户名已存在（注册冲突，接口层转为 409）。"""


class SessionOwnershipError(ValueError):
    """会话属于其他用户（不泄露存在性，接口层转为 404）。"""


def validate_username(value: object) -> str:
    """校验并规范化用户名。

    规则：去除首尾空白后必须匹配 ``[A-Za-z0-9_-]{3,32}``。
    """
    if not isinstance(value, str):
        raise ValueError("用户名必须是字符串")
    stripped = value.strip()
    if not USERNAME_PATTERN.fullmatch(stripped):
        raise ValueError("用户名需为 3~32 位字母、数字、下划线或连字符")
    return stripped


def validate_password(value: object) -> str:
    """校验密码：字符串、长度 6~128、不能全为空白；不修改原始密码。"""
    if not isinstance(value, str):
        raise ValueError("密码必须是字符串")
    if len(value) < PASSWORD_MIN_LENGTH:
        raise ValueError(f"密码长度不能少于 {PASSWORD_MIN_LENGTH} 位")
    if len(value) > PASSWORD_MAX_LENGTH:
        raise ValueError(f"密码长度不能超过 {PASSWORD_MAX_LENGTH} 位")
    if not value.strip():
        raise ValueError("密码不能全为空白")
    return value


def hash_password(password: str) -> str:
    """生成 PBKDF2-HMAC-SHA256 密码哈希（带随机盐与迭代次数）。

    返回格式：``pbkdf2_sha256$<iterations>$<salt_b64>$<hash_b64>``。
    """
    salt = secrets.token_bytes(16)
    derived = hashlib.pbkdf2_hmac(
        "sha256",
        password.encode("utf-8"),
        salt,
        PBKDF2_ITERATIONS,
    )
    salt_text = base64.b64encode(salt).decode("ascii")
    hash_text = base64.b64encode(derived).decode("ascii")
    return f"pbkdf2_sha256${PBKDF2_ITERATIONS}${salt_text}${hash_text}"


def verify_password(password: str, encoded: str) -> bool:
    """校验明文密码与存储哈希是否一致（常量时间比较；格式异常返回 False）。"""
    if not isinstance(password, str) or not isinstance(encoded, str):
        return False
    try:
        algorithm, iterations_text, salt_text, hash_text = encoded.split("$", 3)
        if algorithm != "pbkdf2_sha256":
            return False
        iterations = int(iterations_text)
        salt = base64.b64decode(salt_text.encode("ascii"))
        expected = base64.b64decode(hash_text.encode("ascii"))
    except (ValueError, TypeError):
        return False
    if iterations <= 0 or not salt or not expected:
        return False
    derived = hashlib.pbkdf2_hmac(
        "sha256",
        password.encode("utf-8"),
        salt,
        iterations,
    )
    return hmac.compare_digest(derived, expected)


def hash_token(token: str) -> str:
    """计算登录令牌的 SHA-256 十六进制摘要（数据库只存摘要）。"""
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


def _format_timestamp(value: float) -> str:
    """把 epoch 秒格式化为 ISO-8601 UTC 字符串（秒级精度）。"""
    return datetime.fromtimestamp(value, tz=timezone.utc).isoformat(
        timespec="seconds"
    )


def _row_to_user(row: sqlite3.Row) -> dict[str, Any]:
    """把 users 行转换为公开用户字典（不包含 password_hash）。"""
    return {
        "user_id": str(row["user_id"]),
        "username": str(row["username"]),
        "created_at": str(row["created_at"]),
        "is_admin": bool(row["is_admin"]),
    }


def create_user(
    path: str | Path | None,
    username: str,
    password: str,
) -> dict[str, Any]:
    """创建新用户并返回公开用户信息；用户名重复抛 ``UsernameExistsError``。

    第一个注册的用户自动成为管理员（``is_admin=True``）。
    """
    normalized_username = validate_username(username)
    normalized_password = validate_password(password)
    user_id = f"u-{uuid4().hex[:12]}"
    created_at = _format_timestamp(time.time())
    password_hash = hash_password(normalized_password)
    with open_app_db(path) as conn:
        existing = conn.execute(
            "SELECT user_id FROM users WHERE username = ?",
            (normalized_username,),
        ).fetchone()
        if existing is not None:
            raise UsernameExistsError("用户名已存在")
        count_row = conn.execute("SELECT COUNT(*) AS c FROM users").fetchone()
        is_admin = 1 if int(count_row["c"]) == 0 else 0
        try:
            conn.execute(
                "INSERT INTO users (user_id, username, password_hash, created_at, "
                "is_admin) VALUES (?, ?, ?, ?, ?)",
                (user_id, normalized_username, password_hash, created_at, is_admin),
            )
        except sqlite3.IntegrityError as exc:
            raise UsernameExistsError("用户名已存在") from exc
    return {
        "user_id": user_id,
        "username": normalized_username,
        "created_at": created_at,
        "is_admin": bool(is_admin),
    }


def get_user_by_username(
    path: str | Path | None,
    username: str,
) -> dict[str, Any] | None:
    """按用户名（大小写不敏感）查询公开用户信息；不存在返回 None。"""
    if not isinstance(username, str) or not username.strip():
        return None
    with open_app_db(path) as conn:
        row = conn.execute(
            "SELECT user_id, username, created_at, is_admin FROM users "
            "WHERE username = ?",
            (username.strip(),),
        ).fetchone()
    return _row_to_user(row) if row is not None else None


def get_user_by_id(
    path: str | Path | None,
    user_id: str,
) -> dict[str, Any] | None:
    """按用户 ID 查询公开用户信息；不存在返回 None。"""
    if not isinstance(user_id, str) or not user_id:
        return None
    with open_app_db(path) as conn:
        row = conn.execute(
            "SELECT user_id, username, created_at, is_admin FROM users "
            "WHERE user_id = ?",
            (user_id,),
        ).fetchone()
    return _row_to_user(row) if row is not None else None


def list_users(path: str | Path | None) -> list[dict[str, Any]]:
    """列出全部用户（管理员接口使用），按创建时间升序。"""
    with open_app_db(path) as conn:
        rows = conn.execute(
            "SELECT user_id, username, created_at, is_admin FROM users "
            "ORDER BY created_at ASC, user_id ASC"
        ).fetchall()
    return [_row_to_user(row) for row in rows]


def update_user(
    path: str | Path | None,
    user_id: str,
    *,
    username: str | None = None,
    password: str | None = None,
) -> dict[str, Any] | None:
    """修改用户名或重置密码；用户不存在返回 None，用户名冲突抛 UsernameExistsError。"""
    if not isinstance(user_id, str) or not user_id:
        return None
    updates: list[str] = []
    params: list[Any] = []
    if username is not None:
        updates.append("username = ?")
        params.append(validate_username(username))
    if password is not None:
        updates.append("password_hash = ?")
        params.append(hash_password(validate_password(password)))
    with open_app_db(path) as conn:
        existing = conn.execute(
            "SELECT user_id FROM users WHERE user_id = ?",
            (user_id,),
        ).fetchone()
        if existing is None:
            return None
        if updates:
            try:
                conn.execute(
                    f"UPDATE users SET {', '.join(updates)} WHERE user_id = ?",
                    (*params, user_id),
                )
            except sqlite3.IntegrityError as exc:
                raise UsernameExistsError("用户名已存在") from exc
    return get_user_by_id(path, user_id)


def delete_user(path: str | Path | None, user_id: str) -> bool:
    """删除用户，并级联删除其登录令牌与会话；用户不存在返回 False。"""
    if not isinstance(user_id, str) or not user_id:
        return False
    with open_app_db(path) as conn:
        cursor = conn.execute(
            "DELETE FROM users WHERE user_id = ?",
            (user_id,),
        )
        return int(cursor.rowcount or 0) > 0


def authenticate(
    path: str | Path | None,
    username: str,
    password: str,
) -> dict[str, str] | None:
    """校验用户名与密码；成功返回公开用户信息，失败返回 None。"""
    if not isinstance(username, str) or not isinstance(password, str):
        return None
    normalized_username = username.strip()
    if not normalized_username or not password:
        return None
    with open_app_db(path) as conn:
        row = conn.execute(
            "SELECT user_id, username, password_hash, created_at, is_admin "
            "FROM users WHERE username = ?",
            (normalized_username,),
        ).fetchone()
    if row is None:
        return None
    if not verify_password(password, str(row["password_hash"])):
        return None
    return _row_to_user(row)


def create_auth_token(
    path: str | Path | None,
    user_id: str,
    ttl_seconds: float,
) -> str:
    """为指定用户创建登录令牌并返回原始令牌字符串（库内只存哈希）。"""
    if not isinstance(user_id, str) or not user_id:
        raise ValueError("user_id 不能为空")
    if isinstance(ttl_seconds, bool) or not isinstance(ttl_seconds, (int, float)):
        raise ValueError("ttl_seconds 必须是大于 0 的有限数值")
    if not math.isfinite(float(ttl_seconds)) or float(ttl_seconds) <= 0:
        raise ValueError("ttl_seconds 必须是大于 0 的有限数值")
    token = secrets.token_urlsafe(AUTH_TOKEN_BYTES)
    now = time.time()
    token_digest = hash_token(token)
    with open_app_db(path) as conn:
        conn.execute("DELETE FROM auth_tokens WHERE expires_at <= ?", (now,))
        conn.execute(
            "INSERT INTO auth_tokens (token_hash, user_id, created_at, expires_at) "
            "VALUES (?, ?, ?, ?)",
            (token_digest, user_id, now, now + float(ttl_seconds)),
        )
    return token


def get_user_by_token(
    path: str | Path | None,
    token: str,
) -> dict[str, str] | None:
    """按登录令牌查询有效用户；令牌缺失、过期或不存在返回 None。"""
    if not isinstance(token, str) or not token:
        return None
    token_digest = hash_token(token)
    now = time.time()
    with open_app_db(path) as conn:
        row = conn.execute(
            "SELECT u.user_id, u.username, u.created_at, u.is_admin, t.expires_at "
            "FROM auth_tokens t JOIN users u ON u.user_id = t.user_id "
            "WHERE t.token_hash = ?",
            (token_digest,),
        ).fetchone()
        if row is None:
            return None
        if float(row["expires_at"]) <= now:
            conn.execute(
                "DELETE FROM auth_tokens WHERE token_hash = ?",
                (token_digest,),
            )
            return None
    return _row_to_user(row)


def delete_auth_token(path: str | Path | None, token: str) -> None:
    """删除登录令牌（退出登录时调用）。"""
    if not isinstance(token, str) or not token:
        return
    with open_app_db(path) as conn:
        conn.execute(
            "DELETE FROM auth_tokens WHERE token_hash = ?",
            (hash_token(token),),
        )


def purge_expired_tokens(path: str | Path | None) -> int:
    """清理已过期的登录令牌，返回清理数量。"""
    now = time.time()
    with open_app_db(path) as conn:
        cursor = conn.execute(
            "DELETE FROM auth_tokens WHERE expires_at <= ?",
            (now,),
        )
        return int(cursor.rowcount or 0)


# ---------------------------------------------------------------------------
# 会话文本工具与记录
# ---------------------------------------------------------------------------


def generate_thread_id() -> str:
    """生成新的会话 / 线程 ID（``chat-`` + 12 位随机十六进制）。"""
    return f"chat-{uuid4().hex[:12]}"


def validate_thread_id(value: object) -> str:
    """校验会话 ID（即 thread_id）是否符合白名单规则。"""
    if not isinstance(value, str):
        raise ValueError("session_id 必须是字符串")
    stripped = value.strip()
    if not stripped:
        raise ValueError("session_id 不能为空")
    if len(stripped) > MAX_THREAD_ID_LENGTH or not THREAD_ID_PATTERN.fullmatch(stripped):
        raise ValueError("session_id 只能包含字母、数字、下划线和连字符，最长 128 字符")
    return stripped


def validate_session_title(value: object) -> str:
    """校验并规范化可选的会话标题；None/空白转为空字符串。"""
    if value is None:
        return ""
    if not isinstance(value, str):
        raise ValueError("title 必须是字符串或 null")
    stripped = value.strip()
    if len(stripped) > MAX_SESSION_TITLE_LENGTH:
        raise ValueError(
            f"title 长度不能超过 {MAX_SESSION_TITLE_LENGTH} 字符"
        )
    for char in stripped:
        code = ord(char)
        if (
            code == 0
            or code == 127
            or (code < 32 and char not in _ALLOWED_CONTROL_CHARS)
        ):
            raise ValueError("title 包含非法控制字符")
    return stripped


def _truncate_single_line(text: str, limit: int) -> str:
    """把文本折叠为单行并按字符数截断（截断时末尾保留 ``"..."``）。"""
    collapsed = " ".join(text.split())
    if not collapsed or limit <= 0:
        return ""
    if len(collapsed) <= limit:
        return collapsed
    if limit <= 3:
        return collapsed[:limit]
    return collapsed[: limit - 3] + "..."


def derive_session_title(
    question: str,
    limit: int = AUTO_TITLE_LENGTH,
) -> str:
    """根据首个用户问题生成单行标题（默认前 50 字）。"""
    if not isinstance(question, str):
        return ""
    return _truncate_single_line(question, limit)


def normalize_question_preview(
    question: str,
    limit: int = MAX_LAST_QUESTION_LENGTH,
) -> str:
    """把用户问题规范化为单行最近问题预览（默认前 200 字）。"""
    if not isinstance(question, str):
        return ""
    return _truncate_single_line(question, limit)


@dataclass(frozen=True)
class SessionRecord:
    """会话元数据快照（不可变对象）。"""

    session_id: str
    title: str
    last_question: str
    turn_count: int
    created_ts: float
    updated_ts: float

    def to_dict(self) -> dict[str, Any]:
        """转换为对外 JSON 字段（时间为 ISO-8601 UTC，thread_id 同 session_id）。"""
        return {
            "session_id": self.session_id,
            "thread_id": self.session_id,
            "title": self.title,
            "created_at": _format_timestamp(self.created_ts),
            "updated_at": _format_timestamp(self.updated_ts),
            "last_question": self.last_question,
            "turn_count": self.turn_count,
        }


# ---------------------------------------------------------------------------
# 图状态快照序列化（跨轮恢复上下文）
# ---------------------------------------------------------------------------


def _serialize_message(message: Any) -> dict[str, Any] | None:
    """把 LangChain 消息对象转为可 JSON 序列化的字典（仅保留 user/assistant）。"""
    if isinstance(message, HumanMessage):
        role = "user"
    elif isinstance(message, AIMessage):
        role = "assistant"
    else:
        return None
    raw_content = getattr(message, "content", "")
    content = raw_content if isinstance(raw_content, str) else str(raw_content)
    message_id = getattr(message, "id", None)
    item: dict[str, Any] = {"role": role, "content": content}
    if isinstance(message_id, str) and message_id:
        item["id"] = message_id
    return item


def serialize_graph_state(state: Mapping[str, Any]) -> dict[str, Any]:
    """提取并序列化跨轮需要的图状态字段。

    参数
    ----
    state:
        LangGraph 最终状态（``graph.get_state(config).values`` 或等价映射）。

    返回
    ----
    dict[str, Any]
        仅包含 ``messages / memory_summary / code / codes / time_scope``；
        messages 只保留 HumanMessage / AIMessage，附带 id（若存在）。
    """
    raw_messages = state.get("messages")
    messages: list[dict[str, Any]] = []
    if isinstance(raw_messages, (list, tuple)):
        # 只持久化用户/助手消息；工具消息等临时内容不写入会话历史。
        for message in raw_messages:
            item = _serialize_message(message)
            if item is not None:
                messages.append(item)

    raw_summary = state.get("memory_summary")
    summary = raw_summary if isinstance(raw_summary, str) else ""

    raw_code = state.get("code")
    code = raw_code if isinstance(raw_code, str) else ""

    raw_codes = state.get("codes")
    codes = [
        item for item in raw_codes if isinstance(item, str) and item
    ] if isinstance(raw_codes, (list, tuple)) else []

    raw_time_scope = state.get("time_scope")
    time_scope = (
        dict(raw_time_scope)
        if isinstance(raw_time_scope, Mapping)
        else {}
    )

    return {
        "messages": messages,
        "memory_summary": summary,
        "code": code,
        "codes": codes,
        "time_scope": time_scope,
    }


def deserialize_graph_state(data: Mapping[str, Any] | None) -> dict[str, Any]:
    """把 ``state_json`` 恢复为可传给 ``graph.stream`` 的初始状态字段。

    参数
    ----
    data:
        ``load_state()`` 返回的状态字典；None 或非 Mapping 时返回空字典。

    返回
    ----
    dict[str, Any]
        只包含非空的 ``messages``（重建 HumanMessage/AIMessage）、
        ``memory_summary``、``code``、``codes``、``time_scope``。
    """
    if not isinstance(data, Mapping):
        return {}
    restored: dict[str, Any] = {}

    raw_messages = data.get("messages")
    if isinstance(raw_messages, (list, tuple)):
        messages: list[Any] = []
        for item in raw_messages:
            if not isinstance(item, Mapping):
                continue
            content = item.get("content", "")
            if not isinstance(content, str):
                content = str(content)
            message_id = item.get("id")
            kwargs: dict[str, Any] = {"content": content}
            # 保留原消息 id，恢复后 add_messages/RemoveMessage 才能定位旧消息。
            if isinstance(message_id, str) and message_id:
                kwargs["id"] = message_id
            role = item.get("role")
            if role == "user":
                messages.append(HumanMessage(**kwargs))
            elif role == "assistant":
                messages.append(AIMessage(**kwargs))
        if messages:
            restored["messages"] = messages

    summary = data.get("memory_summary")
    if isinstance(summary, str) and summary:
        restored["memory_summary"] = summary

    code = data.get("code")
    if isinstance(code, str) and code:
        restored["code"] = code

    codes = data.get("codes")
    if isinstance(codes, (list, tuple)):
        normalized_codes = [
            item for item in codes if isinstance(item, str) and item
        ]
        if normalized_codes:
            restored["codes"] = normalized_codes

    time_scope = data.get("time_scope")
    if isinstance(time_scope, Mapping) and time_scope:
        restored["time_scope"] = dict(time_scope)

    return restored


def _build_turn_meta(state: Mapping[str, Any]) -> dict[str, Any]:
    """提取本轮回答需要随消息持久化的元信息（引用、意图、校验等）。"""
    meta: dict[str, Any] = {}
    raw_citations = state.get("citations")
    if isinstance(raw_citations, (list, tuple)):
        citations = [
            dict(item)
            for item in raw_citations
            if isinstance(item, Mapping) and item
        ]
        if citations:
            meta["citations"] = citations
    raw_intent = state.get("intent")
    if isinstance(raw_intent, str) and raw_intent:
        meta["intent"] = raw_intent
    if state.get("direct_reply") is True:
        meta["direct_reply"] = True
    raw_verify = state.get("verify_passed")
    if isinstance(raw_verify, bool):
        meta["verify_passed"] = raw_verify
    raw_retry = state.get("retry_count")
    if (
        isinstance(raw_retry, int)
        and not isinstance(raw_retry, bool)
        and raw_retry >= 0
    ):
        meta["retry_count"] = raw_retry
    return meta


def _merge_message_meta(
    new_messages: list[dict[str, Any]],
    old_messages: Any,
    state: Mapping[str, Any],
) -> list[dict[str, Any]]:
    """合并历史消息 meta，并把本轮回答的元信息挂到最后一条助手消息上。

    多轮会话中旧轮次的消息 meta 按消息 id（缺失时按位置 + 角色 + 文本）
    从旧快照继承；只有本轮答案文本与最后一条助手消息内容一致时，才把本轮
    ``citations / intent / ...`` 写入其 ``meta``，避免失败轮次覆盖旧元信息。
    """
    old_list = old_messages if isinstance(old_messages, (list, tuple)) else []
    old_by_id: dict[str, dict[str, Any]] = {}
    for item in old_list:
        if not isinstance(item, Mapping):
            continue
        message_id = item.get("id")
        meta = item.get("meta")
        if (
            isinstance(message_id, str)
            and message_id
            and isinstance(meta, Mapping)
            and meta
        ):
            old_by_id[message_id] = dict(meta)

    for index, item in enumerate(new_messages):
        if not isinstance(item, dict):
            continue
        meta = None
        message_id = item.get("id")
        if isinstance(message_id, str) and message_id in old_by_id:
            meta = old_by_id[message_id]
        elif index < len(old_list) and isinstance(old_list[index], Mapping):
            previous = old_list[index]
            candidate = previous.get("meta")
            if (
                previous.get("role") == item.get("role")
                and previous.get("content") == item.get("content")
                and isinstance(candidate, Mapping)
                and candidate
            ):
                meta = dict(candidate)
        if meta:
            item["meta"] = meta

    if (
        new_messages
        and isinstance(new_messages[-1], dict)
        and new_messages[-1].get("role") == "assistant"
    ):
        answer = state.get("answer")
        if (
            isinstance(answer, str)
            and answer
            and new_messages[-1].get("content") == answer
        ):
            turn_meta = _build_turn_meta(state)
            if turn_meta:
                new_messages[-1]["meta"] = turn_meta
            else:
                new_messages[-1].pop("meta", None)
    return new_messages


# 答案文本中 compose 生成的参考引用行：
# [1] 中国神华《2025年年度报告》第 33 页（doc_id: 1225064293）
_REFERENCE_LINE_PATTERN = re.compile(
    r"^\[(\d+)\]\s*(.+?)《(\d{4})年年度报告》第\s*(\d+)\s*页"
    r"（doc_id:\s*(\d+)）\s*$"
)


def _recover_citations_from_answer(content: str) -> list[dict[str, Any]]:
    """从旧版答案文本的「参考引用」段解析恢复结构化 citations；失败返回空列表。"""
    if not isinstance(content, str) or "参考引用" not in content:
        return []
    recovered: dict[int, dict[str, Any]] = {}
    for line in content.splitlines():
        match = _REFERENCE_LINE_PATTERN.match(line.strip())
        if match is None:
            continue
        number = int(match.group(1))
        if number <= 0 or number in recovered:
            continue
        recovered[number] = {
            "doc_id": match.group(5),
            "company_name": match.group(2).strip(),
            "report_year": int(match.group(3)),
            "page": int(match.group(4)),
        }
    if not recovered:
        return []
    if sorted(recovered) != list(range(1, len(recovered) + 1)):
        return []
    return [recovered[number] for number in sorted(recovered)]


def extract_messages_from_saved_state(
    state: Mapping[str, Any] | None,
) -> list[dict[str, Any]]:
    """从保存的状态快照中提取对外消息历史。

    每条消息包含 ``role / content``；助手消息若保存了 ``meta``，会附带
    ``citations / intent / direct_reply / verify_passed / retry_count``。
    对升级前保存、没有 meta 的老会话，会尝试从答案正文的「参考引用」
    文本段落解析恢复 ``citations``。
    """
    if not isinstance(state, Mapping):
        return []
    raw_messages = state.get("messages")
    if not isinstance(raw_messages, (list, tuple)):
        return []
    result: list[dict[str, Any]] = []
    for item in raw_messages:
        if not isinstance(item, Mapping):
            continue
        role = item.get("role")
        if role not in ("user", "assistant"):
            continue
        content = item.get("content", "")
        if not isinstance(content, str):
            content = str(content)
        entry: dict[str, Any] = {"role": role, "content": content}
        meta = item.get("meta")
        if isinstance(meta, Mapping):
            raw_citations = meta.get("citations")
            if isinstance(raw_citations, (list, tuple)):
                citations = [
                    dict(citation)
                    for citation in raw_citations
                    if isinstance(citation, Mapping) and citation
                ]
                if citations:
                    entry["citations"] = citations
            intent = meta.get("intent")
            if isinstance(intent, str) and intent:
                entry["intent"] = intent
            if meta.get("direct_reply") is True:
                entry["direct_reply"] = True
            verify_passed = meta.get("verify_passed")
            if isinstance(verify_passed, bool):
                entry["verify_passed"] = verify_passed
            retry_count = meta.get("retry_count")
            if (
                isinstance(retry_count, int)
                and not isinstance(retry_count, bool)
                and retry_count >= 0
            ):
                entry["retry_count"] = retry_count
        elif role == "assistant":
            recovered = _recover_citations_from_answer(content)
            if recovered:
                entry["citations"] = recovered
        result.append(entry)
    return result


# ---------------------------------------------------------------------------
# SQLite 会话存储
# ---------------------------------------------------------------------------


class SqliteSessionStore:
    """基于 SQLite 的会话注册表，按用户隔离并持久化状态快照。

    参数
    ----
    db_path:
        SQLite 文件路径；None 时使用 ``settings.app_db_path``。
    ttl_seconds:
        会话空闲过期秒数（> 0），达到该时长未活跃的会话会在后续访问时清理。
    max_sessions:
        每个用户最多保留的会话数量（>= 1）；超限时淘汰该用户最久未活跃会话。
    clock:
        返回 epoch 秒的时钟函数（测试可注入假时钟）。
    on_remove:
        会话被删除/过期/淘汰时的回调（用于清理 checkpointer thread 状态），
        在数据库事务提交后调用；异常只记 warning 不影响结果。
    """

    def __init__(
        self,
        db_path: str | Path | None = None,
        *,
        ttl_seconds: float = DEFAULT_SESSION_TTL_SECONDS,
        max_sessions: int = DEFAULT_MAX_SESSIONS,
        clock: Callable[[], float] = time.time,
        on_remove: Callable[[str], None] | None = None,
    ) -> None:
        if (
            isinstance(ttl_seconds, bool)
            or not isinstance(ttl_seconds, (int, float))
            or not math.isfinite(float(ttl_seconds))
            or ttl_seconds <= 0
        ):
            raise ValueError("ttl_seconds 必须是大于 0 的有限数")
        if (
            isinstance(max_sessions, bool)
            or not isinstance(max_sessions, int)
            or max_sessions <= 0
        ):
            raise ValueError("max_sessions 必须是正整数")
        self._db_path = resolve_app_db_path(db_path)
        self._ttl_seconds = float(ttl_seconds)
        self._max_sessions = max_sessions
        self._clock = clock
        self._on_remove = on_remove
        init_app_schema(self._db_path)

    # ------------------------------------------------------------------
    # 内部工具
    # ------------------------------------------------------------------

    def _now(self) -> float:
        """读取当前时间戳（epoch 秒）。"""
        return float(self._clock())

    def _is_expired_row(self, row: sqlite3.Row, now: float) -> bool:
        return now - float(row["updated_at"]) >= self._ttl_seconds

    def _purge_expired_conn(
        self,
        conn: sqlite3.Connection,
        now: float,
        user_id: str | None = None,
    ) -> list[str]:
        """删除过期会话行并返回被删除的 session_id 列表。"""
        threshold = now - self._ttl_seconds
        if user_id is None:
            rows = conn.execute(
                "SELECT session_id FROM sessions WHERE updated_at <= ?",
                (threshold,),
            ).fetchall()
        else:
            rows = conn.execute(
                "SELECT session_id FROM sessions WHERE user_id = ? AND updated_at <= ?",
                (user_id, threshold),
            ).fetchall()
        expired = [str(row["session_id"]) for row in rows]
        for session_id in expired:
            conn.execute(
                "DELETE FROM sessions WHERE session_id = ?",
                (session_id,),
            )
        return expired

    def _generate_unique_session_id(
        self,
        conn: sqlite3.Connection,
    ) -> str:
        """生成数据库中不存在的会话 ID。"""
        for _ in range(100):
            candidate = generate_thread_id()
            exists = conn.execute(
                "SELECT 1 FROM sessions WHERE session_id = ?",
                (candidate,),
            ).fetchone()
            if exists is None:
                return candidate
        raise RuntimeError("无法生成唯一的会话 ID")

    def _evict_for_user(
        self,
        conn: sqlite3.Connection,
        user_id: str,
        now: float,
    ) -> list[str]:
        """为新会话腾出该用户容量：淘汰最久未活跃会话。"""
        evicted: list[str] = []
        while True:
            count_row = conn.execute(
                "SELECT COUNT(*) AS c FROM sessions WHERE user_id = ?",
                (user_id,),
            ).fetchone()
            count = int(count_row["c"]) if count_row is not None else 0
            if count < self._max_sessions:
                break
            oldest = conn.execute(
                "SELECT session_id FROM sessions WHERE user_id = ? "
                "ORDER BY updated_at ASC, created_at ASC, session_id ASC LIMIT 1",
                (user_id,),
            ).fetchone()
            if oldest is None:
                break
            session_id = str(oldest["session_id"])
            conn.execute(
                "DELETE FROM sessions WHERE session_id = ?",
                (session_id,),
            )
            evicted.append(session_id)
        return evicted

    def _row_to_record(self, row: sqlite3.Row) -> SessionRecord:
        """把 sessions 行转换为不可变会话快照。"""
        return SessionRecord(
            session_id=str(row["session_id"]),
            title=str(row["title"]),
            last_question=str(row["last_question"]),
            turn_count=int(row["turn_count"]),
            created_ts=float(row["created_at"]),
            updated_ts=float(row["updated_at"]),
        )

    def _notify_removed(self, session_ids: list[str]) -> None:
        """在数据库事务外依次调用移除回调；异常只记 warning。"""
        if not self._on_remove or not session_ids:
            return
        for session_id in dict.fromkeys(session_ids):
            try:
                self._on_remove(session_id)
            except Exception as exc:  # noqa: BLE001 - 回调失败不影响会话管理
                logger.warning(
                    "会话移除回调执行失败（session_id=%s）：%s: %s",
                    session_id,
                    type(exc).__name__,
                    exc,
                )

    # ------------------------------------------------------------------
    # 公开接口
    # ------------------------------------------------------------------

    def create(
        self,
        user_id: str,
        *,
        title: str = "",
        session_id: str | None = None,
    ) -> SessionRecord:
        """为指定用户显式创建一个空会话。"""
        normalized_title = validate_session_title(title)
        target_id: str | None = None
        if session_id is not None:
            target_id = validate_thread_id(session_id)
        now = self._now()
        removed: list[str] = []
        with open_app_db(self._db_path) as conn:
            # 显式指定 session_id 时先检查是否已被未过期会话占用。
            if target_id is not None:
                existing = conn.execute(
                    "SELECT updated_at FROM sessions WHERE session_id = ?",
                    (target_id,),
                ).fetchone()
                if existing is not None and not self._is_expired_row(existing, now):
                    raise ValueError(f"会话已存在: {target_id}")
            # 创建前先清理过期会话，并按每用户容量上限淘汰最久未活跃会话。
            removed.extend(self._purge_expired_conn(conn, now))
            if target_id is None:
                target_id = self._generate_unique_session_id(conn)
            removed.extend(self._evict_for_user(conn, user_id, now))
            conn.execute(
                "INSERT INTO sessions (session_id, user_id, title, last_question, "
                "turn_count, created_at, updated_at, state_json) "
                "VALUES (?, ?, ?, ?, 0, ?, ?, '{}')",
                (target_id, user_id, normalized_title, "", now, now),
            )
            row = conn.execute(
                "SELECT * FROM sessions WHERE session_id = ?",
                (target_id,),
            ).fetchone()
            record = self._row_to_record(row)
        self._notify_removed(removed)
        return record

    def ensure(
        self,
        user_id: str,
        session_id: str,
        *,
        question: str | None = None,
    ) -> tuple[SessionRecord, bool]:
        """确保会话存在并记录一次聊天请求（`/chat` 入口使用）。"""
        validated = validate_thread_id(session_id)
        title_preview = (
            derive_session_title(question) if isinstance(question, str) else ""
        )
        question_preview = (
            normalize_question_preview(question)
            if isinstance(question, str)
            else ""
        )
        now = self._now()
        removed: list[str] = []
        with open_app_db(self._db_path) as conn:
            removed.extend(self._purge_expired_conn(conn, now))
            row = conn.execute(
                "SELECT * FROM sessions WHERE session_id = ?",
                (validated,),
            ).fetchone()
            if row is not None:
                # 所有续聊都必须校验归属，防止通过 thread_id 读取/写入他人会话。
                if str(row["user_id"]) != user_id:
                    raise SessionOwnershipError("会话属于其他用户")
                updated = replace(
                    self._row_to_record(row),
                    title=(
                        str(row["title"])
                        or title_preview
                    ),
                    last_question=(
                        question_preview or str(row["last_question"])
                    ),
                    turn_count=int(row["turn_count"]) + 1,
                    updated_ts=now,
                )
                conn.execute(
                    "UPDATE sessions SET title = ?, last_question = ?, "
                    "turn_count = ?, updated_at = ? WHERE session_id = ?",
                    (
                        updated.title,
                        updated.last_question,
                        updated.turn_count,
                        updated.updated_ts,
                        validated,
                    ),
                )
                record = updated
                created = False
            else:
                removed.extend(self._evict_for_user(conn, user_id, now))
                conn.execute(
                    "INSERT INTO sessions (session_id, user_id, title, "
                    "last_question, turn_count, created_at, updated_at, state_json) "
                    "VALUES (?, ?, ?, ?, 1, ?, ?, '{}')",
                    (
                        validated,
                        user_id,
                        title_preview,
                        question_preview,
                        now,
                        now,
                    ),
                )
                row = conn.execute(
                    "SELECT * FROM sessions WHERE session_id = ?",
                    (validated,),
                ).fetchone()
                record = self._row_to_record(row)
                created = True
        self._notify_removed(removed)
        return record, created

    def get(self, user_id: str, session_id: str) -> SessionRecord | None:
        """按用户与会话 ID 查询会话快照；不存在、非本人或已过期返回 None。"""
        now = self._now()
        removed: list[str] = []
        with open_app_db(self._db_path) as conn:
            removed.extend(self._purge_expired_conn(conn, now))
            row = conn.execute(
                "SELECT * FROM sessions WHERE session_id = ? AND user_id = ?",
                (session_id, user_id),
            ).fetchone()
            record = self._row_to_record(row) if row is not None else None
        self._notify_removed(removed)
        return record

    def list(
        self,
        user_id: str,
        *,
        limit: int = DEFAULT_SESSION_LIST_LIMIT,
        offset: int = 0,
    ) -> tuple[list[SessionRecord], int]:
        """分页查询指定用户的会话列表，按最近活跃时间倒序。"""
        if isinstance(limit, bool) or not isinstance(limit, int) or limit <= 0:
            raise ValueError("limit 必须是正整数")
        if isinstance(offset, bool) or not isinstance(offset, int) or offset < 0:
            raise ValueError("offset 必须是非负整数")
        now = self._now()
        removed: list[str] = []
        with open_app_db(self._db_path) as conn:
            removed.extend(self._purge_expired_conn(conn, now, user_id))
            total_row = conn.execute(
                "SELECT COUNT(*) AS c FROM sessions WHERE user_id = ?",
                (user_id,),
            ).fetchone()
            total = int(total_row["c"]) if total_row is not None else 0
            rows = conn.execute(
                "SELECT * FROM sessions WHERE user_id = ? "
                "ORDER BY updated_at DESC, created_at DESC, session_id ASC "
                "LIMIT ? OFFSET ?",
                (user_id, limit, offset),
            ).fetchall()
            records = [self._row_to_record(row) for row in rows]
        self._notify_removed(removed)
        return records, total

    def delete(self, user_id: str, session_id: str) -> bool:
        """删除指定用户的会话；不存在、非本人或已过期返回 False。"""
        now = self._now()
        removed: list[str] = []
        with open_app_db(self._db_path) as conn:
            removed.extend(self._purge_expired_conn(conn, now))
            cursor = conn.execute(
                "DELETE FROM sessions WHERE session_id = ? AND user_id = ?",
                (session_id, user_id),
            )
            deleted = int(cursor.rowcount or 0) > 0
            if deleted:
                removed.append(session_id)
        self._notify_removed(removed)
        return deleted

    def purge_expired(self) -> int:
        """清理所有过期会话，返回清理数量。"""
        now = self._now()
        with open_app_db(self._db_path) as conn:
            removed = self._purge_expired_conn(conn, now)
        self._notify_removed(removed)
        return len(removed)

    def count(self, user_id: str | None = None) -> int:
        """返回有效会话数量（可选按用户统计）。"""
        now = self._now()
        with open_app_db(self._db_path) as conn:
            removed = self._purge_expired_conn(conn, now)
            if user_id is None:
                row = conn.execute("SELECT COUNT(*) AS c FROM sessions").fetchone()
            else:
                row = conn.execute(
                    "SELECT COUNT(*) AS c FROM sessions WHERE user_id = ?",
                    (user_id,),
                ).fetchone()
            total = int(row["c"]) if row is not None else 0
        self._notify_removed(removed)
        return total

    def save_state(self, session_id: str, state: Mapping[str, Any]) -> None:
        """把图状态快照序列化后保存到会话的 state_json（会话不存在时忽略）。

        同时把本轮回答的引用/意图/校验等元信息挂到最后一条助手消息的
        ``meta`` 上，并合并历史轮次已保存的 ``meta``，保证重启后历史会话
        仍能展示参考文献与下载链接。
        """
        payload = serialize_graph_state(state)
        existing = self.load_state(session_id)
        messages = payload.get("messages")
        if isinstance(messages, list):
            payload["messages"] = _merge_message_meta(
                messages,
                existing.get("messages"),
                state,
            )
        serialized = json.dumps(payload, ensure_ascii=False)
        with open_app_db(self._db_path) as conn:
            conn.execute(
                "UPDATE sessions SET state_json = ? WHERE session_id = ?",
                (serialized, session_id),
            )

    def load_state(self, session_id: str) -> dict[str, Any]:
        """读取会话保存的状态快照；不存在或 JSON 损坏时返回空字典。"""
        with open_app_db(self._db_path) as conn:
            row = conn.execute(
                "SELECT state_json FROM sessions WHERE session_id = ?",
                (session_id,),
            ).fetchone()
        if row is None:
            return {}
        raw = row["state_json"]
        if not isinstance(raw, str) or not raw:
            return {}
        try:
            parsed = json.loads(raw)
        except ValueError:
            return {}
        return parsed if isinstance(parsed, dict) else {}

    def has_state(self, session_id: str) -> bool:
        """会话是否已保存过非空消息历史（用于判断是否需要恢复上下文）。"""
        state = self.load_state(session_id)
        messages = state.get("messages")
        return isinstance(messages, list) and len(messages) > 0


# 兼容旧命名：路由层 / 测试以 SessionStore 引用 SQLite 实现。
SessionStore = SqliteSessionStore
