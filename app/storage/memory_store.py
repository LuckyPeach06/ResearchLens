"""基于 SQLite 的跨会话长期记忆存储。

本模块负责用户偏好与历史分析摘要的持久化，数据保存在应用状态库
``data/app_state.db`` 的 ``user_memories`` 表中（表结构定义见
``app.storage.app_db.APP_DB_SCHEMA_SQL``），不引入第三方依赖。

核心约定
--------
1. **按用户隔离**：所有查询、更新、删除都以 ``user_id`` 过滤；读取/删除
   其他用户的记录返回空或 False，不泄露存在性；
2. **冲突以最新为准**：同一 ``(user_id, kind='preference', memory_key)``
   重复写入时更新原记录内容与时间；分析摘要按 ``code + period + 规范化
   问题`` 的指纹做 key，同一公司/报告期/问题再次回答时覆盖为最新结论；
3. **条数上限与过期**：写入后按类别淘汰超出 ``max_preferences`` /
   ``max_analysis`` 的最旧记录；每条记录写入 ``expires_at``，读取时过滤
   过期项，写入与显式 ``purge_expired`` 时清理过期行；
4. **写入清洗**：文本去除首尾空白、合并连续空白、按字段长度截断，并复用
   API 层的 ``redact_sensitive_text`` 对疑似密钥脱敏；``memory_key`` 只允许
   ``[a-z0-9_:-]``；
5. **损坏容错**：``citations_json`` 解析失败时记录 warning 并降级为空列表，
   不影响列表读取；数据库连接与异常由调用方处理，聊天/接口层统一做旁路
   容错（失败不阻断业务回答）。
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
import time
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any
from uuid import uuid4

from app.api.guard import redact_sensitive_text
from app.common.validation import validate_positive_int
from app.config import settings
from app.storage.app_db import open_app_db

logger = logging.getLogger(__name__)

# 记忆类别常量：用户偏好 / 历史分析摘要。
MEMORY_KIND_PREFERENCE = "preference"
MEMORY_KIND_ANALYSIS = "analysis"
MEMORY_KINDS = frozenset({MEMORY_KIND_PREFERENCE, MEMORY_KIND_ANALYSIS})

# memory_key 白名单：小写字母、数字、下划线、冒号、连字符，最长 64。
MEMORY_KEY_PATTERN = re.compile(r"^[a-z0-9_:-]{1,64}$")

# 各字段保存长度上限。
MAX_PREFERENCE_CONTENT_LENGTH = 300
MAX_ANALYSIS_CONCLUSION_LENGTH = 500
MAX_MEMORY_QUESTION_LENGTH = 200
MAX_COMPANY_NAME_LENGTH = 100
MAX_CODE_LENGTH = 32
MAX_PERIOD_LENGTH = 32
MAX_TRACE_ID_LENGTH = 128
MAX_CITATIONS = 5

# 默认条数上限与 TTL（秒，默认 90 天）；调用方未显式传入时读取 settings。
DEFAULT_MAX_PREFERENCES = 20
DEFAULT_MAX_ANALYSIS = 50
DEFAULT_MEMORY_TTL_SECONDS = 7776000.0

__all__ = [
    "DEFAULT_MAX_ANALYSIS",
    "DEFAULT_MAX_PREFERENCES",
    "DEFAULT_MEMORY_TTL_SECONDS",
    "MAX_ANALYSIS_CONCLUSION_LENGTH",
    "MAX_CITATIONS",
    "MAX_MEMORY_QUESTION_LENGTH",
    "MAX_PREFERENCE_CONTENT_LENGTH",
    "MEMORY_KINDS",
    "MEMORY_KIND_ANALYSIS",
    "MEMORY_KIND_PREFERENCE",
    "MEMORY_KEY_PATTERN",
    "SqliteMemoryStore",
    "validate_memory_key",
]


# ---------------------------------------------------------------------------
# 字段校验与清洗
# ---------------------------------------------------------------------------

def _validate_user_id(user_id: object) -> str:
    """校验 user_id 为非空字符串并返回去除首尾空白后的值。"""
    if not isinstance(user_id, str) or not user_id.strip():
        raise ValueError("user_id 必须是非空字符串")
    return user_id.strip()


def validate_memory_key(key: object) -> str:
    """校验偏好/记忆 key 格式。

    参数
    ----
    key:
        待校验的 memory_key；必须匹配 ``[a-z0-9_:-]{1,64}``。

    返回
    ----
    str
        去除首尾空白后的合法 key。

    异常
    ----
    ValueError
        key 不是字符串、为空或不满足白名单格式时抛出。
    """
    if not isinstance(key, str) or not key.strip():
        raise ValueError("memory key 必须是非空字符串")
    normalized = key.strip()
    if not MEMORY_KEY_PATTERN.fullmatch(normalized):
        raise ValueError(
            "memory key 只能包含小写字母、数字、下划线、冒号或连字符，"
            "长度 1~64"
        )
    return normalized


def _validate_kind(kind: object, *, optional: bool = False) -> str | None:
    """校验记忆类别；optional=True 时允许 None。"""
    if kind is None and optional:
        return None
    if not isinstance(kind, str) or kind not in MEMORY_KINDS:
        allowed = ", ".join(sorted(MEMORY_KINDS))
        raise ValueError(f"kind 必须是以下之一：{allowed}")
    return kind


def _clean_text(
    value: object,
    *,
    field: str,
    max_length: int,
    required: bool = True,
) -> str | None:
    """清洗并截断文本字段，同时脱敏疑似密钥。

    参数
    ----
    value:
        原始值；required=False 时允许 None。
    field:
        字段名，用于错误信息。
    max_length:
        最大保存长度（字符）；超出部分截断。
    required:
        是否要求清洗后非空。

    返回
    ----
    str | None
        合并空白、去除首尾空白、脱敏并截断后的文本；可选字段为空时返回
        None。

    异常
    ----
    ValueError
        类型不是字符串，或必填字段清洗后为空时抛出。
    """
    if value is None:
        if required:
            raise ValueError(f"{field} 不能为空")
        return None
    if not isinstance(value, str):
        raise ValueError(f"{field} 必须是字符串")
    normalized = " ".join(value.split())
    if not normalized:
        if required:
            raise ValueError(f"{field} 不能为空")
        return None
    if len(normalized) > max_length:
        normalized = normalized[:max_length].rstrip()
    redacted = redact_sensitive_text(normalized)
    if not isinstance(redacted, str):
        redacted = normalized
    return redacted or None


def _clean_citations(citations: object) -> list[dict[str, Any]]:
    """把引用列表裁剪为安全的定位字段列表（最多 5 条）。

    参数
    ----
    citations:
        调用方传入的引用列表；非列表/元组时按空列表处理。

    返回
    ----
    list[dict[str, Any]]
        仅保留 ``doc_id / company_name / report_year / page`` 中非空字段
        的字典列表；忽略非字典元素与超长字符串。
    """
    if not isinstance(citations, (list, tuple)):
        return []
    cleaned: list[dict[str, Any]] = []
    for item in citations:
        if not isinstance(item, Mapping):
            continue
        entry: dict[str, Any] = {}
        doc_id = item.get("doc_id")
        if isinstance(doc_id, (str, int)) and not isinstance(doc_id, bool):
            doc_text = str(doc_id).strip()
            if doc_text:
                entry["doc_id"] = doc_text[:64]
        company_name = item.get("company_name")
        if isinstance(company_name, str) and company_name.strip():
            entry["company_name"] = " ".join(company_name.split())[:100]
        report_year = item.get("report_year")
        if isinstance(report_year, int) and not isinstance(report_year, bool):
            entry["report_year"] = report_year
        elif isinstance(report_year, str) and report_year.strip().isdigit():
            entry["report_year"] = int(report_year.strip())
        page = item.get("page")
        if isinstance(page, int) and not isinstance(page, bool):
            entry["page"] = page
        elif isinstance(page, str) and page.strip().isdigit():
            entry["page"] = int(page.strip())
        if not entry:
            continue
        cleaned.append(entry)
        if len(cleaned) >= MAX_CITATIONS:
            break
    return cleaned


def _parse_citations(raw: object) -> list[dict[str, Any]]:
    """容错解析 citations_json 文本；损坏时返回空列表并记 warning。"""
    if not isinstance(raw, str) or not raw.strip():
        return []
    try:
        parsed = json.loads(raw)
    except (TypeError, ValueError) as exc:
        logger.warning("长期记忆 citations_json 解析失败，已忽略：%s", exc)
        return []
    if not isinstance(parsed, list):
        logger.warning("长期记忆 citations_json 不是列表，已忽略")
        return []
    return [item for item in parsed if isinstance(item, dict)]


def _analysis_fingerprint(
    code: str | None,
    period: str | None,
    question: str | None,
) -> str:
    """计算分析摘要的去重指纹（SHA1 前 16 位十六进制）。

    参数
    ----
    code:
        股票代码；缺失时用空字符串。
    period:
        报告期；缺失时用空字符串。
    question:
        规范化后的用户问题；缺失时用空字符串。

    返回
    ----
    str
        16 位十六进制指纹，作为 ``memory_key`` 保存。
    """
    raw = f"{code or ''}|{period or ''}|{question or ''}"
    return hashlib.sha1(raw.encode("utf-8")).hexdigest()[:16]


def _row_to_record(row: Any) -> dict[str, Any]:
    """把 SQLite 行转换为对外记忆字典（解析 citations_json）。"""
    return {
        "memory_id": row["memory_id"],
        "user_id": row["user_id"],
        "kind": row["kind"],
        "key": row["memory_key"],
        "content": row["content"],
        "code": row["code"],
        "company_name": row["company_name"],
        "period": row["period"],
        "question": row["question"],
        "citations": _parse_citations(row["citations_json"]),
        "trace_id": row["trace_id"],
        "session_id": row["session_id"],
        "created_at": row["created_at"],
        "updated_at": row["updated_at"],
        "expires_at": row["expires_at"],
    }


class SqliteMemoryStore:
    """长期记忆 SQLite 存储：偏好 upsert、分析摘要保存、列表与清理。

    参数
    ----
    db_path:
        应用状态 SQLite 路径；None 时使用 ``settings.app_db_path``（默认
        ``data/app_state.db``）。要求调用方已通过 ``init_app_schema()`` 建表。
    clock:
        可注入时钟函数，默认 ``time.time``，用于测试 TTL 与排序。
    max_preferences:
        每用户偏好条数上限；None 时读取 ``settings.memory_max_preferences``。
    max_analysis:
        每用户分析摘要条数上限；None 时读取
        ``settings.memory_max_analysis``。
    ttl_seconds:
        记忆过期时间（秒）；None 时读取 ``settings.memory_ttl_seconds``。
    """

    def __init__(
        self,
        db_path: str | Path | None = None,
        *,
        clock: Callable[[], float] = time.time,
        max_preferences: int | None = None,
        max_analysis: int | None = None,
        ttl_seconds: float | None = None,
    ) -> None:
        """保存存储路径、时钟与条数/TTL 配置。"""
        if not callable(clock):
            raise ValueError("clock 必须是可调用对象")
        # 未显式传参时从全局配置读取条数上限与 TTL，并按正整数规则校验。
        resolved_max_preferences = (
            max_preferences
            if max_preferences is not None
            else getattr(
                settings,
                "memory_max_preferences",
                DEFAULT_MAX_PREFERENCES,
            )
        )
        resolved_max_analysis = (
            max_analysis
            if max_analysis is not None
            else getattr(
                settings,
                "memory_max_analysis",
                DEFAULT_MAX_ANALYSIS,
            )
        )
        resolved_ttl = (
            ttl_seconds
            if ttl_seconds is not None
            else getattr(
                settings,
                "memory_ttl_seconds",
                DEFAULT_MEMORY_TTL_SECONDS,
            )
        )
        try:
            self._max_preferences = validate_positive_int(
                resolved_max_preferences,
                "max_preferences",
            )
            self._max_analysis = validate_positive_int(
                resolved_max_analysis,
                "max_analysis",
            )
        except ValueError as exc:
            raise ValueError(f"记忆条数上限配置非法：{exc}") from exc
        if (
            isinstance(resolved_ttl, bool)
            or not isinstance(resolved_ttl, (int, float))
            or float(resolved_ttl) <= 0
        ):
            raise ValueError("ttl_seconds 必须大于 0")

        self._db_path = db_path
        self._clock = clock
        self._ttl_seconds = float(resolved_ttl)

    # ------------------------------------------------------------------
    # 内部辅助
    # ------------------------------------------------------------------

    def _now(self) -> float:
        """返回当前时间戳（秒）。"""
        return float(self._clock())

    def _expires_at(self, now: float) -> float:
        """计算新写入记录的过期时间戳。"""
        return now + self._ttl_seconds

    @staticmethod
    def _purge_expired_conn(
        conn: Any,
        now: float,
        user_id: str | None = None,
    ) -> int:
        """在给定连接上删除已过期记忆，返回删除条数。"""
        # 过期清理可按用户限定，也可全局清理；只删除 expires_at 已到期的记录。
        if user_id is None:
            cursor = conn.execute(
                "DELETE FROM user_memories "
                "WHERE expires_at IS NOT NULL AND expires_at <= ?",
                (now,),
            )
        else:
            cursor = conn.execute(
                "DELETE FROM user_memories "
                "WHERE expires_at IS NOT NULL AND expires_at <= ? "
                "AND user_id = ?",
                (now, user_id),
            )
        return int(cursor.rowcount or 0)

    @staticmethod
    def _prune_kind_conn(
        conn: Any,
        user_id: str,
        kind: str,
        limit: int,
    ) -> int:
        """按更新时间保留最新 limit 条，删除该类别更旧的记录。"""
        rows = conn.execute(
            """
            SELECT memory_id
            FROM user_memories
            WHERE user_id = ? AND kind = ?
            ORDER BY updated_at DESC, created_at DESC, memory_id DESC
            """,
            (user_id, kind),
        ).fetchall()
        # 只保留最新 limit 条，超出的旧记录按 id 批量删除（参数化占位符）。
        excess_ids = [row["memory_id"] for row in rows[limit:]]
        if not excess_ids:
            return 0
        placeholders = ", ".join("?" for _ in excess_ids)
        cursor = conn.execute(
            f"DELETE FROM user_memories WHERE memory_id IN ({placeholders})",
            excess_ids,
        )
        return int(cursor.rowcount or 0)

    @staticmethod
    def _fetch_record_conn(
        conn: Any,
        user_id: str,
        memory_id: str,
    ) -> dict[str, Any] | None:
        """按 user_id + memory_id 读取单条记录。"""
        row = conn.execute(
            "SELECT * FROM user_memories WHERE user_id = ? AND memory_id = ?",
            (user_id, memory_id),
        ).fetchone()
        return _row_to_record(row) if row is not None else None

    # ------------------------------------------------------------------
    # 偏好读写
    # ------------------------------------------------------------------

    def upsert_preference(
        self,
        user_id: str,
        key: str,
        content: str,
    ) -> dict[str, Any]:
        """新增或更新用户偏好；相同 key 以最新内容覆盖。

        参数
        ----
        user_id:
            所属用户 ID。
        key:
            偏好分类 key，例如 ``output_format`` / ``focus_metrics``。
        content:
            偏好内容；会合并空白、截断到 300 字并脱敏。

        返回
        ----
        dict[str, Any]
            保存后的记忆记录（含 ``memory_id`` / ``key`` / ``content`` 等）。

        异常
        ----
        ValueError
            用户 ID、key 或 content 不合法时抛出。
        """
        user_id = _validate_user_id(user_id)
        key = validate_memory_key(key)
        cleaned_content = _clean_text(
            content,
            field="content",
            max_length=MAX_PREFERENCE_CONTENT_LENGTH,
            required=True,
        )
        now = self._now()
        expires_at = self._expires_at(now)
        with open_app_db(self._db_path) as conn:
            self._purge_expired_conn(conn, now, user_id)
            existing = conn.execute(
                """
                SELECT memory_id
                FROM user_memories
                WHERE user_id = ? AND kind = ? AND memory_key = ?
                """,
                (user_id, MEMORY_KIND_PREFERENCE, key),
            ).fetchone()
            if existing is not None:
                memory_id = str(existing["memory_id"])
                conn.execute(
                    """
                    UPDATE user_memories
                    SET content = ?, updated_at = ?, expires_at = ?
                    WHERE memory_id = ? AND user_id = ?
                    """,
                    (cleaned_content, now, expires_at, memory_id, user_id),
                )
            else:
                memory_id = uuid4().hex
                conn.execute(
                    """
                    INSERT INTO user_memories (
                        memory_id, user_id, kind, memory_key, content,
                        created_at, updated_at, expires_at
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        memory_id,
                        user_id,
                        MEMORY_KIND_PREFERENCE,
                        key,
                        cleaned_content,
                        now,
                        now,
                        expires_at,
                    ),
                )
            self._prune_kind_conn(
                conn,
                user_id,
                MEMORY_KIND_PREFERENCE,
                self._max_preferences,
            )
            record = self._fetch_record_conn(conn, user_id, memory_id)
        if record is None:  # pragma: no cover - 正常写入后必然存在
            raise RuntimeError("保存长期记忆偏好失败")
        return record

    def delete_preference(self, user_id: str, key: str) -> bool:
        """删除指定用户的某类偏好。

        返回
        ----
        bool
            存在并删除返回 True；不存在或属于其他用户返回 False。
        """
        user_id = _validate_user_id(user_id)
        key = validate_memory_key(key)
        with open_app_db(self._db_path) as conn:
            cursor = conn.execute(
                "DELETE FROM user_memories "
                "WHERE user_id = ? AND kind = ? AND memory_key = ?",
                (user_id, MEMORY_KIND_PREFERENCE, key),
            )
            return int(cursor.rowcount or 0) > 0

    # ------------------------------------------------------------------
    # 历史分析摘要
    # ------------------------------------------------------------------

    def save_analysis(
        self,
        user_id: str,
        *,
        code: str | None,
        company_name: str | None,
        period: str | None,
        question: str | None,
        conclusion: str,
        citations: Sequence[Mapping[str, Any]] | None = None,
        trace_id: str | None = None,
        session_id: str | None = None,
    ) -> dict[str, Any]:
        """保存或更新一条历史分析摘要。

        以 ``code + period + 规范化问题`` 的指纹作为 ``memory_key``：相同
        公司、报告期和问题再次回答时覆盖旧摘要，保证最新结论优先。

        参数
        ----
        user_id:
            所属用户 ID。
        code / company_name / period / question:
            分析与问题定位信息；可为空，文本会截断。
        conclusion:
            结论摘要，必填，最多 500 字。
        citations:
            引用定位列表；只保留 ``doc_id / company_name / report_year /
            page``，最多 5 条。
        trace_id / session_id:
            可选的链路与会话 ID。

        返回
        ----
        dict[str, Any]
            保存后的分析记忆记录。

        异常
        ----
        ValueError
            用户 ID、结论或可选字段类型不合法时抛出。
        """
        user_id = _validate_user_id(user_id)
        cleaned_code = _clean_text(
            code,
            field="code",
            max_length=MAX_CODE_LENGTH,
            required=False,
        )
        cleaned_company = _clean_text(
            company_name,
            field="company_name",
            max_length=MAX_COMPANY_NAME_LENGTH,
            required=False,
        )
        cleaned_period = _clean_text(
            period,
            field="period",
            max_length=MAX_PERIOD_LENGTH,
            required=False,
        )
        cleaned_question = _clean_text(
            question,
            field="question",
            max_length=MAX_MEMORY_QUESTION_LENGTH,
            required=False,
        )
        cleaned_conclusion = _clean_text(
            conclusion,
            field="conclusion",
            max_length=MAX_ANALYSIS_CONCLUSION_LENGTH,
            required=True,
        )
        cleaned_trace_id = _clean_text(
            trace_id,
            field="trace_id",
            max_length=MAX_TRACE_ID_LENGTH,
            required=False,
        )
        cleaned_session_id = _clean_text(
            session_id,
            field="session_id",
            max_length=MAX_TRACE_ID_LENGTH,
            required=False,
        )
        cleaned_citations = _clean_citations(citations)
        citations_json = json.dumps(cleaned_citations, ensure_ascii=False)
        memory_key = _analysis_fingerprint(
            cleaned_code,
            cleaned_period,
            cleaned_question,
        )

        now = self._now()
        expires_at = self._expires_at(now)
        with open_app_db(self._db_path) as conn:
            self._purge_expired_conn(conn, now, user_id)
            existing = conn.execute(
                """
                SELECT memory_id
                FROM user_memories
                WHERE user_id = ? AND kind = ? AND memory_key = ?
                """,
                (user_id, MEMORY_KIND_ANALYSIS, memory_key),
            ).fetchone()
            if existing is not None:
                memory_id = str(existing["memory_id"])
                conn.execute(
                    """
                    UPDATE user_memories
                    SET content = ?, code = ?, company_name = ?, period = ?,
                        question = ?, citations_json = ?, trace_id = ?,
                        session_id = ?, updated_at = ?, expires_at = ?
                    WHERE memory_id = ? AND user_id = ?
                    """,
                    (
                        cleaned_conclusion,
                        cleaned_code,
                        cleaned_company,
                        cleaned_period,
                        cleaned_question,
                        citations_json,
                        cleaned_trace_id,
                        cleaned_session_id,
                        now,
                        expires_at,
                        memory_id,
                        user_id,
                    ),
                )
            else:
                memory_id = uuid4().hex
                conn.execute(
                    """
                    INSERT INTO user_memories (
                        memory_id, user_id, kind, memory_key, content,
                        code, company_name, period, question,
                        citations_json, trace_id, session_id,
                        created_at, updated_at, expires_at
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        memory_id,
                        user_id,
                        MEMORY_KIND_ANALYSIS,
                        memory_key,
                        cleaned_conclusion,
                        cleaned_code,
                        cleaned_company,
                        cleaned_period,
                        cleaned_question,
                        citations_json,
                        cleaned_trace_id,
                        cleaned_session_id,
                        now,
                        now,
                        expires_at,
                    ),
                )
            self._prune_kind_conn(
                conn,
                user_id,
                MEMORY_KIND_ANALYSIS,
                self._max_analysis,
            )
            record = self._fetch_record_conn(conn, user_id, memory_id)
        if record is None:  # pragma: no cover - 正常写入后必然存在
            raise RuntimeError("保存长期分析记忆失败")
        return record

    # ------------------------------------------------------------------
    # 查询、删除与清理
    # ------------------------------------------------------------------

    def list_memories(
        self,
        user_id: str,
        *,
        kind: str | None = None,
        limit: int = 100,
        include_expired: bool = False,
    ) -> list[dict[str, Any]]:
        """列出当前用户未过期的长期记忆（按更新时间倒序）。

        参数
        ----
        user_id:
            当前用户 ID。
        kind:
            可选类别过滤：``preference`` / ``analysis``。
        limit:
            最大返回条数，正整数。
        include_expired:
            是否包含已过期记录；默认过滤。

        返回
        ----
        list[dict[str, Any]]
            记忆记录列表；用户不存在或没有记录时返回空列表。
        """
        user_id = _validate_user_id(user_id)
        kind = _validate_kind(kind, optional=True)
        try:
            normalized_limit = validate_positive_int(limit, "limit")
        except ValueError as exc:
            raise ValueError(f"limit 非法：{exc}") from exc

        now = self._now()
        sql = "SELECT * FROM user_memories WHERE user_id = ?"
        params: list[Any] = [user_id]
        if kind is not None:
            sql += " AND kind = ?"
            params.append(kind)
        if not include_expired:
            sql += " AND (expires_at IS NULL OR expires_at > ?)"
            params.append(now)
        sql += (
            " ORDER BY updated_at DESC, created_at DESC, memory_id DESC"
            " LIMIT ?"
        )
        params.append(normalized_limit)
        with open_app_db(self._db_path) as conn:
            rows = conn.execute(sql, params).fetchall()
        return [_row_to_record(row) for row in rows]

    def delete_memory(self, user_id: str, memory_id: str) -> bool:
        """删除当前用户的一条记忆；非本人记录不会删除。

        返回
        ----
        bool
            删除成功返回 True；记录不存在或属于其他用户返回 False。
        """
        user_id = _validate_user_id(user_id)
        if not isinstance(memory_id, str) or not memory_id.strip():
            raise ValueError("memory_id 必须是非空字符串")
        normalized_id = memory_id.strip()
        with open_app_db(self._db_path) as conn:
            cursor = conn.execute(
                "DELETE FROM user_memories WHERE user_id = ? AND memory_id = ?",
                (user_id, normalized_id),
            )
            return int(cursor.rowcount or 0) > 0

    def clear_memories(
        self,
        user_id: str,
        *,
        kind: str | None = None,
    ) -> int:
        """清空当前用户的长期记忆（可按类别），返回删除条数。"""
        user_id = _validate_user_id(user_id)
        kind = _validate_kind(kind, optional=True)
        with open_app_db(self._db_path) as conn:
            if kind is None:
                cursor = conn.execute(
                    "DELETE FROM user_memories WHERE user_id = ?",
                    (user_id,),
                )
            else:
                cursor = conn.execute(
                    "DELETE FROM user_memories WHERE user_id = ? AND kind = ?",
                    (user_id, kind),
                )
            return int(cursor.rowcount or 0)

    def purge_expired(self, user_id: str | None = None) -> int:
        """清理已过期记忆并返回删除条数。

        参数
        ----
        user_id:
            可选用户过滤；None 时清理所有用户的过期记录。
        """
        if user_id is not None:
            user_id = _validate_user_id(user_id)
        now = self._now()
        with open_app_db(self._db_path) as conn:
            return self._purge_expired_conn(conn, now, user_id)
