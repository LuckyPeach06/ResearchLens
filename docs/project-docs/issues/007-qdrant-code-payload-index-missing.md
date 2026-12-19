# Qdrant 按 code 过滤时报 payload index 缺失

- 日期：2026-12-16
- 阶段/场景：RAG dense 检索按股票代码过滤
- 关键词：Qdrant, payload index, code filter, 400, keyword
- 状态：已解决

## 现象

`dense_retrieve(query, code="600519")` 在调用 Qdrant `query_points` 并带 `code` 过滤条件时报错：

```text
400 Bad Request: Index required but not found for "code"
```

不带 `code` 的 dense 检索正常，只有按公司过滤时失败。

## 原因

`code` 字段虽然写在每个 point 的 payload 里，但 Qdrant 对 payload 字段做过滤前需要先建立对应的 payload index。
初始 `ensure_collection()` 只创建集合和向量配置，没有为 `code` 创建 keyword payload index。

## 解决

在 `app/rag/vector_store.py` 中增加 `_ensure_payload_indexes()`：

- `ensure_collection()` 无论集合已存在还是新建，都会检查 `payload_schema`；
- `code` 字段不存在索引时，创建 `PayloadSchemaType.KEYWORD` 的 payload index；
- 之后再执行带 `code` 的 dense 检索，过滤查询恢复正常。

验证方式：

- 带 `code="600519"` 的 dense 检索能够返回结果；
- `tests/rag/test_retriever.py` 中覆盖 `code` 过滤条件构造；
- 文档在 [data-rag-operations.md](../../data-rag-operations.md) 中记录检查步骤。

## 相关文件

- `app/rag/vector_store.py` — `_ensure_payload_indexes()`、`ensure_collection()`
- `app/rag/retriever.py` — `dense_retrieve()` 构造 `code` 过滤条件
- `tests/rag/test_retriever.py`
- `docs/data-rag-operations.md`

## 如何避免再次发生

- 新建 collection 时，同步为所有用于过滤的 payload 字段建立索引，不要等查询报错再补；
- 上线或重建集合后，至少执行一次带过滤条件的 smoke test；
- 读取 `payload_schema` 做幂等检查，重复调用 `ensure_collection()` 不应重复建索引或报错。
