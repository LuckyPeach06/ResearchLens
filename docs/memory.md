# 跨会话长期记忆

本文说明 ResearchLens 的跨会话长期记忆：保存什么、存在哪里、如何写入与
注入 Prompt、有哪些安全边界，以及对应的配置项、管理接口与测试。

相关代码与文档：

- 规则与文本处理：[`app/agent/long_term_memory.py`](../app/agent/long_term_memory.py)
- 存储：[`app/storage/memory_store.py`](../app/storage/memory_store.py)、[`app/storage/app_db.py`](../app/storage/app_db.py)
- 图状态与路由：[`app/agent/state.py`](../app/agent/state.py)、[`app/agent/graph.py`](../app/agent/graph.py)、[`app/agent/nodes/direct_reply.py`](../app/agent/nodes/direct_reply.py)
- `/chat` 接入：[`app/api/chat.py`](../app/api/chat.py)
- Prompt 模板：[`app/agent/prompts/compose.py`](../app/agent/prompts/compose.py)（当前默认 `compose:v11`；长期记忆变量自 v9 引入）
- 管理接口：[`app/api/memory.py`](../app/api/memory.py)、[`docs/api.md`](api.md)
- 测试：[`tests/storage/test_memory_store.py`](../tests/storage/test_memory_store.py)、[`tests/agent/test_long_term_memory.py`](../tests/agent/test_long_term_memory.py)、[`tests/test_memory_api.py`](../tests/test_memory_api.py)、[`tests/test_chat.py`](../tests/test_chat.py)

## 1. 目标与边界

长期记忆让同一用户**在不同会话之间**继承两类信息：

1. **用户偏好**：默认时间口径、关注指标、输出格式、风险偏好与通用笔记；
2. **历史分析摘要**：成功且通过校验的回答所对应的公司、报告期、问题、结论
   摘要、引用定位与 `trace_id`。

核心原则：

- **按 `user_id` 严格隔离**：列表、读取、删除、清空都带 `user_id` 条件，访问
  他人记录返回空或 404，不泄露存在性；
- **只作上下文与偏好，不作数字/引用证据**：长期记忆只注入 compose Prompt 的
  专属区域；Prompt 明确禁止把记忆中的旧数字、旧结论、旧引用当作本轮证据；
  本轮数字和引用仍只能来自本轮公告片段与工具结果，`verify` 校验范围不变；
- **旁路容错**：记忆读取、写入、指令执行失败只记录 warning（显式指令执行
  失败返回固定失败回复），不阻断 `/chat` 回答与 SSE 事件；
- **本地存储**：保存在 `data/app_state.db` 的 `user_memories` 表，随 `data/`
  目录不进入 git，不新增第三方依赖；
- **不写入密钥**：写入前清洗空白、截断长度，并用 `redact_sensitive_text` 对
  `sk-...`、Bearer、`api_key=...` 等疑似密钥脱敏。

本次不做：前端独立记忆管理页面、LLM 自动偏好抽取、跨用户/团队共享记忆、
记忆向量召回、多进程共享存储。`/memory` API 与对话显式指令已覆盖新增、
纠错、删除与清空。

## 2. 存储设计

`app.storage.app_db.APP_DB_SCHEMA_SQL` 创建 `user_memories` 表：

| 字段 | 说明 |
|---|---|
| `memory_id` | 记忆唯一 ID |
| `user_id` | 所属用户，外键关联 `users(user_id) ON DELETE CASCADE` |
| `kind` | `preference`（偏好）/ `analysis`（历史分析摘要） |
| `memory_key` | 分类键：偏好为固定 key（如 `output_format`）或 `note:<hash8>`；分析为 `code + period + 规范化问题` 的 SHA1 前 16 位 |
| `content` | 偏好内容或分析结论摘要（已清洗、截断、脱敏） |
| `code / company_name / period / question` | 分析定位字段（偏好类为空） |
| `citations_json` | 引用定位列表 JSON（`doc_id / company_name / report_year / page`，最多 5 条） |
| `trace_id / session_id` | 关联链路与来源会话（可选） |
| `created_at / updated_at / expires_at` | 创建、最近更新、过期时间（Unix 秒） |

唯一约束：`UNIQUE(user_id, kind, memory_key)`，重复写入时更新原记录内容与
时间（保留 `memory_id` 与 `created_at`），实现**冲突以最新为准**：

- 偏好：同一分类 key 重复“记住”覆盖为最新内容；
- 分析摘要：同一公司 + 报告期 + 规范化问题再次回答时更新为最新结论、引用与
  `trace_id`。

`SqliteMemoryStore` 负责所有读写：

- `upsert_preference(user_id, key, content)` / `delete_preference(user_id, key)`；
- `save_analysis(user_id, code, company_name, period, question, conclusion, citations, trace_id, session_id)`；
- `list_memories(user_id, kind=None, limit=100, include_expired=False)`；
- `delete_memory(user_id, memory_id)` / `clear_memories(user_id, kind=None)`；
- `purge_expired(user_id=None)`。

清理与上限：

- 每用户偏好最多 `MEMORY_MAX_PREFERENCES` 条、分析摘要最多
  `MEMORY_MAX_ANALYSIS` 条；写入后按 `updated_at DESC` 保留最新，删除超出
  部分的最旧记录；
- 每条记录写入 `expires_at = now + MEMORY_TTL_SECONDS`（默认 90 天）；
  列表读取过滤过期项，写入前与 `purge_expired()` 清理过期行；
- `citations_json` 损坏时记录 warning 并降级为空列表，不影响列表读取。

## 3. 偏好分类与显式“记住/忘记”指令

`app/agent/long_term_memory.py` 使用确定性规则（不调用 LLM）：

| 偏好 key | 标签 | 触发关键词（摘要） |
|---|---|---|
| `output_format` | 输出格式 | 简洁、详细、表格、分点、先给结论、格式、回答风格、不要啰嗦、列点 |
| `risk_preference` | 风险偏好 | 风险偏好、稳健、保守、激进、风险承受 |
| `default_period` | 默认时间口径 | 默认/以后/今后 + 年报/报告期/季度/年份/时间口径或四位年份 |
| `focus_metrics` | 关注指标 | 关注 或 ROE/毛利率/净利润/营收/现金流/估值等指标词 |
| `note:<sha1前8位>` | 通用笔记 | 其他内容，按内容哈希生成 key |

分类优先级：输出格式 → 风险偏好 → 默认时间口径 → 关注指标 → 通用笔记，
避免“以后回答先给结论”被误判成时间口径。

支持在 `/chat` 问题开头使用显式指令：

- 记住偏好：`记住：回答先给结论，保持简洁`、`请记住 关注ROE和毛利率`、
  `帮我记住：默认使用 2025 年报`、`记一下 我风险偏好稳健`；
- 忘记某类偏好：`忘记我的输出格式偏好`、`请忘记关注指标`、`忘掉默认时间口径`、
  `删除我的风险偏好`；
- 清空全部：`清除所有记忆`、`清空我的长期记忆`、`删除全部记忆`、`忘记所有记忆`。

指令只在问题开头识别，普通投研问题中出现的“记住”不会被误判。`/chat` 路由
执行指令后，把回复文案写入图输入 `memory_command_reply`；`prepare_turn` 后的
条件路由 `route_after_prepare_turn` 直接送到 `direct_reply`，不经过 router /
检索 / 工具 / compose / verify，并把固定回复写入会话历史。

指令回复示例：

- `已记住偏好（输出格式）：回答先给结论，保持简洁。`
- `已忘记偏好（输出格式）。` / `没有找到偏好（输出格式）。`
- `已清空你的长期记忆（共 3 条）。` / `你的长期记忆已经是空的。`
- 空内容：`请告诉我要记住的具体偏好内容，例如：记住回答先给结论、保持简洁。`
- 存储异常：`长期记忆操作失败，请稍后重试。`

## 4. 历史分析摘要自动保存

`/chat` 后台 worker 在图正常结束、状态已落盘后调用
`save_analysis_memory_best_effort()`；由 `extract_analysis_memory(state)`
判断是否满足保存条件：

- `verify_passed is True`（未通过校验的答案不进入长期记忆）；
- `direct_reply` 不为 True（固定回复/记忆指令不保存）；
- 最终答案存在非空的正文部分。

提取内容：

- `code`：`state.code`，缺失时取 `codes[0]`；`company_name` 从股票池映射；
- `period`：`time_scope.periods[0]`；
- `question`：本轮用户问题（最多 200 字）；
- `conclusion`：最终答案中 `**口径说明**` / `**提示**` / `**参考引用**` /
  `---` 之前的正文，最多 500 字；
- `citations`：只保留 `doc_id / company_name / report_year / page`，最多 5 条；
- `trace_id`、`session_id`（thread_id）。

停止、超时、图执行异常路径不保存分析摘要。保存失败只记 warning，不影响
`answer / done` 事件。

## 5. Prompt 注入与安全边界

新增 `COMPOSE_V9` 并切换为默认版本：

```text
历史对话（仅用于理解上下文和指代）：
{memory_context}

长期记忆（仅用于用户偏好与历史分析上下文，禁止作为本轮数字、事实或引用证据）：
{long_term_memory}

可用公告片段：
{docs_context}
```

规则 11：

> 长期记忆（用户偏好与历史分析摘要）仅用于理解用户偏好和延续历史分析上下文，
> 不得把长期记忆中的旧数字、旧结论或旧引用当作本轮数字、事实或引用证据；
> 与本轮问题、本轮公告片段或工具结果冲突时，以本轮证据为准；引用编号只能
> 使用下方本轮公告片段给出的编号。

- `state.long_term_memory` 为空或缺失时渲染为 `无`；
- 上下文文本由 `format_long_term_memory()` 生成：偏好最多 20 条、分析摘要最多
  10 条，单条截断，总长度按 `max_tokens=800` 截断；
- `verify` 不读取 `long_term_memory`，允许数字来源仍只包括本轮工具结果、公告
  片段与用户问题；测试覆盖“旧记忆中的数字仍被 verify 拦截”。

## 6. `/chat` 接入与图状态

`ResearchState` 新增：

| 字段 | 写入方 | 读取方 | 说明 |
|---|---|---|---|
| `long_term_memory` | `/chat` worker 每轮加载后写入图输入 | compose（Prompt 变量） | 偏好 + 历史分析摘要文本；未启用/无记忆为空字符串 |
| `memory_command_reply` | `/chat` 路由执行显式指令后写入图输入 | `route_after_prepare_turn`、`direct_reply` | 非空时跳过 router 直接固定回复；`direct_reply` 使用后清空 |

`/chat` worker 行为：

1. `build_stream_input()` 每轮加载当前用户长期记忆上下文（`memory_store is None`
   时写入空字符串，避免同线程残留），并携带 `memory_command_reply`；
2. 路由层在 `MEMORY_ENABLED=true` 时先调用 `execute_memory_command()`：
   命中指令则把回复传入图；执行异常返回固定失败提示，不返回 500；
3. 图正常结束后自动保存分析摘要（见第 4 节）；
4. 记忆读取/保存/指令失败均为旁路降级，不影响正常回答。

## 7. `/memory` 管理接口

全部需要登录（Cookie 鉴权），按当前用户隔离；详见 [api.md](api.md) 4.10 节。

| 方法与路径 | 请求体 | 说明 |
|---|---|---|
| `GET /memory` | — | 返回 `{"preferences": [...], "analysis": [...], "total": n}`，只含当前用户未过期记忆 |
| `POST /memory/preferences` | `{"content": "...", "key": "可选"}` | 新增或更新偏好；不传 `key` 自动分类；同 key 覆盖为最新内容 |
| `DELETE /memory/{memory_id}` | — | 删除本人一条记忆；不存在或他人记录 404 `memory_not_found` |
| `DELETE /memory` | — | 清空本人全部记忆，返回 `{"deleted": n}` |

请求模型启用 `extra="forbid"`；字段非法/空白/超长/非法 key 返回 422；
`MEMORY_ENABLED=false` 时所有接口返回 503 `memory_disabled`。

## 8. 配置项

| 字段 | 环境变量 | 默认值 | 说明 |
|---|---|---|---|
| `memory_enabled` | `MEMORY_ENABLED` | `true` | 是否启用跨会话长期记忆 |
| `memory_max_preferences` | `MEMORY_MAX_PREFERENCES` | `20` | 每用户偏好条数上限（≥1） |
| `memory_max_analysis` | `MEMORY_MAX_ANALYSIS` | `50` | 每用户历史分析摘要条数上限（≥1） |
| `memory_ttl_seconds` | `MEMORY_TTL_SECONDS` | `7776000` | 记忆过期时间（秒，默认 90 天，>0） |

## 9. 测试与验证

```bash
pytest tests/storage/test_memory_store.py tests/agent/test_long_term_memory.py -q
pytest tests/test_memory_api.py tests/test_chat.py tests/agent/test_direct_reply.py -q
pytest tests/agent/test_compose.py tests/agent/test_prompt_catalog.py tests/agent/test_verify.py -q
pytest -q
```

- `tests/storage/test_memory_store.py`：建表幂等、偏好/分析 upsert、用户隔离、
  条数上限、TTL、脱敏、损坏 JSON 容错、级联删除；
- `tests/agent/test_long_term_memory.py`：偏好分类、记住/忘记/清空指令解析与
  执行、分析摘要提取条件、上下文格式化与 token 预算；
- `tests/test_memory_api.py`：`/memory` 认证、CRUD、校验、用户隔离、禁用 503、
  管理员删除用户级联清理；
- `tests/test_chat.py`：指令执行后送入图、长期记忆上下文注入、自动保存分析
  摘要、不可保存场景、禁用记忆、存储异常降级、真实图指令路径；
- `tests/agent/test_direct_reply.py`、`test_compose.py`、`test_prompt_catalog.py`、
  `test_verify.py`：记忆指令路由分支、`COMPOSE_V9` 变量与规则、记忆只作上下文
  验证。

## 10. 当前边界与后续

- 暂不提供前端记忆查看/删除页面（可通过 `/memory` API 管理）；
- 偏好抽取为确定性规则，不做 LLM 自动抽取/归纳；
- 分析摘要按最新记录与条数/TTL 控制注入，不做向量召回；
- 单机本地 SQLite，不处理多进程并发共享（沿用应用状态库既有边界）。
