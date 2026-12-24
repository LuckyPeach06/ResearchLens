# compose 重试时草稿 AIMessage 重复写入多轮消息历史

- 日期：2026-12-24
- 阶段/场景：W7 重试闭环与多轮消息历史
- 关键词：LangGraph, add_messages, RemoveMessage, 重试, AIMessage, 草稿
- 状态：已解决

## 现象

verify 校验失败后工作流回到 `prepare_retry`，再经 retrieve/act 重新进入 compose。
如果 compose 每次直接向 `messages` 追加一条 `AIMessage(content=answer)`：

- 重试过一次的轮次，`messages` 中会出现 2 条 AI 消息（旧草稿 + 最终答案）；
- 多次重试后同一轮出现多条草稿，进入下一轮对话上下文和前端历史，污染短期记忆与展示；
- 下一轮 `compose` 读取历史时会把中间草稿当作上一轮回答。

## 原因

`ResearchState.messages` 使用 `add_messages` reducer，节点返回新消息是追加语义，不会自动移除本轮
之前写过的草稿。compose 没有区分“本轮已有草稿”和“历史轮次消息”。

## 解决

在 `app/agent/nodes/compose.py` 中新增 `_replace_draft_messages(state, answer)`：

1. 从 `messages` 末尾向前扫描，直到遇到本轮 `HumanMessage` 为止，保证只处理当前轮回合；
2. 对本轮已经存在的 `AIMessage`（上一次 compose 产生的草稿），读取其 `id` 生成
   `RemoveMessage(id=...)`，按原时间顺序反转排列；
3. 在 `RemoveMessage` 之后追加本次新的最终 `AIMessage(content=answer)`，作为 `messages` 增量返回；
4. 历史轮次的 `HumanMessage / AIMessage` 不受影响；没有草稿时只返回一条新 `AIMessage`。

验证：`tests/agent/test_compose.py` 覆盖无草稿、单草稿、多条草稿替换、`compose` 重试替换以及
`add_messages` 合并结果；图级重试路由与下一轮重置由 `tests/agent/test_graph_retry.py` 覆盖，
checkpointer 多轮消息保留由 `tests/agent/test_graph.py` 覆盖。

## 相关文件

- `app/agent/nodes/compose.py` — `_replace_draft_messages`、`compose`
- `app/agent/graph.py` — `prepare_retry` 与重试条件边
- `tests/agent/test_compose.py`、`tests/agent/test_graph_retry.py` — 草稿替换与重试测试

## 如何避免再次发生

- 任何可能因重试/回环重复执行的节点，写消息前先明确“覆盖还是追加”；
- 使用 `add_messages` 的 `RemoveMessage` 时只针对本轮消息 id，避免误删历史轮次；
- 增加“多轮 + 重试”测试：断言每轮 `messages` 中只有一条对应 `AIMessage`，且旧草稿不出现在历史中。
