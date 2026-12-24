# LangGraph append_list 字段返回空列表无法清空旧值

- 日期：2026-12-23
- 阶段/场景：W6/W7 编排层 checkpointer 多轮记忆
- 关键词：LangGraph, append_list, Overwrite, reducer, 多轮状态
- 状态：已解决

## 现象

同一 `thread_id` 连续调用 `graph.invoke({"question": ...})` 时，上一轮的 `docs / citations /
tool_results / notices` 没有清空：第二轮回答可能引用上一轮的检索片段、沿用上一轮的工具结果
或显示旧提示；在 `prepare_turn` 中返回 `"docs": []`、`"citations": []` 等没有任何清空效果。

## 原因

`ResearchState` 中这些字段使用自定义 `append_list` reducer：

```python
def append_list(old, new):
    old_items = list(old) if old else []
    if not new:
        return old_items
    return old_items + list(new)
```

节点返回 `[]` 相当于“向旧列表追加空列表”，LangGraph 仍会保留 checkpoint 中的旧值。要让覆盖值
绕过 reducer，必须使用 LangGraph 提供的 `Overwrite`。

## 解决

在 `app/agent/graph.py` 的 `prepare_turn` 中使用 `Overwrite([])` 重置本轮临时字段：

- `docs / citations / tool_results / notices`：返回 `Overwrite([])`；
- `answer` 是普通字段，直接返回 `""` 覆盖；
- `retry_count / verify_passed / verify_errors / retry_target` 重置为初值；
- `messages` 不清空，继续跨轮累积并追加本轮 `HumanMessage`；
- `prepare_retry` 同样按 `retry_target` 使用 `Overwrite([])` 清理本次重试目标阶段的旧产物。

验证：`tests/agent/test_graph.py` 覆盖同一 `thread_id` 两轮调用时本轮字段重置、`messages` 历史
保留以及不同 `thread_id` 隔离。

## 相关文件

- `app/agent/state.py` — `append_list` reducer 与字段定义
- `app/agent/graph.py` — `prepare_turn`、`prepare_retry` 的 `Overwrite` 重置逻辑
- `tests/agent/test_graph.py`、`tests/agent/test_graph_retry.py` — 多轮状态、重试清理测试

## 如何避免再次发生

- 凡使用 `append_list` / `add_messages` / `merge_usage` 等 reducer 的字段，节点想“覆盖”前先确认
  是否需要 `Overwrite()`、`RemoveMessage` 或其他方案；
- 新字段定义时明确 reducer 和每轮初始化责任；
- 多轮测试至少跑同一 `thread_id` 两轮，断言上一轮临时字段不跨轮残留。
