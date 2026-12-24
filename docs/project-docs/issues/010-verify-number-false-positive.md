# verify 数字回查把 doc_id 与量词片段误判为无依据数字

- 日期：2026-12-24
- 阶段/场景：W7 verify 与 compose 真实链路联调
- 关键词：verify, 数字回查, doc_id, 个百分点, 屏蔽规则, 误报
- 状态：已解决

## 现象

接入真实 `compose` 与 `verify` 后，端到端回答中出现误报：

- compose 在参考引用行输出 `[1] 中国神华《2025年年度报告》第 42 页（doc_id: 1225064293）`，
  verify 将 `1225064293` 提取为无依据数字，报
  `答案中的数字「1225064293」未在工具结果或检索证据中找到依据`；
- 财务比率文本中的 `2.5 个百分点` 曾被量词计数规则切出 `5 个` 片段，造成错误提取。

## 原因

数字回查的候选数字提取面向财务数字，但屏蔽规则最初只覆盖了引用编号 `[1]`、日期、年份、
页码、6 位股票代码和普通行首序号：

- `doc_id: 1225064293` 是引用元数据而非财务数字，原屏蔽规则未覆盖；
- 量词规则中的 `\d+ 个` 没有排除 `个百分点`，也没有限制数字前不能紧跟数字或小数点，
  因此 `2.5 个百分点` 中的 `5 个` 被当成了量词计数。

## 解决

在 `app/agent/nodes/verify_numbers.py` 的 `_MASK_PATTERNS` 中补齐屏蔽规则（`verify.py` 已按数字提取/依据匹配/引用校验拆分）：

- 新增 `doc_id` 元数据规则：`re.compile(r"(?i)doc_id\s*[:：]\s*\d+")`；
- 量词计数规则增加 `(?<![\d.,])` 前置约束，并将 `个` 改为 `个(?!百分点)`，避免切出小数尾部或
  `个百分点` 前缀；
- 保留原有引用、日期、年份、页码、6 位代码、行首序号屏蔽，以及单位归一、方向词符号推断、
  容差匹配和引用校验逻辑。

验证：

- `tests/agent/test_verify.py` 新增 doc_id 元数据屏蔽与 `个百分点` 边界回归测试；
- `tests/test_graph_e2e.py` 使用真实 compose 参考引用 + 真实 verify 跑通，不再误判 `doc_id`。

## 相关文件

- `app/agent/nodes/verify_numbers.py` — `_MASK_PATTERNS` 与数字提取/归一逻辑
- `app/agent/nodes/verify_grounding.py` — 依据数字收集与容差匹配
- `app/agent/nodes/verify_citations.py` — 引用校验
- `app/agent/nodes/verify.py` — verify 节点入口
- `tests/agent/test_verify.py` — 数字屏蔽与引用校验测试
- `tests/test_graph_e2e.py` — compose 参考答案经真实 verify 校验的端到端测试

## 如何避免再次发生

- 提取财务数字前，先枚举答案中可能出现的非财务数字来源（引用、日期、页码、代码、序号、
  量词、元数据），统一进入屏蔽规则；
- 新增答案固定格式时，把真实输出样例加入 verify 回归测试；
- 端到端测试必须跑真实 verify，不能同时 mock compose 的固定格式与 verify。
