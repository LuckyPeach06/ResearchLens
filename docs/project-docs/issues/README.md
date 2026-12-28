# 重要问题记录

记录开发中反复出现、容易踩坑的问题，方便之后做类似功能时检索。

## 使用方式

1. 复制 `000-template.md` 为 `NNN-简短标题.md`；
2. 按模板填写现象、原因、解决、相关文件；
3. 在下方索引表加一行。

## 索引

| 编号 | 问题 | 关键词 | 状态 |
|---|---|---|---|
| [001](001-duckdb-resource-in-use.md) | DuckDB 未消费结果导致 ResourceInUseException | DuckDB, fetchone, register | 已解决 |
| [002](002-akshare-rate-limit.md) | 东方财富限流与行情源切换 | 限流, 腾讯, 数据源 | 已解决 |
| [003](003-stock-upsert-null-overwrite.md) | stock upsert 用 NULL 覆盖已有字段 | upsert, NULL, COALESCE, stock | 已解决 |
| [004](004-eastmoney-stock-info-fallback.md) | 东财股票信息持续限流与 stock 补数 | 东财, 限流, stock, 补数 | 已解决 |
| [005](005-financial-cumulative-vs-single-quarter.md) | 财务报告期是 YTD 累计，不是单季度 | YTD, 单季度, 毛利率 | 已确认 |
| [006](006-cninfo-annual-report-title.md) | 巨潮年报标题是“YYYY年度报告”，不是“YYYY年年度报告” | 巨潮, 年报, 公告标题 | 已解决 |
| [007](007-qdrant-code-payload-index-missing.md) | Qdrant 按 code 过滤时报 payload index 缺失 | Qdrant, payload index, code filter | 已解决 |
| [008](008-multi-company-annual-report-layout.md) | 多公司年报版式差异导致页眉页脚/目录/章节识别不兼容 | PDF, 页眉页脚, 目录, 双语年报 | 已解决 |
| [009](009-langgraph-append-list-reset.md) | LangGraph append_list 字段返回空列表无法清空旧值 | LangGraph, append_list, Overwrite, reducer | 已解决 |
| [010](010-verify-number-false-positive.md) | verify 数字回查把 doc_id 与量词片段误判为无依据数字 | verify, 数字回查, doc_id, 百分点, 屏蔽规则 | 已解决 |
| [011](011-retry-draft-message-duplicate.md) | compose 重试时草稿 AIMessage 重复写入多轮消息历史 | LangGraph, RemoveMessage, 重试, AIMessage, 草稿 | 已解决 |
| [012](012-verify-table-number-false-positive.md) | verify 数字回查未识别年报表格单位、跨行“个百分点”与括号负数导致误报 | verify, 数字回查, 表头单位, 个百分点, 括号负数, 派生数字 | 已解决 |
| [013](013-retrieval-eval-drop-after-corpus-expansion.md) | 检索评测语料扩充后指标下降：全库检索对年份区分能力不足 | 检索评测, 语料扩充, 多年度, 年份区分, 全库检索, BM25, dense, hybrid, rerank, MRR | 已确认 |
| [014](014-multi-year-retrieval-changjiang-power-miss.md) | 多年度检索 r23：长江电力 2022、2023 年营业收入期望页漏检 | 多年度检索, r23, 长江电力, MULTI_YEAR_TOP_K, MAX_MULTI_YEAR_DOCS, 查询改写, rerank, 已知限制 | 已确认 |

> `000-template.md` 为模板，不列入索引。

## 命名

`NNN-短横线标题.md`，编号三位递增。

## 记录约定

- 遇到新问题并解决后，顺手补一条记录并更新索引；编号递增，不复用。
- 值得记录：会再次遇到、排查超过 10 分钟、涉及数据源/环境/API 变化的问题。
- 不记录：一次性笔误、纯手误、与项目无关的临时问题。
- 记录内容至少包含：现象、原因、解决、相关文件、如何避免再次发生。
