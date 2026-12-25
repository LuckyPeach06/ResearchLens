"""多轮对话演示脚本：连续追问，验证上下文一致性与引用校验。

用法::

    # 默认：内置 3 轮连续追问剧本
    python scripts/demo/demo_chat.py

    # 交互模式：手动连续提问
    python scripts/demo/demo_chat.py --interactive

    # 自定义问题序列（可重复 --question，按顺序执行后退出）
    python scripts/demo/demo_chat.py --question "中国神华 2025 年营业收入是多少？" \
        --question "那它的净利润是多少？"

    # 额外输出调试信息（意图、计划工具、检索/工具统计、历史摘要、token 用量等）
    python scripts/demo/demo_chat.py --verbose

说明
----
- 脚本直接复用 ``app.agent.graph.build_graph()`` 与 LangGraph checkpointer，
  不复制图逻辑；同一 ``thread_id`` 的多轮调用共享状态与消息历史，不同
  ``thread_id`` 互相隔离；
- 每轮只向图传入 ``{"question": question}``，本轮临时字段由 ``prepare_turn``
  自动重置，实体/时间口径、会话历史与滚动摘要由状态与 checkpointer 延续；
- 演示入口显式开启 Trace（``build_graph(trace_enabled=True)``）：每轮调用
  的节点/工具耗时与错误会写入主库 ``logs.trace_run`` / ``logs.trace_span``，
  可用 ``python -m app.observe.trace list`` 与 ``show <trace_id>`` 回看；
- 剧本模式要求每轮最终 ``verify_passed=True``，否则打印校验错误并返回
  退出码 1；交互模式单轮异常不会中断会话；
- 脚本不打印 .env、API Key 等敏感配置。
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

# 允许直接运行 "python scripts/demo/demo_chat.py" 时从项目根目录导入 app 包。
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    except (AttributeError, OSError, ValueError):
        # 被测试框架捕获或特殊终端不支持 reconfigure 时忽略，不影响主流程。
        pass

from app.agent.graph import build_graph


# 默认会话 ID：同一 thread_id 的多轮调用共享对话历史与状态。
DEFAULT_THREAD_ID = "demo-chat"

# 默认 3 轮连续追问剧本：
# 第 1 轮显式给出公司与年份；第 2、3 轮省略公司，依赖状态延续与历史对话。
DEFAULT_QUESTIONS: tuple[str, ...] = (
    "中国神华 2025 年营业收入是多少？",
    "那它的净利润是多少？",
    "它的毛利率和 ROE 是多少？",
)

# 交互模式退出命令。
EXIT_COMMANDS = frozenset({"/exit", "/quit"})

__all__ = [
    "DEFAULT_QUESTIONS",
    "DEFAULT_THREAD_ID",
    "EXIT_COMMANDS",
    "format_citations",
    "format_state_debug",
    "format_turn_output",
    "main",
    "parse_args",
    "run_interactive",
    "run_questions",
    "run_turn",
]


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """解析命令行参数。

    参数
    ----
    argv:
        命令行参数列表（不含程序名）；为 None 时使用 ``sys.argv``。

    返回
    ----
    argparse.Namespace
        包含 ``thread_id``、``interactive``、``question``、``verbose``
        字段的解析结果。

    说明
    ----
    ``--interactive`` 与 ``--question`` 互斥：前者进入交互模式，后者按给定
    顺序执行自定义问题后退出；两者都不传时执行内置 3 轮剧本。
    """
    parser = argparse.ArgumentParser(
        description="ResearchLens 多轮对话演示：连续追问并展示答案、校验与引用",
    )
    parser.add_argument(
        "--thread-id",
        default=DEFAULT_THREAD_ID,
        help=f"会话 ID，同一 ID 共享历史，默认 {DEFAULT_THREAD_ID}",
    )
    mode_group = parser.add_mutually_exclusive_group()
    mode_group.add_argument(
        "--interactive",
        action="store_true",
        help="进入交互模式，连续输入问题直到 /exit 或 /quit",
    )
    mode_group.add_argument(
        "--question",
        action="append",
        metavar="TEXT",
        help="自定义问题，可重复指定，按顺序执行后退出",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="额外输出每轮调试信息（意图、工具、历史摘要、usage 等）",
    )
    return parser.parse_args(argv)


def run_turn(
    graph: Any,
    question: str,
    thread_id: str,
) -> dict[str, Any]:
    """在指定会话线程中执行一轮问答。

    参数
    ----
    graph:
        已编译的 LangGraph 图（通常由 ``build_graph()`` 创建）；
        测试可传入具有相同 ``invoke`` 签名的假图。
    question:
        本轮用户问题文本。
    thread_id:
        会话标识；相同值共享 checkpointer 中的状态与消息历史。

    返回
    ----
    dict[str, Any]
        图执行完成后的状态字典，包含 ``answer``、``intent``、
        ``verify_passed``、``citations``、``messages`` 等字段。

    异常
    ----
    Exception
        透传图执行过程中的异常（例如 LLM 配置缺失或模型调用失败），
        由调用方决定是终止剧本还是交互模式继续等待输入。
    """
    config = {"configurable": {"thread_id": thread_id}}
    return graph.invoke({"question": question}, config=config)


def format_citations(citations: object) -> str:
    """把引用列表格式化为多行展示文本。

    参数
    ----
    citations:
        状态中的 ``citations`` 字段，通常为包含 doc_id、page、
        company_name、report_year 的字典列表。

    返回
    ----
    str
        每条引用一行，格式与 compose 参考答案一致，例如
        ``[1] 中国神华《2025年年度报告》第 42 页（doc_id: 1225064293）``；
        没有引用或输入非法时返回 ``"（无）"``。缺失字段使用占位文案兜底。
    """
    if not isinstance(citations, (list, tuple)) or not citations:
        return "（无）"

    lines: list[str] = []
    for index, item in enumerate(citations, start=1):
        citation = item if isinstance(item, dict) else {}

        company = citation.get("company_name") or "公司"
        report_year = citation.get("report_year")
        if report_year is None or report_year == "":
            report_title = "《年度报告》"
        else:
            report_title = f"《{report_year}年年度报告》"

        page = citation.get("page")
        page_text = (
            f"第 {page} 页" if page is not None and page != "" else "第 未知 页"
        )
        doc_id = citation.get("doc_id")
        doc_id_text = (
            doc_id if doc_id is not None and doc_id != "" else "未知"
        )

        lines.append(
            f"[{index}] {company}{report_title}{page_text}"
            f"（doc_id: {doc_id_text}）"
        )
    return "\n".join(lines)


def _format_plan_tools(plan: object) -> str:
    """提取计划中的工具名称并拼成逗号分隔文本，缺失时返回“无”。"""
    if not isinstance(plan, (list, tuple)) or not plan:
        return "无"

    tools: list[str] = []
    for step in plan:
        if not isinstance(step, dict):
            continue
        tool = step.get("tool")
        if isinstance(tool, str) and tool.strip():
            tools.append(tool.strip())
    return ", ".join(tools) if tools else "无"


def _format_tool_results_summary(tool_results: object) -> str:
    """统计工具调用记录条数与 ok/error 数量。"""
    if not isinstance(tool_results, (list, tuple)) or not tool_results:
        return "无"

    ok_count = sum(
        1
        for item in tool_results
        if isinstance(item, dict) and item.get("status") == "ok"
    )
    error_count = sum(
        1
        for item in tool_results
        if isinstance(item, dict) and item.get("status") == "error"
    )
    return f"{len(tool_results)} 条（ok={ok_count}, error={error_count}）"


def _format_text_list(values: object, *, empty: str = "无") -> str:
    """把提示/校验错误等字符串列表拼成单行文本，空时返回占位文案。"""
    if not isinstance(values, (list, tuple)):
        return empty
    parts = [str(value).strip() for value in values if str(value).strip()]
    return "；".join(parts) if parts else empty


def format_state_debug(state: Mapping[str, Any]) -> str:
    """格式化单轮调试信息。

    参数
    ----
    state:
        一轮执行后的状态字典；缺失字段使用“无/未知”等占位，不抛异常。

    返回
    ----
    str
        多行调试文本，包含意图、计划工具、检索片段数、工具调用统计、
        校验错误、提示、历史摘要、消息数和 usage JSON。
    """
    docs = state.get("docs")
    messages = state.get("messages")
    raw_usage = state.get("usage")
    if isinstance(raw_usage, dict) and raw_usage:
        usage_text = json.dumps(raw_usage, ensure_ascii=False, sort_keys=True)
    else:
        usage_text = "无"

    raw_summary = state.get("memory_summary")
    summary_text = (
        raw_summary.strip()
        if isinstance(raw_summary, str) and raw_summary.strip()
        else "无"
    )

    lines = [
        "---------- 调试信息 ----------",
        f"意图：{state.get('intent') or '未知'}",
        f"计划工具：{_format_plan_tools(state.get('plan'))}",
        f"检索片段：{len(docs) if isinstance(docs, (list, tuple)) else 0} 条",
        f"工具调用：{_format_tool_results_summary(state.get('tool_results'))}",
        f"校验错误：{_format_text_list(state.get('verify_errors'))}",
        f"提示：{_format_text_list(state.get('notices'))}",
        f"历史摘要：{summary_text}",
        f"消息数：{len(messages) if isinstance(messages, (list, tuple)) else 0}",
        f"Usage：{usage_text}",
    ]
    return "\n".join(lines)


def format_turn_output(
    turn_index: int,
    question: str,
    state: Mapping[str, Any],
    *,
    verbose: bool = False,
    elapsed_ms: float | None = None,
) -> str:
    """格式化单轮展示输出。

    参数
    ----
    turn_index:
        当前轮次序号（从 1 开始）。
    question:
        本轮用户问题文本。
    state:
        本轮执行后的状态字典。
    verbose:
        是否在末尾追加调试信息段。
    elapsed_ms:
        本轮执行耗时（毫秒）；为 None 时状态行不显示耗时。

    返回
    ----
    str
        多行文本：轮次标题、用户问题、状态行（意图/校验/重试/引用/耗时）、
        回答正文、引用列表，以及可选的调试信息。
    """
    citations = state.get("citations")
    citation_count = (
        len(citations) if isinstance(citations, (list, tuple)) else 0
    )
    verify_passed = bool(state.get("verify_passed"))
    status_parts = [
        f"意图：{state.get('intent') or '未知'}",
        f"校验：{'通过' if verify_passed else '未通过'}",
        f"重试：{state.get('retry_count', 0)}",
        f"引用：{citation_count} 条",
    ]
    if elapsed_ms is not None:
        status_parts.append(f"耗时：{elapsed_ms / 1000.0:.2f}s")

    raw_answer = state.get("answer")
    answer_text = (
        raw_answer
        if isinstance(raw_answer, str) and raw_answer.strip()
        else "（无答案）"
    )

    sections = [
        f"================ 第 {turn_index} 轮 ================",
        f"用户：{question}",
        " | ".join(status_parts),
        "",
        "---------- 回答 ----------",
        answer_text,
        "",
        "---------- 引用 ----------",
        format_citations(citations),
    ]
    if verbose:
        sections.extend(["", format_state_debug(state)])
    return "\n".join(sections)


def run_questions(
    graph: Any,
    questions: Sequence[str],
    thread_id: str,
    *,
    verbose: bool = False,
    printer: Callable[[str], None] = print,
) -> list[dict[str, Any]]:
    """按顺序在同一会话线程中执行多个问题。

    参数
    ----
    graph:
        已编译的 LangGraph 图或测试用假图。
    questions:
        问题文本序列，按顺序逐一提问。
    thread_id:
        会话标识；所有问题共用同一 ID 以保持上下文连续。
    verbose:
        是否每轮输出调试信息。
    printer:
        输出函数，默认使用内置 ``print``；测试可传入列表收集输出。

    返回
    ----
    list[dict[str, Any]]
        每轮执行后的状态字典列表，顺序与 ``questions`` 一致。

    异常
    ----
    Exception
        任一轮 ``run_turn`` 失败时异常向上抛出，由 ``main`` 统一处理。
    """
    results: list[dict[str, Any]] = []
    for index, question in enumerate(questions, start=1):
        started = time.perf_counter()
        state = run_turn(graph, question, thread_id)
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        printer(
            format_turn_output(
                index,
                question,
                state,
                verbose=verbose,
                elapsed_ms=elapsed_ms,
            )
        )
        results.append(state)
    return results


def _interactive_help() -> str:
    """返回交互模式帮助文本。"""
    return (
        "可用命令：\n"
        "  /exit, /quit  退出交互会话\n"
        "  /new          开启新会话（切换独立 thread_id，清空上下文）\n"
        "  /state        查看上一轮调试信息\n"
        "  /help         查看本帮助"
    )


def run_interactive(
    graph: Any,
    *,
    thread_id: str = DEFAULT_THREAD_ID,
    verbose: bool = False,
    input_fn: Callable[[str], str] = input,
    printer: Callable[[str], None] = print,
) -> int:
    """运行交互式多轮对话循环。

    参数
    ----
    graph:
        已编译的 LangGraph 图或测试用假图。
    thread_id:
        初始会话标识；``/new`` 会在此基础上追加序号生成新会话 ID。
    verbose:
        是否在每轮输出调试信息。
    input_fn:
        输入函数，默认使用内置 ``input``；测试可注入模拟输入。
    printer:
        输出函数，默认使用内置 ``print``；测试可注入收集函数。

    返回
    ----
    int
        正常退出（``/exit``、``/quit``、EOF 或 Ctrl+C）返回 0。

    说明
    ----
    - 空输入直接跳过，不调用图；
    - 单轮图执行异常时打印错误并继续等待下一轮输入，不退出会话；
    - ``/new`` 切换新的 ``thread_id`` 并重置轮次计数与上一轮状态。
    """
    current_thread_id = thread_id
    session_seq = 0
    turn_index = 1
    last_state: dict[str, Any] | None = None

    printer("ResearchLens 多轮对话演示（输入 /help 查看命令，/exit 退出）")
    printer(f"当前会话：{current_thread_id}")

    while True:
        try:
            raw = input_fn("\n你> ")
        except (EOFError, KeyboardInterrupt):
            printer("\n已退出")
            return 0

        question = raw.strip()
        if not question:
            continue
        if question in EXIT_COMMANDS:
            printer("已退出")
            return 0
        if question == "/help":
            printer(_interactive_help())
            continue
        if question == "/new":
            session_seq += 1
            current_thread_id = f"{thread_id}-{session_seq}"
            turn_index = 1
            last_state = None
            printer(f"已开启新会话：{current_thread_id}")
            continue
        if question == "/state":
            if last_state is None:
                printer("当前会话还没有对话记录。")
            else:
                printer(format_state_debug(last_state))
            continue

        started = time.perf_counter()
        try:
            state = run_turn(graph, question, current_thread_id)
        except KeyboardInterrupt:
            printer("\n已退出")
            return 0
        except Exception as exc:  # noqa: BLE001 - 单轮失败不中断交互
            printer(f"本轮处理失败：{type(exc).__name__}: {exc}")
            continue

        elapsed_ms = (time.perf_counter() - started) * 1000.0
        last_state = state
        printer(
            format_turn_output(
                turn_index,
                question,
                state,
                verbose=verbose,
                elapsed_ms=elapsed_ms,
            )
        )
        turn_index += 1


def main(argv: Sequence[str] | None = None) -> int:
    """命令行主入口。

    参数
    ----
    argv:
        命令行参数列表（不含程序名）；为 None 时使用 ``sys.argv``。

    返回
    ----
    int
        - 剧本/自定义问题模式：所有轮次完成且最终校验全部通过返回 0；
          某轮执行异常或存在最终校验未通过的轮次返回 1；
        - 交互模式：透传 ``run_interactive`` 返回值（正常退出为 0）。
    """
    args = parse_args(argv)
    # 演示入口显式开启 Trace：默认 build_graph() 不写 Trace，只有 demo/smoke
    # 等对外演示入口在这里开启，便于演示链路回看与问题排查。
    graph = build_graph(trace_enabled=True)

    if args.interactive:
        return run_interactive(
            graph,
            thread_id=args.thread_id,
            verbose=args.verbose,
        )

    questions = tuple(args.question) if args.question else DEFAULT_QUESTIONS
    try:
        results = run_questions(
            graph,
            questions,
            args.thread_id,
            verbose=args.verbose,
        )
    except Exception as exc:  # noqa: BLE001 - CLI 统一转换为退出码和提示
        print(f"运行失败：{type(exc).__name__}: {exc}", file=sys.stderr)
        return 1

    total = len(results)
    passed = sum(1 for state in results if state.get("verify_passed"))
    print(f"\n共完成 {total} 轮，校验通过 {passed}/{total}")

    failed = [
        (index, state)
        for index, state in enumerate(results, start=1)
        if not state.get("verify_passed")
    ]
    if failed:
        for index, state in failed:
            errors = state.get("verify_errors")
            error_text = _format_text_list(errors, empty="无详细信息")
            print(f"第 {index} 轮校验未通过：{error_text}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
