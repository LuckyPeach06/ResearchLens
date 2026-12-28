"""Prompt 模板命令行入口。

用法::

    python -m app.agent.prompts list
    python -m app.agent.prompts show router
    python -m app.agent.prompts show compose v1
    python -m app.agent.prompts diff router v1 v2

职责
----
- ``list``：列出全部已注册 Prompt 模板、版本列表和当前默认版本；
- ``show``：输出指定模板（省略版本时使用默认版本）的模板原文；
- ``diff``：输出同一模板两个版本之间的 unified diff；内容一致时给出
  明确提示。

命令默认操作进程级 ``default_registry``；测试或脚本也可以传入独立
``PromptRegistry`` 实例，避免污染默认注册表。
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence

from app.agent.prompts import default_registry
from app.agent.prompts.registry import PromptRegistry


def _handle_list(registry: PromptRegistry, args: argparse.Namespace) -> int:
    """处理 ``list`` 子命令：列出模板名称、版本与默认版本。

    参数
    ----
    registry:
        本次命令使用的模板注册表。
    args:
        已解析的命令行参数（本命令不使用额外参数）。

    返回
    ----
    int
        进程退出码，固定返回 0。
    """
    names = registry.list_names()
    if not names:
        print("（无已注册模板）")
        return 0

    # 按注册顺序输出每个模板的全部版本与当前默认版本，便于排查 Prompt 切换。
    for name in names:
        versions = ", ".join(registry.list_versions(name))
        default = registry.default_version(name)
        print(f"{name}: versions={versions}, default={default}")
    return 0


def _handle_show(registry: PromptRegistry, args: argparse.Namespace) -> int:
    """处理 ``show`` 子命令：输出指定模板版本的模板原文。

    参数
    ----
    registry:
        本次命令使用的模板注册表。
    args:
        已解析的命令行参数，读取 ``name`` 与可选 ``version``。

    返回
    ----
    int
        进程退出码，成功返回 0。

    异常
    ----
    ValueError
        模板名称或版本不存在时由 ``registry.get`` 抛出，由 ``main``
        统一转换为退出码 1。
    """
    # 省略 version 时 registry 自动使用该模板的默认版本。
    template = registry.get(args.name, args.version)
    print(template.template)
    return 0


def _handle_diff(registry: PromptRegistry, args: argparse.Namespace) -> int:
    """处理 ``diff`` 子命令：输出两个版本的 unified diff。

    参数
    ----
    registry:
        本次命令使用的模板注册表。
    args:
        已解析的命令行参数，读取 ``name``、``from_version`` 与
        ``to_version``。

    返回
    ----
    int
        进程退出码，成功返回 0。

    异常
    ----
    ValueError
        模板名称或任一版本不存在时由 ``registry.diff`` 抛出，由 ``main``
        统一转换为退出码 1。
    """
    diff_text = registry.diff(args.name, args.from_version, args.to_version)
    if diff_text:
        print(diff_text)
    else:
        print("两个版本模板内容完全一致")
    return 0


def build_parser() -> argparse.ArgumentParser:
    """构造命令行参数解析器。

    返回
    ----
    argparse.ArgumentParser
        包含 ``list``、``show``、``diff`` 三个子命令的解析器；每个子命令
        解析后会在命名空间上设置 ``handler`` 处理函数。
    """
    parser = argparse.ArgumentParser(
        prog="python -m app.agent.prompts",
        description="查看 Agent Prompt 模板、版本列表与版本差异",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    list_parser = subparsers.add_parser(
        "list",
        help="列出全部模板及其版本",
    )
    list_parser.set_defaults(handler=_handle_list)

    show_parser = subparsers.add_parser(
        "show",
        help="查看指定模板原文",
    )
    show_parser.add_argument("name", help="模板名称，例如 router")
    show_parser.add_argument(
        "version",
        nargs="?",
        default=None,
        help="模板版本，省略时使用默认版本",
    )
    show_parser.set_defaults(handler=_handle_show)

    diff_parser = subparsers.add_parser(
        "diff",
        help="对比同一模板两个版本的差异",
    )
    diff_parser.add_argument("name", help="模板名称，例如 router")
    diff_parser.add_argument("from_version", help="作为基线的旧版本号")
    diff_parser.add_argument("to_version", help="作为对比的新版本号")
    diff_parser.set_defaults(handler=_handle_diff)

    return parser


def main(
    argv: Sequence[str] | None = None,
    *,
    registry: PromptRegistry | None = None,
) -> int:
    """命令行主入口。

    参数
    ----
    argv:
        命令行参数列表（不含程序名）；为 None 时使用 ``sys.argv``。
    registry:
        可选的独立注册表；为 None 时使用默认注册表 ``default_registry``。

    返回
    ----
    int
        进程退出码：成功返回 0；模板/版本不存在等业务错误打印到标准错误
        并返回 1；参数格式错误由 argparse 以退出码 2 结束。
    """
    parser = build_parser()
    args = parser.parse_args(argv)
    active_registry = default_registry if registry is None else registry

    # 业务校验错误（模板/版本不存在）转为退出码 1，argparse 参数错误仍由 argparse 处理。
    try:
        return args.handler(active_registry, args)
    except ValueError as exc:
        print(f"错误：{exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
