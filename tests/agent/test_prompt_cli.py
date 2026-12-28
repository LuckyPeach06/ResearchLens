"""Prompt 模板命令行测试。

通过直接调用 ``app.agent.prompts.__main__.main`` 验证：

1. ``list`` 输出模板名称、全部版本与默认版本；
2. ``show`` 输出版本原文并可区分默认版本与指定版本；
3. ``diff`` 输出 unified diff 或一致提示；
4. 未知模板/版本返回退出码 1 并打印错误，参数缺失由 argparse 返回 2。
"""

from __future__ import annotations

import pytest

from app.agent.prompts import (
    COMPOSE_V1,
    COMPOSE_V2,
    COMPOSE_V3,
    COMPOSE_V4,
    COMPOSE_V5,
    COMPOSE_V6,
    COMPOSE_V7,
    COMPOSE_V8,
    COMPOSE_V9,
    COMPOSE_V10,
    COMPOSE_V11,
    ROUTER_V1,
    ROUTER_V2,
)
from app.agent.prompts.__main__ import main
from app.agent.prompts.registry import PromptRegistry
from app.agent.prompts.template import PromptTemplate


def _demo_registry() -> PromptRegistry:
    """构造包含 demo v1/v2 两个版本的独立注册表。"""
    registry = PromptRegistry()
    registry.register(
        PromptTemplate(
            name="demo",
            version="v1",
            template="问题：{question}\n旧规则",
        )
    )
    registry.register(
        PromptTemplate(
            name="demo",
            version="v2",
            template="问题：{question}\n新规则",
        )
    )
    return registry


# ---------------------------------------------------------------------------
# list
# ---------------------------------------------------------------------------

def test_cli_list_builtin_templates(capsys):
    """list 按注册顺序输出内置模板、版本和默认版本。"""
    assert main(["list"]) == 0

    lines = capsys.readouterr().out.strip().splitlines()
    assert lines == [
        "router: versions=v1, v2, default=v2",
        "compose: versions=v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, default=v11",
        "memory_summary: versions=v1, default=v1",
    ]


def test_cli_list_shows_multiple_versions_and_switched_default(capsys):
    """存在多个版本时列出全部版本，默认版本反映 set_default 结果。"""
    registry = _demo_registry()
    registry.set_default("demo", "v2")

    assert main(["list"], registry=registry) == 0

    assert capsys.readouterr().out.strip() == (
        "demo: versions=v1, v2, default=v2"
    )


def test_cli_list_empty_registry(capsys):
    """空注册表给出明确提示而不是输出空白。"""
    assert main(["list"], registry=PromptRegistry()) == 0

    assert capsys.readouterr().out.strip() == "（无已注册模板）"


# ---------------------------------------------------------------------------
# show
# ---------------------------------------------------------------------------

def test_cli_show_default_version(capsys):
    """show 省略版本时输出默认版本原文。"""
    assert main(["show", "router"]) == 0

    assert capsys.readouterr().out == ROUTER_V2.template + "\n"

    assert main(["show", "router", "v1"]) == 0
    assert capsys.readouterr().out == ROUTER_V1.template + "\n"


def test_cli_show_builtin_compose_template(capsys):
    """show 默认返回 compose v11 原文，显式版本可查看 v1~v10。"""
    assert main(["show", "compose"]) == 0
    assert capsys.readouterr().out == COMPOSE_V11.template + "\n"

    assert main(["show", "compose", "v1"]) == 0
    assert capsys.readouterr().out == COMPOSE_V1.template + "\n"

    assert main(["show", "compose", "v2"]) == 0
    assert capsys.readouterr().out == COMPOSE_V2.template + "\n"

    assert main(["show", "compose", "v3"]) == 0
    assert capsys.readouterr().out == COMPOSE_V3.template + "\n"

    assert main(["show", "compose", "v4"]) == 0
    assert capsys.readouterr().out == COMPOSE_V4.template + "\n"

    assert main(["show", "compose", "v5"]) == 0
    assert capsys.readouterr().out == COMPOSE_V5.template + "\n"

    assert main(["show", "compose", "v6"]) == 0
    assert capsys.readouterr().out == COMPOSE_V6.template + "\n"

    assert main(["show", "compose", "v7"]) == 0
    assert capsys.readouterr().out == COMPOSE_V7.template + "\n"

    assert main(["show", "compose", "v8"]) == 0
    assert capsys.readouterr().out == COMPOSE_V8.template + "\n"

    assert main(["show", "compose", "v9"]) == 0
    assert capsys.readouterr().out == COMPOSE_V9.template + "\n"

    assert main(["show", "compose", "v10"]) == 0
    assert capsys.readouterr().out == COMPOSE_V10.template + "\n"


def test_cli_show_explicit_version(capsys):
    """show 指定版本时输出对应版本原文，不受默认版本影响。"""
    registry = _demo_registry()
    registry.set_default("demo", "v2")

    assert main(["show", "demo", "v1"], registry=registry) == 0
    assert capsys.readouterr().out == "问题：{question}\n旧规则\n"

    assert main(["show", "demo", "v2"], registry=registry) == 0
    assert capsys.readouterr().out == "问题：{question}\n新规则\n"


def test_cli_show_unknown_template_returns_error(capsys):
    """未知模板名称：返回 1，错误信息写到 stderr。"""
    assert main(["show", "missing"]) == 1

    captured = capsys.readouterr()
    assert captured.out == ""
    assert "错误：" in captured.err
    assert "missing" in captured.err
    assert "router" in captured.err


def test_cli_show_unknown_version_returns_error(capsys):
    """未知版本：返回 1，错误信息包含可用版本列表。"""
    assert main(["show", "router", "v9"]) == 1

    captured = capsys.readouterr()
    assert captured.out == ""
    assert "错误：" in captured.err
    assert "v9" in captured.err
    assert "v1" in captured.err


# ---------------------------------------------------------------------------
# diff
# ---------------------------------------------------------------------------

def test_cli_diff_prints_unified_diff(capsys):
    """有差异时输出 unified diff 文本。"""
    registry = _demo_registry()

    assert main(["diff", "demo", "v1", "v2"], registry=registry) == 0

    out = capsys.readouterr().out
    assert out.startswith("--- demo:v1\n+++ demo:v2\n")
    assert "-旧规则" in out
    assert "+新规则" in out


def test_cli_diff_identical_versions_prints_message(capsys):
    """两版内容一致时打印明确提示。"""
    registry = _demo_registry()

    assert main(["diff", "demo", "v1", "v1"], registry=registry) == 0

    assert capsys.readouterr().out.strip() == "两个版本模板内容完全一致"


def test_cli_diff_unknown_version_returns_error(capsys):
    """diff 遇到未知版本：返回 1 并输出错误。"""
    registry = _demo_registry()

    assert main(["diff", "demo", "v1", "v9"], registry=registry) == 1

    captured = capsys.readouterr()
    assert captured.out == ""
    assert "错误：" in captured.err
    assert "v9" in captured.err


# ---------------------------------------------------------------------------
# 参数格式
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "argv",
    [
        [],
        ["show"],
        ["diff", "router", "v1"],
    ],
)
def test_cli_invalid_arguments_exit_with_code_2(argv):
    """缺少子命令或必需参数时由 argparse 以退出码 2 结束。"""
    with pytest.raises(SystemExit) as exc_info:
        main(argv)

    assert exc_info.value.code == 2
