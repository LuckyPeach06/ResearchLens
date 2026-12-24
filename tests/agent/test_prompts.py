"""Prompt 模板模型与注册表测试。

覆盖 ``PromptTemplate`` 与 ``PromptRegistry`` 的纯逻辑行为，不涉及具体
业务 Prompt 文本，也不访问网络或 LLM：

1. 模板元数据校验、变量自动提取、占位符限制与严格渲染；
2. 注册表的注册、默认版本管理、查询、渲染透传与版本 diff；
3. 独立注册表之间的隔离性。
"""

from __future__ import annotations

from dataclasses import FrozenInstanceError

import pytest

from app.agent.prompts import PromptRegistry, PromptTemplate


def _make_template(
    *,
    name: str = "demo",
    version: str = "v1",
    template: str = "问题：{question}",
    description: str = "",
) -> PromptTemplate:
    """构造测试用模板对象，未传字段使用稳定的默认值。"""
    return PromptTemplate(
        name=name,
        version=version,
        template=template,
        description=description,
    )


def _make_registry() -> PromptRegistry:
    """构造包含 demo v1/v2 两个版本的空注册表。"""
    registry = PromptRegistry()
    registry.register(_make_template(version="v1", template="要求：{question}\n旧规则"))
    registry.register(_make_template(version="v2", template="要求：{question}\n新规则"))
    return registry


# ---------------------------------------------------------------------------
# PromptTemplate：构造与变量提取
# ---------------------------------------------------------------------------

def test_template_extracts_variables_in_order_and_dedupes():
    """变量按首次出现顺序提取，重复占位符只保留一次。"""
    template = PromptTemplate(
        name="compose",
        version="v1",
        template=(
            "{question}\n"
            "背景：{context}\n"
            "再次确认：{question}\n"
            "字面量：{{not_a_var}}\n"
            "结尾：{question}"
        ),
        description="测试模板",
    )

    assert template.variables == ("question", "context")
    assert template.description == "测试模板"


def test_template_without_variables_has_empty_variables():
    """没有任何占位符的模板变量为空元组，无参渲染返回原文。"""
    template = _make_template(template="你是投研分析助手。")

    assert template.variables == ()
    assert template.render() == "你是投研分析助手。"


def test_template_accepts_identifier_including_chinese():
    """变量名遵循 Python 标识符规则，中文字符也可作为变量名。"""
    template = _make_template(template="问题：{问题}")

    assert template.variables == ("问题",)
    assert template.render(问题="营收多少？") == "问题：营收多少？"


def test_template_preserves_original_whitespace():
    """校验只检查是否空白，不修改模板原文的首尾空白。"""
    template = _make_template(template="  前缀 {value} 后缀  ")

    assert template.render(value="X") == "  前缀 X 后缀  "


@pytest.mark.parametrize(
    "kwargs",
    [
        {"name": ""},
        {"name": "   "},
        {"name": None},
        {"name": 123},
        {"version": ""},
        {"version": " \t"},
        {"version": None},
        {"version": 1},
        {"template": ""},
        {"template": " \n "},
        {"template": None},
        {"template": 123},
        {"description": None},
        {"description": 123},
    ],
)
def test_template_rejects_invalid_metadata(kwargs):
    """name/version/template 不能为空白，description 必须是字符串。"""
    params = {
        "name": "demo",
        "version": "v1",
        "template": "问题：{question}",
        "description": "",
    }
    params.update(kwargs)

    with pytest.raises(ValueError):
        PromptTemplate(**params)


@pytest.mark.parametrize(
    "bad_template",
    [
        "{a.b}",
        "{a[0]}",
        "{0}",
        "{}",
        "{x:>10}",
        "{x!r}",
        "{x:{width}}",
        "{unclosed",
        "closed}",
    ],
)
def test_template_rejects_unsupported_placeholders(bad_template):
    """只允许简单 ``{变量名}`` 占位符，其他格式一律拒绝。"""
    with pytest.raises(ValueError):
        _make_template(template=bad_template)


def test_template_is_immutable():
    """模板对象创建后不可修改字段，包括自动解析出的 variables。"""
    template = _make_template()

    with pytest.raises(FrozenInstanceError):
        template.template = "新模板"  # type: ignore[misc]
    with pytest.raises(FrozenInstanceError):
        template.variables = ("x",)  # type: ignore[misc]


# ---------------------------------------------------------------------------
# PromptTemplate：渲染
# ---------------------------------------------------------------------------

def test_template_render_replaces_all_occurrences():
    """同名占位符出现多次时全部替换，支持多行和中文取值。"""
    template = _make_template(
        template="第一处：{question}\n第二处：{question}\n片段：{context}"
    )

    rendered = template.render(question="中国神华营收多少？", context="公告原文")

    assert rendered == (
        "第一处：中国神华营收多少？\n"
        "第二处：中国神华营收多少？\n"
        "片段：公告原文"
    )


def test_template_render_keeps_escaped_braces_and_value_braces_literal():
    """转义花括号输出字面量，且变量值中的花括号不会被二次格式化。"""
    template = _make_template(template="示例：{{literal}}，值：{value}")

    rendered = template.render(value="{question}")

    assert rendered == "示例：{literal}，值：{question}"


def test_template_render_converts_non_string_values():
    """非字符串变量值按 str.format 语义转换为文本。"""
    template = _make_template(template="数量：{count}，占比：{ratio}")

    assert template.render(count=3, ratio=0.25) == "数量：3，占比：0.25"


def test_template_render_rejects_missing_variable():
    """缺失变量时抛 ValueError，信息包含模板标识和变量名。"""
    template = _make_template(template="问题：{question}\n背景：{context}")

    with pytest.raises(ValueError) as exc_info:
        template.render(question="问题")

    message = str(exc_info.value)
    assert "demo:v1" in message
    assert "context" in message
    assert "缺少变量" in message


def test_template_render_rejects_extra_variable():
    """传入模板未声明的变量时抛 ValueError，信息包含多余变量名。"""
    template = _make_template(template="问题：{question}")

    with pytest.raises(ValueError) as exc_info:
        template.render(question="问题", extra="多余")

    message = str(exc_info.value)
    assert "demo:v1" in message
    assert "extra" in message
    assert "多余变量" in message


def test_template_render_reports_missing_and_extra_together():
    """同时缺失和多余变量时，错误信息同时列出两类问题。"""
    template = _make_template(template="问题：{question}\n背景：{context}")

    with pytest.raises(ValueError) as exc_info:
        template.render(question="问题", wrong="错误")

    message = str(exc_info.value)
    assert "context" in message
    assert "wrong" in message
    assert "缺少变量" in message
    assert "多余变量" in message


def test_template_render_empty_variables_rejects_any_value():
    """无变量模板传入任何变量都视为多余变量。"""
    template = _make_template(template="纯文本模板")

    with pytest.raises(ValueError) as exc_info:
        template.render(question="问题")

    assert "question" in str(exc_info.value)


# ---------------------------------------------------------------------------
# PromptRegistry：注册与默认版本
# ---------------------------------------------------------------------------

def test_registry_first_version_becomes_default():
    """首次注册的版本自动成为默认版本，get 不传版本时返回它。"""
    registry = PromptRegistry()
    template = _make_template(version="v1")

    registry.register(template)

    assert registry.default_version("demo") == "v1"
    assert registry.get("demo") is template
    assert registry.get("demo", "v1") is template


def test_registry_new_version_does_not_switch_default():
    """新增版本只增加可选项，不隐式改变默认版本。"""
    registry = _make_registry()

    assert registry.default_version("demo") == "v1"
    assert registry.get("demo").version == "v1"
    assert registry.get("demo", "v2").version == "v2"


def test_registry_set_default_switches_version():
    """显式调用 set_default 后，默认版本切换，原版本仍可按号获取。"""
    registry = _make_registry()

    registry.set_default("demo", "v2")

    assert registry.default_version("demo") == "v2"
    assert registry.get("demo").version == "v2"
    assert registry.get("demo", "v1").version == "v1"


def test_registry_set_default_rejects_unknown_name_or_version():
    """切换默认版本时，未知名称或未知版本都抛 ValueError。"""
    registry = _make_registry()

    with pytest.raises(ValueError):
        registry.set_default("missing", "v1")
    with pytest.raises(ValueError) as exc_info:
        registry.set_default("demo", "v9")

    assert "v1" in str(exc_info.value)
    assert "v2" in str(exc_info.value)
    assert registry.default_version("demo") == "v1"


def test_registry_rejects_duplicate_name_and_version():
    """同一模板的同一版本只能注册一次，重复注册不覆盖旧对象。"""
    registry = PromptRegistry()
    original = _make_template(template="旧模板 {question}")
    registry.register(original)

    duplicate = _make_template(template="新模板 {question}")
    with pytest.raises(ValueError):
        registry.register(duplicate)

    assert registry.get("demo") is original


def test_registry_allows_same_version_under_different_names():
    """不同模板名称下可以存在相同的版本号。"""
    registry = PromptRegistry()
    router = _make_template(name="router", version="v1", template="路由 {question}")
    compose = _make_template(name="compose", version="v1", template="合成 {question}")

    registry.register(router)
    registry.register(compose)

    assert registry.get("router") is router
    assert registry.get("compose") is compose
    assert registry.list_names() == ("router", "compose")


@pytest.mark.parametrize("bad_template", [None, "text", {"name": "demo"}, 123])
def test_registry_register_rejects_non_template_object(bad_template):
    """注册非 PromptTemplate 对象时抛 TypeError。"""
    registry = PromptRegistry()

    with pytest.raises(TypeError):
        registry.register(bad_template)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# PromptRegistry：查询与列表
# ---------------------------------------------------------------------------

def test_registry_lists_keep_registration_order():
    """名称和版本列表都按首次注册顺序返回。"""
    registry = PromptRegistry()
    registry.register(_make_template(name="compose", version="v2"))
    registry.register(_make_template(name="compose", version="v1"))
    registry.register(_make_template(name="router", version="v1"))

    assert registry.list_names() == ("compose", "router")
    assert registry.list_versions("compose") == ("v2", "v1")
    assert registry.list_versions("router") == ("v1",)


def test_registry_list_names_empty_for_new_registry():
    """新建注册表不含任何模板。"""
    registry = PromptRegistry()

    assert registry.list_names() == ()


def test_registry_get_rejects_unknown_name_or_version():
    """未知名称或未知版本抛 ValueError，信息中给出可选项。"""
    registry = _make_registry()

    with pytest.raises(ValueError) as name_exc:
        registry.get("missing")
    assert "demo" in str(name_exc.value)

    with pytest.raises(ValueError) as version_exc:
        registry.get("demo", "v9")
    message = str(version_exc.value)
    assert "v1" in message
    assert "v2" in message


def test_registry_default_version_rejects_unknown_name():
    """查询未知模板的默认版本抛 ValueError。"""
    registry = _make_registry()

    with pytest.raises(ValueError):
        registry.default_version("missing")


def test_registry_list_versions_rejects_unknown_name():
    """查询未知模板的版本列表抛 ValueError。"""
    registry = _make_registry()

    with pytest.raises(ValueError):
        registry.list_versions("missing")


# ---------------------------------------------------------------------------
# PromptRegistry：渲染与版本 diff
# ---------------------------------------------------------------------------

def test_registry_render_uses_default_and_explicit_version():
    """render 不传版本用默认版本，传版本用指定版本。"""
    registry = _make_registry()

    assert registry.render("demo", question="ROE 多少？") == (
        "要求：ROE 多少？\n旧规则"
    )
    assert registry.render("demo", "v2", question="ROE 多少？") == (
        "要求：ROE 多少？\n新规则"
    )


def test_registry_render_propagates_template_validation_error():
    """模板渲染的缺失/多余变量错误原样向上传递。"""
    registry = _make_registry()

    with pytest.raises(ValueError) as missing_exc:
        registry.render("demo")
    assert "question" in str(missing_exc.value)

    with pytest.raises(ValueError) as extra_exc:
        registry.render("demo", question="问题", extra="多余")
    assert "extra" in str(extra_exc.value)


def test_registry_diff_returns_unified_diff():
    """不同版本 diff 包含版本头、hunk 头以及增删行。"""
    registry = _make_registry()

    result = registry.diff("demo", "v1", "v2")

    assert result.startswith("--- demo:v1\n+++ demo:v2\n")
    assert "@@" in result
    assert "-旧规则" in result
    assert "+新规则" in result
    assert "要求：{question}" in result


def test_registry_diff_identical_versions_returns_empty_string():
    """同一版本或内容完全相同的两个版本 diff 为空字符串。"""
    registry = PromptRegistry()
    registry.register(_make_template(version="v1", template="要求：{question}"))
    registry.register(_make_template(version="v2", template="要求：{question}"))

    assert registry.diff("demo", "v1", "v1") == ""
    assert registry.diff("demo", "v1", "v2") == ""


def test_registry_diff_rejects_unknown_name_or_version():
    """diff 遇到未知名称或版本抛 ValueError。"""
    registry = _make_registry()

    with pytest.raises(ValueError):
        registry.diff("missing", "v1", "v2")
    with pytest.raises(ValueError):
        registry.diff("demo", "v1", "v9")
    with pytest.raises(ValueError):
        registry.diff("demo", "v9", "v2")


def test_registry_instances_are_isolated():
    """两个注册表实例互不影响。"""
    first = _make_registry()
    second = PromptRegistry()
    second.register(_make_template(name="other", version="v1", template="其它 {question}"))

    assert first.list_names() == ("demo",)
    assert second.list_names() == ("other",)
    with pytest.raises(ValueError):
        second.get("demo")
    with pytest.raises(ValueError):
        first.get("other")
