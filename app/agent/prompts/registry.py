"""Prompt 模板注册表：管理多版本模板、默认版本、渲染与版本差异对比。

本模块只负责模板的注册、查询和版本比较，不包含任何具体业务 Prompt：

- 同一 ``name`` 可以注册多个 ``version``，完整保留历史版本，便于回滚、
  A/B 对比和评测迭代；
- 每个 ``name`` 有唯一默认版本：首次注册的版本自动成为默认版本，之后
  新增版本不会自动切换默认版本，必须通过 ``set_default`` 显式切换，
  避免新增实验版本意外改变线上行为；
- 列表类接口按注册顺序返回，保证输出稳定可复现；
- 查询不到名称或版本时统一抛出带可用信息的 ``ValueError``，避免调用方
  直接捕获底层 ``KeyError``。
"""

from __future__ import annotations

from difflib import unified_diff

from app.agent.prompts.template import PromptTemplate


class PromptRegistry:
    """Prompt 模板注册表。

    实例内部维护两张表：

    - ``_templates``：``name -> version -> PromptTemplate``，保存全部版本；
    - ``_defaults``：``name -> version``，记录每个名称当前默认版本。

    注册表之间互不影响，调用方可以创建独立实例用于测试或实验。
    """

    def __init__(self) -> None:
        self._templates: dict[str, dict[str, PromptTemplate]] = {}
        self._defaults: dict[str, str] = {}

    def _require_versions(self, name: str) -> dict[str, PromptTemplate]:
        """返回指定名称的版本映射，名称不存在时抛出 ``ValueError``。

        参数
        ----
        name:
            Prompt 模板名称。

        返回
        ----
        dict[str, PromptTemplate]
            该名称下已注册的版本映射，键为版本号，值为模板对象。

        异常
        ----
        ValueError
            name 尚未注册时抛出，错误信息附带当前已注册的名称列表。
        """
        versions = self._templates.get(name)
        if versions is None:
            available = ", ".join(self._templates) or "无"
            raise ValueError(
                f"Prompt 模板不存在：name={name}，已注册模板：{available}"
            )
        return versions

    def register(self, template: PromptTemplate) -> None:
        """注册一个 Prompt 模板版本。

        参数
        ----
        template:
            要注册的不可变模板对象。

        异常
        ----
        TypeError
            template 不是 ``PromptTemplate`` 实例时抛出。
        ValueError
            同一 ``(name, version)`` 已经注册过时抛出。

        说明
        ----
        某个 ``name`` 第一次注册时，该版本自动成为默认版本；之后注册的
        其他版本只增加可用版本，不改变默认版本。
        """
        if not isinstance(template, PromptTemplate):
            raise TypeError("template 必须是 PromptTemplate 实例")

        versions = self._templates.get(template.name)
        if versions is not None and template.version in versions:
            # 同一名称与版本号只允许注册一次，防止覆盖历史模板。
            raise ValueError(
                "Prompt 模板重复注册："
                f"name={template.name}, version={template.version}"
            )

        if versions is None:
            # 首次出现的名称建立版本表；后续版本复用同一张表。
            versions = {}
            self._templates[template.name] = versions
        versions[template.version] = template

        # 只有首次注册的名称才自动设置默认版本，后续版本不会隐式切换默认值。
        if template.name not in self._defaults:
            self._defaults[template.name] = template.version

    def set_default(self, name: str, version: str) -> None:
        """显式切换指定名称的默认版本。

        参数
        ----
        name:
            Prompt 模板名称。
        version:
            要设为默认的版本号，必须已经注册。

        异常
        ----
        ValueError
            名称不存在、版本不存在或版本号为空时抛出。
        """
        versions = self._require_versions(name)
        if not isinstance(version, str) or version not in versions:
            # 版本不存在时给出可用版本，方便命令行/测试定位。
            available = ", ".join(versions) or "无"
            raise ValueError(
                f"Prompt 模板版本不存在：name={name}, version={version}，"
                f"可用版本：{available}"
            )
        self._defaults[name] = version

    def get(self, name: str, version: str | None = None) -> PromptTemplate:
        """获取指定名称和版本的模板对象。

        参数
        ----
        name:
            Prompt 模板名称。
        version:
            模板版本号；为 None 时使用该名称的默认版本。

        返回
        ----
        PromptTemplate
            对应的不可变模板对象。

        异常
        ----
        ValueError
            名称不存在，或指定版本不存在时抛出；错误信息包含可用版本。
        """
        versions = self._require_versions(name)
        # 未指定版本时走当前默认版本；默认值只能通过 set_default 显式修改。
        resolved_version = (
            self._defaults[name] if version is None else version
        )
        template = versions.get(resolved_version)
        if template is None:
            available = ", ".join(versions) or "无"
            raise ValueError(
                f"Prompt 模板版本不存在：name={name}, "
                f"version={resolved_version}，可用版本：{available}"
            )
        return template

    def default_version(self, name: str) -> str:
        """返回指定名称当前的默认版本号。

        参数
        ----
        name:
            Prompt 模板名称。

        返回
        ----
        str
            当前默认版本号。

        异常
        ----
        ValueError
            名称不存在时抛出。
        """
        self._require_versions(name)
        return self._defaults[name]

    def list_names(self) -> tuple[str, ...]:
        """返回全部已注册的模板名称。

        返回
        ----
        tuple[str, ...]
            按首次注册顺序排列的名称元组；没有任何模板时返回空元组。
        """
        return tuple(self._templates)

    def list_versions(self, name: str) -> tuple[str, ...]:
        """返回指定名称已注册的全部版本号。

        参数
        ----
        name:
            Prompt 模板名称。

        返回
        ----
        tuple[str, ...]
            按注册顺序排列的版本号元组。

        异常
        ----
        ValueError
            名称不存在时抛出。
        """
        return tuple(self._require_versions(name))

    def render(
        self,
        name: str,
        version: str | None = None,
        **values: object,
    ) -> str:
        """按名称（和可选版本）渲染模板。

        参数
        ----
        name:
            Prompt 模板名称。
        version:
            模板版本号；为 None 时使用默认版本。
        **values:
            渲染模板所需的变量取值。

        返回
        ----
        str
            渲染后的完整 Prompt 文本。

        异常
        ----
        ValueError
            模板/版本不存在，或渲染时缺失/多余变量时抛出。
        """
        template = self.get(name, version)
        return template.render(**values)

    def diff(
        self,
        name: str,
        from_version: str,
        to_version: str,
    ) -> str:
        """比较同一模板两个版本的模板原文差异。

        参数
        ----
        name:
            Prompt 模板名称。
        from_version:
            作为基线的旧版本号。
        to_version:
            作为对比的新版本号。

        返回
        ----
        str
            标准 unified diff 文本，首两行分别标识旧版本和新版本；
            两个版本模板原文完全一致时返回空字符串。

        异常
        ----
        ValueError
            名称或任一版本不存在时抛出。

        说明
        ----
        比较的是模板原文（包含占位符），不做变量渲染；用于快速查看
        Prompt 改动内容并配合评测判断效果。
        """
        from_template = self.get(name, from_version)
        to_template = self.get(name, to_version)
        # 只比较模板原文，不渲染变量，便于查看 Prompt 版本改了什么。
        diff_lines = unified_diff(
            from_template.template.splitlines(),
            to_template.template.splitlines(),
            fromfile=f"{name}:{from_template.version}",
            tofile=f"{name}:{to_template.version}",
            lineterm="",
        )
        return "\n".join(diff_lines)


__all__ = ["PromptRegistry"]
