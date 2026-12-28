"""Prompt 模板模型：定义不可变模板对象并负责变量解析与渲染。

本模块只描述“一条 Prompt 模板”是什么以及如何安全渲染：

- 不负责模板注册、默认版本选择和版本差异比较（由 ``registry`` 模块负责）；
- 不包含具体业务 Prompt 文本（由各业务模板模块定义）。

设计约束
--------
- 模板对象创建后不可修改（``frozen=True``），避免运行期被意外改写；
- 变量清单从模板文本自动解析，不单独维护一份手写变量列表，防止模板
  与元数据不一致；
- 占位符只支持 ``{变量名}`` 这一种简单形式，模板中的字面量花括号需
  写成 ``{{`` / ``}}``（遵循 ``str.format`` 语义）；
- 渲染时严格校验缺失变量与多余变量，变量名拼写错误会立即暴露。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from string import Formatter


def _extract_variables(template: str) -> tuple[str, ...]:
    """从模板文本中解析占位符变量名。

    参数
    ----
    template:
        已经过非空校验的模板文本。

    返回
    ----
    tuple[str, ...]
        按变量首次出现顺序排列、已去重的变量名元组。

    异常
    ----
    ValueError
        模板格式语法非法，或占位符不是简单的 ``{变量名}`` 形式时抛出。
    """
    variables: list[str] = []
    seen: set[str] = set()

    try:
        parsed = list(Formatter().parse(template))
    except ValueError as exc:
        raise ValueError(f"Prompt 模板格式不合法：{exc}") from exc

    for _, field_name, format_spec, conversion in parsed:
        if field_name is None:
            continue

        # 只允许简单的标识符变量名，拒绝属性访问、下标、位置参数和空占位符。
        # 同时拒绝格式说明符与转换符，避免模板执行额外格式化逻辑。
        if not field_name.isidentifier():
            raise ValueError(
                "Prompt 模板只支持 {变量名} 形式的占位符，"
                f"实际为：{{{field_name}}}"
            )
        if format_spec:
            raise ValueError(
                "Prompt 模板占位符不支持格式说明符："
                f"{{{field_name}:{format_spec}}}"
            )
        if conversion:
            raise ValueError(
                "Prompt 模板占位符不支持转换符："
                f"{{{field_name}!{conversion}}}"
            )

        if field_name not in seen:
            seen.add(field_name)
            variables.append(field_name)

    return tuple(variables)


@dataclass(frozen=True)
class PromptTemplate:
    """不可变的 Prompt 模板。

    属性
    ----
    name:
        模板名称，例如 ``router``、``compose``。
    version:
        模板版本，例如 ``v1``；只要求非空字符串，不限制具体格式。
    template:
        模板原文，使用 ``{变量名}`` 作为占位符。
    description:
        模板用途说明，可为空字符串。
    variables:
        自动从 ``template`` 解析出的变量名元组，按首次出现顺序去重；
        初始化后自动生成，调用方无需传入。
    """

    name: str
    version: str
    template: str
    description: str = ""
    variables: tuple[str, ...] = field(init=False)

    def __post_init__(self) -> None:
        """校验模板元数据并自动解析变量清单。

        异常
        ----
        ValueError
            name/version/template 为空或类型不正确、description 不是字符串，
            或模板占位符格式不合法时抛出。
        """
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("Prompt 模板 name 必须是非空字符串")
        if not isinstance(self.version, str) or not self.version.strip():
            raise ValueError("Prompt 模板 version 必须是非空字符串")
        if not isinstance(self.template, str) or not self.template.strip():
            raise ValueError("Prompt 模板 template 必须是非空字符串")
        if not isinstance(self.description, str):
            raise ValueError("Prompt 模板 description 必须是字符串")

        # frozen dataclass 不能直接赋值，需要通过 object.__setattr__ 写入
        # 派生字段；variables 完全由 template 决定，保证元数据与模板一致。
        object.__setattr__(self, "variables", _extract_variables(self.template))

    def render(self, **values: object) -> str:
        """使用给定变量渲染模板。

        参数
        ----
        **values:
            模板占位符变量名到取值的映射；键必须与 ``self.variables``
            完全一致，缺失或多余都会报错。

        返回
        ----
        str
            占位符替换后的模板文本；传入值里的花括号不会被二次格式化。

        异常
        ----
        ValueError
            存在缺失变量或多余变量时抛出，错误信息包含模板名称、版本和
            具体变量名，便于定位调用方与模板的契约不一致。
        """
        # 双向校验变量契约：缺少占位符取值或传入多余变量都直接报错。
        missing = [name for name in self.variables if name not in values]
        extra = sorted(set(values) - set(self.variables))
        if missing or extra:
            problems: list[str] = []
            if missing:
                problems.append(f"缺少变量：{', '.join(missing)}")
            if extra:
                problems.append(f"多余变量：{', '.join(extra)}")
            raise ValueError(
                f"Prompt 模板 {self.name}:{self.version} 渲染失败（"
                + "；".join(problems)
                + "）"
            )
        return self.template.format(**values)


__all__ = ["PromptTemplate"]
