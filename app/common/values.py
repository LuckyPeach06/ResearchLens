"""数据库查询结果的基础值归一化工具。

本模块只负责把 DuckDB 返回的标量值转换成工具层返回结构需要的 Python
原生类型，属于“读取结果转换”，不负责参数校验，也不负责清洗外部接口
的脏数据（千分位、NaN、inf 等由数据层各自处理）。
"""

from __future__ import annotations


def to_float_or_none(value: object) -> float | None:
    """把查询结果转成 float；SQL NULL（Python None）保持 None。

    不把 None 转成 0.0，避免缺失金额被误认为真实为零。
    """
    # 数据库 NULL 保持 None，不补 0，避免缺失值被误读为真实数据。
    return float(value) if value is not None else None


def to_int_or_none(value: object) -> int | None:
    """把查询结果转成 int；SQL NULL（Python None）保持 None。

    主要用于股数等整数字段；DuckDB BIGINT 返回 int，转一手保证类型稳定。
    """
    return int(value) if value is not None else None


def to_bool_or_false(value: object) -> bool:
    """把查询结果转成 bool；SQL NULL（Python None）按 False 处理。

    用于 ``income_missing`` / ``balance_missing`` 等缺失标记：建表默认值为
    FALSE，旧数据或手工导入可能留下 NULL；从业务语义看 NULL 不应表示
    “报表缺失”，因此统一归一化为 False。
    """
    # 缺失标记建表默认 FALSE，历史 NULL 按“未缺失”语义归一化为 False。
    return bool(value) if value is not None else False


__all__ = [
    "to_bool_or_false",
    "to_float_or_none",
    "to_int_or_none",
]
