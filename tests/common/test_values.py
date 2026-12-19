"""公共值归一化函数测试。

验证 app.common.values 中三个读取结果转换函数对 SQL NULL、
数值和布尔缺失标记的处理。
"""

from app.common.values import (
    to_bool_or_false,
    to_float_or_none,
    to_int_or_none,
)


def test_to_float_or_none():
    """None 保持 None，非空值转成 float。"""
    assert to_float_or_none(None) is None
    assert to_float_or_none(3) == 3.0
    assert isinstance(to_float_or_none(3), float)
    assert to_float_or_none("2.5") == 2.5


def test_to_int_or_none():
    """None 保持 None，非空值转成 int。"""
    assert to_int_or_none(None) is None
    assert to_int_or_none(3) == 3
    assert isinstance(to_int_or_none(3), int)
    assert to_int_or_none(3.9) == 3
    assert to_int_or_none("4") == 4


def test_to_bool_or_false():
    """None 按 False 处理，其余值转成 bool。"""
    assert to_bool_or_false(None) is False
    assert to_bool_or_false(False) is False
    assert to_bool_or_false(True) is True
    assert to_bool_or_false(0) is False
    assert to_bool_or_false(1) is True
