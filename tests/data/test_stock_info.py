"""fetch_stock_info 的东财成功、跳过和降级测试。

测试不访问网络：
- 用 monkeypatch 替换 ak.stock_individual_info_em；
- 验证 use_eastmoney=False 时完全不调用东财；
- 验证东财成功时字段解析和 stock_info_source；
- 验证东财异常时降级到股票池。
"""

from datetime import date

import pandas as pd
import pytest

import app.data.financials as financials


def test_skip_eastmoney_does_not_call_api(monkeypatch):
    """use_eastmoney=False 时不调用东财，直接使用股票池兜底。"""
    called = {"value": False}

    def fake_api(*args, **kwargs):
        called["value"] = True
        raise AssertionError("use_eastmoney=False 时不应调用东财")

    monkeypatch.setattr(financials.ak, "stock_individual_info_em", fake_api)

    info = financials.fetch_stock_info(
        "601088",
        fallback_name="中国神华",
        fallback_industry="煤炭",
        use_eastmoney=False,
    )

    assert called["value"] is False
    assert info.iloc[0]["name"] == "中国神华"
    assert info.iloc[0]["industry"] == "煤炭"
    assert info.iloc[0]["list_date"] is None
    assert info.iloc[0]["total_shares"] is None
    assert info.attrs["stock_info_source"] == "pool_fallback"


def test_eastmoney_success_parses_fields(monkeypatch):
    """东财成功时解析名称、行业、上市日和总股本，并标记来源。"""
    def fake_api(symbol=None, **kwargs):
        return pd.DataFrame(
            {
                "item": ["股票简称", "行业", "上市时间", "总股本"],
                "value": ["中国神华", "煤炭", "20071009", 21689000000],
            }
        )

    monkeypatch.setattr(financials.ak, "stock_individual_info_em", fake_api)

    info = financials.fetch_stock_info(
        "601088",
        fallback_name="兜底名称",
        fallback_industry="兜底行业",
        use_eastmoney=True,
    )

    assert info.iloc[0]["name"] == "中国神华"
    assert info.iloc[0]["industry"] == "煤炭"
    assert info.iloc[0]["list_date"] == date(2007, 10, 9)
    assert info.iloc[0]["total_shares"] == 21689000000
    assert info.attrs["stock_info_source"] == "eastmoney"


def test_eastmoney_failure_falls_back_to_pool(monkeypatch):
    """东财异常时降级到股票池，并标记 pool_fallback。"""
    def fake_api(*args, **kwargs):
        raise RuntimeError("Push2RateLimitError")

    monkeypatch.setattr(financials.ak, "stock_individual_info_em", fake_api)

    with pytest.warns(RuntimeWarning):
        info = financials.fetch_stock_info(
            "601088",
            fallback_name="中国神华",
            fallback_industry="煤炭",
            use_eastmoney=True,
        )

    assert info.iloc[0]["name"] == "中国神华"
    assert info.iloc[0]["industry"] == "煤炭"
    assert info.iloc[0]["list_date"] is None
    assert info.iloc[0]["total_shares"] is None
    assert info.attrs["stock_info_source"] == "pool_fallback"
