"""巨潮年报公告筛选逻辑测试。

纯离线测试，不访问网络；使用构造的公告记录覆盖真实踩坑场景：
1. “年度报告网上说明会通知”先出现时不能被选中；
2. “独立董事关于年度报告的独立意见”等非年报全文必须排除；
3. 兼容“2025年年报”“2024年年报报告”等标题变体；
4. 同时存在 H 股公告与 A 股正式年报时优先 A 股正式年度报告；
5. 只有摘要/英文版/通知时抛出未找到异常。
"""

from __future__ import annotations

import pytest

from app.data.annual_reports import _select_annual_report
from app.data.pool import POOL_BY_CODE


def _record(title: str, announce_time: str = "2026-04-20 00:00:00") -> dict:
    """构造一条最小公告记录，只保留筛选逻辑会读取的字段。"""
    return {"公告标题": title, "公告时间": announce_time, "公告链接": ""}


def test_select_annual_report_skips_online_briefing_notice():
    """说明会通知虽然含“2025年年度报告”，也必须跳过并选择正式年度报告。"""
    records = [
        _record("关于举行2025年年度报告网上说明会的通知", "2026-04-22 00:00:00"),
        _record("2025年年度报告", "2026-04-15 00:00:00"),
        _record("2025年年度报告摘要", "2026-04-15 00:00:00"),
    ]

    selected = _select_annual_report(records, "002475", 2025)

    assert selected["公告标题"] == "2025年年度报告"


def test_select_annual_report_excludes_independent_director_opinion():
    """独立董事关于年度报告的独立意见不是年报全文，不能作为年报下载。"""
    records = [
        _record(
            "中国联合网络通信股份有限公司独立董事关于2021年年度报告的独立意见",
            "2022-03-12 00:00:00",
        ),
        _record("中国联合网络通信股份有限公司2021年年度报告", "2022-03-11 00:00:00"),
    ]

    selected = _select_annual_report(records, "600050", 2021)

    assert selected["公告标题"] == "中国联合网络通信股份有限公司2021年年度报告"


@pytest.mark.parametrize(
    "title",
    [
        "中国石油天然气股份有限公司2025年年报",
        "中国石油天然气股份有限公司2025年度报告",
        "中国石油天然气股份有限公司2025年年度报告",
    ],
)
def test_select_annual_report_accepts_short_nianbao_variants(title):
    """“年报”“年度报告”和“2025年年度报告”写法都能匹配。"""
    selected = _select_annual_report([_record(title)], "601857", 2025)
    assert selected["公告标题"] == title


def test_select_annual_report_accepts_typo_nianbao_report():
    """兼容巨潮中“2024年年报报告”这类特殊标题，并排除摘要。"""
    records = [
        _record("紫金矿业集团股份有限公司2024年年度报告摘要"),
        _record("紫金矿业集团股份有限公司2024年年报报告"),
    ]

    selected = _select_annual_report(records, "601899", 2024)

    assert selected["公告标题"] == "紫金矿业集团股份有限公司2024年年报报告"


def test_select_annual_report_prefers_a_share_report_over_h_share_notice():
    """同时存在 H 股公告和正式 A 股年报时优先正式 A 股年报。"""
    records = [
        _record("某公司H股市场公告-2021年年度报告"),
        _record("某公司2021年年度报告"),
    ]

    selected = _select_annual_report(records, "601899", 2021)

    assert selected["公告标题"] == "某公司2021年年度报告"


def test_select_annual_report_raises_when_only_excluded_announcements():
    """只有摘要/英文版/说明会通知时视为没有找到正式年报。"""
    records = [
        _record("2025年年度报告摘要"),
        _record("2025年年度报告(英文版）"),
        _record("关于召开2025年年度报告网上说明会并征集问题的公告"),
    ]

    with pytest.raises(ValueError, match="未找到 002594 2025 年年度报告公告"):
        _select_annual_report(records, "002594", 2025)


def test_stock_pool_replaced_zijin_with_china_aluminum():
    """股票池中紫金矿业已替换为中国铝业，仍保持 20 家。"""
    assert POOL_BY_CODE["601600"]["name"] == "中国铝业"
    assert POOL_BY_CODE["601600"]["sector"] == "有色金属"
    assert "601899" not in POOL_BY_CODE
    assert len(POOL_BY_CODE) == 20
