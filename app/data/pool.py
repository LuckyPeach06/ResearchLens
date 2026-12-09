"""MVP 股票池：20 家 A 股公司。

选择原则：
1. 剔除银行/保险/券商——毛利率、存货周转等指标口径不适用于金融企业；
2. 覆盖消费、制造、能源、科技等主要板块，便于做行业对比；
3. 优先大中市值、流动性好的公司，数据可得性高；
4. 包含科创板（688981），验证不同板块的数据兼容性。

`sector` 是自定义板块（用于股票池分组）；入库时以 AkShare 返回的
申万行业分类为准，写入 stock.industry。
"""

from __future__ import annotations

STOCK_POOL: list[dict] = [
    {"code": "600519", "name": "贵州茅台", "sector": "食品饮料"},
    {"code": "000858", "name": "五粮液", "sector": "食品饮料"},
    {"code": "600887", "name": "伊利股份", "sector": "食品饮料"},
    {"code": "300750", "name": "宁德时代", "sector": "电力设备"},
    {"code": "601012", "name": "隆基绿能", "sector": "电力设备"},
    {"code": "002594", "name": "比亚迪", "sector": "汽车"},
    {"code": "600276", "name": "恒瑞医药", "sector": "医药生物"},
    {"code": "000333", "name": "美的集团", "sector": "家用电器"},
    {"code": "000651", "name": "格力电器", "sector": "家用电器"},
    {"code": "600900", "name": "长江电力", "sector": "公用事业"},
    {"code": "601899", "name": "紫金矿业", "sector": "有色金属"},
    {"code": "600028", "name": "中国石化", "sector": "石油石化"},
    {"code": "601857", "name": "中国石油", "sector": "石油石化"},
    {"code": "002415", "name": "海康威视", "sector": "电子"},
    {"code": "600050", "name": "中国联通", "sector": "通信"},
    {"code": "601088", "name": "中国神华", "sector": "煤炭"},
    {"code": "600309", "name": "万华化学", "sector": "基础化工"},
    {"code": "002475", "name": "立讯精密", "sector": "电子"},
    {"code": "688981", "name": "中芯国际", "sector": "电子"},
    {"code": "000725", "name": "京东方A", "sector": "电子"},
]

POOL_BY_CODE = {item["code"]: item for item in STOCK_POOL}
