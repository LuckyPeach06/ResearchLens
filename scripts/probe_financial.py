import akshare as ak

# 1) abstract：宽表，先看结构
abstract = ak.stock_financial_abstract(symbol="601088")
print(abstract.shape)
print("-----------------")
print(abstract["选项"].unique())
print("-----------------")
print(abstract["指标"].head(20).tolist())
print("-----------------")
print([c for c in abstract.columns if str(c).startswith("2025")][:8])
common = abstract[abstract["选项"] == "常用指标"].set_index("指标")
print("abstract 营业成本 20251231:", common.at["营业成本", "20251231"])


# 2) 利润表：重点看 营业收入 / 营业成本 / 归母净利润
income = ak.stock_financial_report_sina(symbol="sh601088", indicator="利润表")
print(income.shape)
print("-----------------")
print([c for c in income.columns if "营业" in str(c) or "净利润" in str(c)])
print("-----------------")
row = income[income["报告日"].astype(str) == "20251231"].iloc[0]
print(row[["营业收入", "营业成本", "归属于母公司所有者的净利润"]])
print("利润表 营业成本 20251231:", row["营业成本"])
print("利润表 营业总成本 20251231:", row["营业总成本"])

# 3) 资产负债表：重点看 资产/负债/权益/少数股东/股本
balance = ak.stock_financial_report_sina(symbol="sh601088", indicator="资产负债表")
print(balance.shape)
print("-----------------")
print([c for c in balance.columns if any(k in str(c) for k in ["资产总计", "负债合计", "权益", "少数股东", "实收资本"])])