import akshare as ak
"""
    东方财富请求后被限流，降级为腾讯源测试
"""
df = ak.stock_zh_a_hist_tx(
    symbol="601088",
    start_date="20261101",
    end_date="20261130",
    adjust=""
)

print(df.head())
print("--------------")
print(df.tail())
print("--------------")
print(df.info())
print("shape:", df.shape)
print("dtypes:\n", df.dtypes)