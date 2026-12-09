from pathlib import Path

import pytest

from app.data.db import connect, init_schema, reset_schema


def test_init_schema_creates_tables(tmp_path):
    conn = connect(tmp_path / "test.duckdb")
    init_schema(conn)
    tables = {row[0] for row in conn.execute("SHOW TABLES").fetchall()}
    assert tables == {"stock", "price_daily", "financial_report", "metric"}
    conn.close()

def test_init_schema_repeat(tmp_path):
    conn = connect(tmp_path / "test.duckdb")
    init_schema(conn)
    init_schema(conn)
    tables = {row[0] for row in conn.execute("SHOW TABLES").fetchall()}
    assert tables == {"stock", "price_daily", "financial_report", "metric"}
    conn.close()


def test_reset_schema(tmp_path):
    conn = connect(tmp_path / "test.duckdb")
    init_schema(conn)
    # 插入数据
    INSEART_SCHEMA = """
    INSERT INTO stock (code, name, industry, list_date, total_shares) 
    VALUES 
    ('600519.SH', '贵州茅台', '白酒', '2001-08-27', 1256197800),
    ('000858.SZ', '五粮液', '白酒', '1998-04-27', 3881608000),
    ('300750.SZ', '宁德时代', '电池', '2018-06-11', 4399000000),
    ('601318.SH', '中国平安', '保险', '2007-03-01', 18200000000);
    """
    conn.execute(INSEART_SCHEMA)
    # 校验数据是否插入成功
    assert conn.execute("SELECT COUNT(*) FROM stock").fetchone()[0] == 4

    reset_schema(conn)
    # 验证表结构依然存在
    tables = {row[0] for row in conn.execute("SHOW TABLES").fetchall()}
    assert "stock" in tables 
    # 校验数据行数是否为0
    assert conn.execute("SELECT COUNT(*) FROM stock").fetchone()[0] == 0

    conn.close()