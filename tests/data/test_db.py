from pathlib import Path

import duckdb
import pytest

from app.data.db import (
    connect,
    init_schema,
    open_existing_db,
    reset_schema,
    resolve_db_path,
)


def test_init_schema_creates_tables(tmp_path):
    conn = connect(tmp_path / "test.duckdb")
    init_schema(conn)
    tables = {row[0] for row in conn.execute("SHOW TABLES").fetchall()}
    assert tables == {
        "stock",
        "price_daily",
        "index_daily",
        "financial_report",
    }
    conn.close()

def test_init_schema_repeat(tmp_path):
    conn = connect(tmp_path / "test.duckdb")
    init_schema(conn)
    init_schema(conn)
    tables = {row[0] for row in conn.execute("SHOW TABLES").fetchall()}
    assert tables == {
        "stock",
        "price_daily",
        "index_daily",
        "financial_report",
    }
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
    conn.execute(
        "INSERT INTO index_daily (index_code, trade_date, close) VALUES "
        "('000300', DATE '2024-01-02', 3400.0)"
    )
    assert conn.execute("SELECT COUNT(*) FROM index_daily").fetchone()[0] == 1

    reset_schema(conn)
    # 验证表结构依然存在
    tables = {row[0] for row in conn.execute("SHOW TABLES").fetchall()}
    assert "stock" in tables
    assert "index_daily" in tables
    # 校验数据行数是否为0
    assert conn.execute("SELECT COUNT(*) FROM stock").fetchone()[0] == 0
    assert conn.execute("SELECT COUNT(*) FROM index_daily").fetchone()[0] == 0

    conn.close()


def test_resolve_db_path_returns_existing_path(tmp_path):
    """数据库文件存在时返回该路径。"""
    db_path = tmp_path / "existing.duckdb"
    conn = connect(db_path)
    conn.close()

    assert resolve_db_path(db_path) == db_path


def test_resolve_db_path_rejects_missing_file_without_creating(tmp_path):
    """数据库文件不存在时抛 RuntimeError，且不会创建空库文件。"""
    db_path = tmp_path / "missing.duckdb"

    with pytest.raises(RuntimeError, match="财务数据库不存在"):
        resolve_db_path(db_path)

    assert not db_path.exists()


def test_open_existing_db_yields_connection_and_closes(tmp_path):
    """上下文管理器正常提供连接，退出后连接被关闭。"""
    db_path = tmp_path / "existing.duckdb"
    conn = connect(db_path)
    init_schema(conn)
    conn.execute("INSERT INTO stock (code, name) VALUES ('601088', '中国神华')")
    conn.close()

    with open_existing_db(db_path) as query_conn:
        rows = query_conn.execute("SELECT name FROM stock WHERE code = ?", ["601088"]).fetchall()

    assert rows == [("中国神华",)]
    with pytest.raises(duckdb.Error):
        query_conn.execute("SELECT 1")


def test_open_existing_db_rejects_missing_file_without_creating(tmp_path):
    """文件不存在时打开失败，且不留下空数据库文件。"""
    db_path = tmp_path / "missing.duckdb"

    with pytest.raises(RuntimeError, match="财务数据库不存在"):
        with open_existing_db(db_path):
            pass

    assert not db_path.exists()