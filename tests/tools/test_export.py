"""Excel 导出工具测试。

所有测试都使用 ``tmp_path`` 和内存构造的数据，不读取真实 DuckDB，
不访问网络。覆盖点：

1. 三种输入结构（筛选结果 / 财务原始数据 / 指标计算结果）的表头、
   字段映射、数值与基础格式；
2. 空列表 / 空 periods / 空 metrics 的表头工作簿；
3. 文件名、输出目录、数据结构与单元格值校验；
4. 目录创建失败、原子替换失败的异常包装与临时文件清理；
5. 同名文件覆盖写入；
6. 工具守卫的审计日志集成。
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import pytest
from openpyxl import load_workbook

import app.tools.export as export_module
from app.tools.export import MAX_COLUMN_WIDTH, export_excel
from app.tools.guard import TOOL_AUDIT_LOGGER_NAME


# ---------------------------------------------------------------------------
# 测试数据构造
# ---------------------------------------------------------------------------

SCREEN_HEADERS = [
    "股票代码",
    "公司名称",
    "行业",
    "报告期",
    "ROE",
    "毛利率",
    "营收同比",
    "净利润同比",
    "PE",
    "PB",
]

FINANCIAL_HEADERS = [
    "股票代码",
    "公司名称",
    "报告期",
    "营业收入",
    "归母净利润",
    "总资产",
    "总负债",
    "归母权益",
    "少数股东权益",
    "经营活动现金流净额",
    "毛利润",
    "期末总股本",
    "利润表缺失",
    "资产负债表缺失",
]

METRICS_HEADERS = [
    "股票代码",
    "公司名称",
    "报告期",
    "指标",
    "指标值",
    "计算公式",
    "原因",
]


def _sample_screen_rows() -> list[dict]:
    """构造两条 screen_stocks 结果。"""
    return [
        {
            "code": "601088",
            "company_name": "中国神华",
            "industry": "煤炭",
            "period": "2025-12-31",
            "metrics": {
                "roe": 0.2,
                "gross_margin": 0.35,
                "revenue_yoy": 0.25,
                "profit_yoy": 0.2,
                "pe": 5.0,
                "pb": 1.0,
            },
        },
        {
            "code": "600519",
            "company_name": "贵州茅台",
            "industry": "白酒",
            "period": "2025-12-31",
            "metrics": {
                "roe": 0.3,
                "gross_margin": 0.9,
                "revenue_yoy": 0.1,
                "profit_yoy": 0.12,
                "pe": 20.0,
                "pb": 8.0,
            },
        },
    ]


def _sample_financials() -> dict:
    """构造 get_financials 结果，包含两期数据和缺失/标记场景。"""
    return {
        "code": "601088",
        "company_name": "中国神华",
        "periods": [
            {
                "period": "2025-12-31",
                "revenue": 20_000_000.0,
                "net_profit": 2_400_000.0,
                "total_assets": 25_000_000.0,
                "total_liabilities": 12_000_000.0,
                "equity": 12_000_000.0,
                "minority_interest": 1_000_000.0,
                "operating_cash_flow": 3_000_000.0,
                "gross_profit": 7_000_000.0,
                "total_shares": 1_000_000,
                "income_missing": False,
                "balance_missing": False,
            },
            {
                "period": "2024-12-31",
                "revenue": 16_000_000.0,
                "net_profit": 2_000_000.0,
                "total_assets": None,
                "total_liabilities": None,
                "equity": None,
                "minority_interest": None,
                "operating_cash_flow": None,
                "gross_profit": None,
                "total_shares": 1_000_000,
                "income_missing": False,
                "balance_missing": True,
            },
        ],
    }


def _sample_metrics() -> dict:
    """构造 calc_metrics 结果，包含正常值、空值和失败原因。"""
    return {
        "code": "601088",
        "company_name": "中国神华",
        "period": "2025-12-31",
        "metrics": {
            "roe": {
                "value": 0.2,
                "formula": "net_profit / equity",
                "inputs": {},
                "reason": None,
            },
            "pe": {
                "value": 5.0,
                "formula": "price * total_shares / net_profit_ttm",
                "inputs": {},
                "reason": None,
            },
            "pb": {
                "value": None,
                "formula": "price * total_shares / equity",
                "inputs": {},
                "reason": "equity <= 0，无法计算 PB",
            },
        },
    }


def _parse_audit_records(caplog) -> list[dict]:
    """从 caplog 中解析工具审计 logger 输出的 JSON 记录。"""
    return [
        json.loads(record.getMessage())
        for record in caplog.records
        if record.name == TOOL_AUDIT_LOGGER_NAME
    ]


# ---------------------------------------------------------------------------
# 正常导出：三种输入结构与字段映射
# ---------------------------------------------------------------------------

def test_export_excel_screen_result(tmp_path):
    """筛选结果导出为「股票筛选」Sheet，指标拍平为列且格式正确。"""
    output_path = export_excel(
        _sample_screen_rows(),
        "screen.xlsx",
        output_dir=tmp_path,
    )

    target = tmp_path / "screen.xlsx"
    assert Path(output_path) == target.resolve()
    assert target.is_file()

    workbook = load_workbook(output_path)
    try:
        assert workbook.sheetnames == ["股票筛选"]
        worksheet = workbook["股票筛选"]
        assert [cell.value for cell in worksheet[1]] == SCREEN_HEADERS

        first_row = [cell.value for cell in worksheet[2]]
        assert first_row[:4] == ["601088", "中国神华", "煤炭", "2025-12-31"]
        assert first_row[4:] == pytest.approx([0.2, 0.35, 0.25, 0.2, 5.0, 1.0])

        second_row = [cell.value for cell in worksheet[3]]
        assert second_row[:4] == ["600519", "贵州茅台", "白酒", "2025-12-31"]
        assert second_row[4:] == pytest.approx([0.3, 0.9, 0.1, 0.12, 20.0, 8.0])

        # 表头样式、冻结首行、自动筛选与数字显示格式。
        assert worksheet["A1"].font.bold is True
        assert worksheet.freeze_panes == "A2"
        assert worksheet.auto_filter.ref == "A1:J3"
        assert worksheet["E2"].number_format == "0.00%"
        assert worksheet["H2"].number_format == "0.00%"
        assert worksheet["I2"].number_format == "0.00"
        assert worksheet["J2"].number_format == "0.00"
        assert worksheet.column_dimensions["A"].width >= 10
        assert worksheet.column_dimensions["A"].width <= MAX_COLUMN_WIDTH
    finally:
        workbook.close()


def test_export_excel_financials_result(tmp_path):
    """财务原始数据导出为「财务数据」Sheet，保留缺失值与标记。"""
    output_path = export_excel(
        _sample_financials(),
        "financials.xlsx",
        output_dir=tmp_path,
    )

    workbook = load_workbook(output_path)
    try:
        assert workbook.sheetnames == ["财务数据"]
        worksheet = workbook["财务数据"]
        assert [cell.value for cell in worksheet[1]] == FINANCIAL_HEADERS

        first_row = [cell.value for cell in worksheet[2]]
        assert first_row[0] == "601088"
        assert first_row[1] == "中国神华"
        assert first_row[2] == "2025-12-31"
        assert first_row[3] == pytest.approx(20_000_000.0)
        assert first_row[4] == pytest.approx(2_400_000.0)
        assert first_row[11] == 1_000_000
        assert first_row[12] is False
        assert first_row[13] is False

        second_row = [cell.value for cell in worksheet[3]]
        assert second_row[2] == "2024-12-31"
        # None 必须保持空单元格，而不是写成 0。
        assert second_row[5] is None
        assert second_row[8] is None
        assert second_row[13] is True

        assert worksheet["D2"].number_format == "#,##0.00"
        assert worksheet["L2"].number_format == "#,##0"
    finally:
        workbook.close()


def test_export_excel_calc_metrics_result(tmp_path):
    """指标计算结果导出为「财务指标」Sheet，包含指标值、公式和原因。"""
    output_path = export_excel(
        _sample_metrics(),
        "metrics.xlsx",
        output_dir=tmp_path,
    )

    workbook = load_workbook(output_path)
    try:
        assert workbook.sheetnames == ["财务指标"]
        worksheet = workbook["财务指标"]
        assert [cell.value for cell in worksheet[1]] == METRICS_HEADERS

        rows = [
            [cell.value for cell in row]
            for row in worksheet.iter_rows(min_row=2, max_row=4)
        ]
        assert rows[0] == [
            "601088",
            "中国神华",
            "2025-12-31",
            "ROE",
            0.2,
            "net_profit / equity",
            None,
        ]
        assert rows[1][3] == "PE"
        assert rows[1][4] == 5.0
        assert rows[2][3] == "PB"
        assert rows[2][4] is None
        assert rows[2][6] == "equity <= 0，无法计算 PB"
    finally:
        workbook.close()


# ---------------------------------------------------------------------------
# 空结果边界
# ---------------------------------------------------------------------------

def test_export_excel_empty_results_create_header_only_workbooks(tmp_path):
    """空筛选列表、空 periods、空 metrics 都导出仅表头的合法文件。"""
    screen_path = export_excel(
        [],
        "empty_screen.xlsx",
        output_dir=tmp_path,
    )
    workbook = load_workbook(screen_path)
    try:
        worksheet = workbook["股票筛选"]
        assert worksheet.max_row == 1
        assert worksheet.max_column == len(SCREEN_HEADERS)
        assert worksheet.freeze_panes == "A2"
    finally:
        workbook.close()

    financials_path = export_excel(
        {"code": "601088", "company_name": "中国神华", "periods": []},
        "empty_financials.xlsx",
        output_dir=tmp_path,
    )
    workbook = load_workbook(financials_path)
    try:
        worksheet = workbook["财务数据"]
        assert worksheet.max_row == 1
        assert worksheet.max_column == len(FINANCIAL_HEADERS)
    finally:
        workbook.close()

    metrics_path = export_excel(
        {
            "code": "601088",
            "company_name": "中国神华",
            "period": "2025-12-31",
            "metrics": {},
        },
        "empty_metrics.xlsx",
        output_dir=tmp_path,
    )
    workbook = load_workbook(metrics_path)
    try:
        worksheet = workbook["财务指标"]
        assert worksheet.max_row == 1
        assert worksheet.max_column == len(METRICS_HEADERS)
    finally:
        workbook.close()


# ---------------------------------------------------------------------------
# 参数与数据校验
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "bad_filename",
    [
        "",
        "   ",
        None,
        123,
        "dir/report.xlsx",
        "dir\\report.xlsx",
        "../report.xlsx",
        "..",
        ".xlsx",
        "report.xls",
        "report",
        "bad:name.xlsx",
    ],
    ids=[
        "empty",
        "whitespace",
        "none",
        "int",
        "slash",
        "backslash",
        "parent-traversal",
        "dotdot",
        "only-suffix",
        "wrong-suffix",
        "no-suffix",
        "illegal-char",
    ],
)
def test_export_excel_rejects_invalid_filename(tmp_path, bad_filename):
    """非法文件名统一抛 ValueError，且不创建任何输出文件。"""
    with pytest.raises(ValueError, match="filename"):
        export_excel(
            _sample_screen_rows(),
            bad_filename,
            output_dir=tmp_path,
        )

    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize(
    "bad_output_dir",
    ["", "   ", 123],
    ids=["empty-string", "whitespace-string", "int"],
)
def test_export_excel_rejects_invalid_output_dir(tmp_path, bad_output_dir):
    """非法 output_dir 抛 ValueError。"""
    with pytest.raises(ValueError, match="output_dir"):
        export_excel(
            _sample_screen_rows(),
            "report.xlsx",
            output_dir=bad_output_dir,
        )


@pytest.mark.parametrize(
    "bad_data",
    [
        "not-a-result",
        123,
        None,
        {},
        {"code": "601088", "company_name": "中国神华", "periods": "not-list"},
        {
            "code": "601088",
            "company_name": "中国神华",
            "periods": [{"period": "2025-12-31"}],
        },
        [{"code": "601088"}],
        [
            {
                "code": "601088",
                "company_name": "中国神华",
                "industry": "煤炭",
                "period": "2025-12-31",
                "metrics": {"roe": 0.2},
            }
        ],
        {
            "code": "601088",
            "company_name": "中国神华",
            "period": "2025-12-31",
            "metrics": {"roe": {"value": 0.2, "formula": "f"}},
        },
    ],
    ids=[
        "string",
        "int",
        "none",
        "empty-dict",
        "periods-not-list",
        "period-missing-fields",
        "screen-row-missing-fields",
        "screen-metrics-missing-keys",
        "metrics-item-missing-fields",
    ],
)
def test_export_excel_rejects_invalid_data_without_creating_files(tmp_path, bad_data):
    """不支持的 data 结构或缺字段时抛 ValueError，不留下任何文件。"""
    with pytest.raises(ValueError):
        export_excel(
            bad_data,
            "invalid.xlsx",
            output_dir=tmp_path,
        )

    assert list(tmp_path.iterdir()) == []


def test_export_excel_rejects_non_finite_and_non_scalar_values(tmp_path):
    """NaN / 列表 / 字典等不能安全写入 Excel 的值被拒绝。"""
    base_row = _sample_screen_rows()[0]

    for bad_value in (float("nan"), [1, 2], {"x": 1}):
        invalid_row = {
            **base_row,
            "metrics": {**base_row["metrics"], "roe": bad_value},
        }
        with pytest.raises(ValueError):
            export_excel(
                [invalid_row],
                "invalid_value.xlsx",
                output_dir=tmp_path,
            )

    assert list(tmp_path.iterdir()) == []


# ---------------------------------------------------------------------------
# IO 异常、原子写入与覆盖
# ---------------------------------------------------------------------------

def test_export_excel_wraps_directory_creation_error(tmp_path):
    """输出目录被同名文件占用时，目录创建错误包装成 RuntimeError。"""
    blocker = tmp_path / "blocked"
    blocker.write_text("not a directory", encoding="utf-8")

    with pytest.raises(RuntimeError, match="导出 Excel 失败"):
        export_excel(
            _sample_screen_rows(),
            "report.xlsx",
            output_dir=blocker,
        )

    assert blocker.is_file()


def test_export_excel_cleans_temp_file_when_replace_fails(tmp_path, monkeypatch):
    """原子替换失败时包装 RuntimeError，并清理临时文件。"""

    def fail_replace(source, destination):
        raise OSError("target file is locked")

    monkeypatch.setattr(export_module.os, "replace", fail_replace)

    with pytest.raises(RuntimeError, match="导出 Excel 失败"):
        export_excel(
            _sample_screen_rows(),
            "locked.xlsx",
            output_dir=tmp_path,
        )

    assert list(tmp_path.iterdir()) == []


def test_export_excel_overwrites_existing_file(tmp_path):
    """同名文件已存在时可以原子覆盖为最新内容。"""
    target = tmp_path / "same.xlsx"
    first_path = export_excel(
        _sample_screen_rows(),
        "same.xlsx",
        output_dir=tmp_path,
    )
    assert Path(first_path) == target.resolve()

    second_path = export_excel(
        [_sample_screen_rows()[0]],
        "same.xlsx",
        output_dir=tmp_path,
    )
    assert Path(second_path) == target.resolve()

    workbook = load_workbook(second_path)
    try:
        worksheet = workbook["股票筛选"]
        assert worksheet.max_row == 2
        assert worksheet["A2"].value == "601088"
    finally:
        workbook.close()


# ---------------------------------------------------------------------------
# 工具守卫审计
# ---------------------------------------------------------------------------

def test_export_excel_integrates_with_tool_guard_audit(caplog, tmp_path):
    """正常导出和非法参数都经过工具守卫并写入对应审计记录。"""
    caplog.clear()
    with caplog.at_level(logging.INFO, logger=TOOL_AUDIT_LOGGER_NAME):
        export_excel(
            _sample_screen_rows(),
            "audit.xlsx",
            output_dir=tmp_path,
        )
        with pytest.raises(ValueError):
            export_excel(
                _sample_screen_rows(),
                "audit.txt",
                output_dir=tmp_path,
            )

    records = _parse_audit_records(caplog)
    assert len(records) == 2
    assert records[0]["tool"] == "export_excel"
    assert records[0]["status"] == "ok"
    assert records[0]["timeout_seconds"] == 30.0
    assert records[0]["error_type"] is None
    assert records[1]["tool"] == "export_excel"
    assert records[1]["status"] == "invalid_arguments"
    assert records[1]["error_type"] == "ValueError"
