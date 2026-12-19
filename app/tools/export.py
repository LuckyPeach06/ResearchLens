"""Excel 导出工具。

本模块把工具层返回的结构化结果转换成可直接用 Excel 打开的 ``.xlsx``
文件，供分析师下载查看或作为投研底稿。支持的输入结构：

1. ``screen_stocks`` 返回的 ``list[dict]``，写入「股票筛选」Sheet；
2. ``get_financials`` 返回的 ``dict``（含 ``periods``），写入「财务数据」Sheet；
3. ``calc_metrics`` 返回的 ``dict``（含 ``period`` 和 ``metrics``），写入
   「财务指标」Sheet。

设计约束
--------
1. **输入校验在写文件之前完成**：文件名、数据结构和单元格值全部校验通过后
   才创建输出目录与文件，非法输入不会留下空目录或半成品；
2. **文件名只允许纯文件名**：拒绝路径分隔符、``..`` 和 Windows 非法字符，
   避免调用方通过文件名把文件写到输出目录之外；
3. **原子写入**：先在同目录写临时文件，保存成功后再用 ``os.replace``
   替换目标文件；失败时清理临时文件，不留下损坏的 ``.xlsx``；
4. **保留原始数值**：百分比、金额等显示格式只改变 Excel 单元格的展示方式，
   单元格实际值仍是工具层返回的原始数值；``None`` 保持空单元格，不补 0；
5. **统一守卫**：函数套用 ``tool_guard``，复用参数绑定校验、异常归一和
   审计日志能力。导出属于写文件工具，Python 线程超时无法强杀后台线程，
   原子写入降低了超时或失败时出现损坏文件的概率。
"""

from __future__ import annotations

import math
import os
import tempfile
import unicodedata
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter
from openpyxl.worksheet.worksheet import Worksheet

from app.common.validation import validate_non_empty_str
from app.tools.guard import tool_guard
from app.tools.metrics import SUPPORTED_METRICS


# 项目根目录：用于计算默认导出目录。
PROJECT_ROOT = Path(__file__).resolve().parents[2]

# 默认导出目录。result/ 已在 .gitignore 中忽略，避免导出文件被提交。
DEFAULT_EXPORT_DIR = PROJECT_ROOT / "result"

# Excel 列宽上限（字符宽度），防止长文本列把表格撑得过宽。
MAX_COLUMN_WIDTH = 50

# 导出工具的超时上限（秒）。xlsx 写入通常很快，这里给较大余量。
_EXPORT_TIMEOUT_SECONDS = 30.0

# 指标名 -> Excel 展示列名。键顺序与 app.tools.metrics.SUPPORTED_METRICS 一致。
_METRIC_LABELS = {
    "roe": "ROE",
    "gross_margin": "毛利率",
    "revenue_yoy": "营收同比",
    "profit_yoy": "净利润同比",
    "pe": "PE",
    "pb": "PB",
}

# 筛选结果 Sheet 的列名：基础信息 + 六项指标平铺为列。
_SCREEN_HEADERS = (
    "股票代码",
    "公司名称",
    "行业",
    "报告期",
    *tuple(_METRIC_LABELS[name] for name in SUPPORTED_METRICS),
)

# 各指标在筛选结果 Sheet 中的 1 基列号。
_SCREEN_METRIC_COLUMN = {
    name: 5 + index for index, name in enumerate(SUPPORTED_METRICS)
}

# 百分比类指标列：底层数据是小数（0.35 表示 35%），仅设置显示格式为百分比。
_SCREEN_RATIO_METRICS = ("roe", "gross_margin", "revenue_yoy", "profit_yoy")

# 筛选结果 Sheet 的列显示格式。
_SCREEN_NUMBER_FORMATS = {
    **{
        _SCREEN_METRIC_COLUMN[name]: "0.00%"
        for name in _SCREEN_RATIO_METRICS
    },
    **{
        _SCREEN_METRIC_COLUMN[name]: "0.00"
        for name in ("pe", "pb")
    },
}

# get_financials 每期数据必须包含的字段，顺序与导出列一致。
_FINANCIAL_PERIOD_FIELDS = (
    "period",
    "revenue",
    "net_profit",
    "total_assets",
    "total_liabilities",
    "equity",
    "minority_interest",
    "operating_cash_flow",
    "gross_profit",
    "total_shares",
    "income_missing",
    "balance_missing",
)

# 财务数据 Sheet 的列名。
_FINANCIAL_HEADERS = (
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
)

# 财务数据 Sheet 的列显示格式：金额列千分位两位小数，股数列千分位整数。
_FINANCIAL_NUMBER_FORMATS = {
    4: "#,##0.00",
    5: "#,##0.00",
    6: "#,##0.00",
    7: "#,##0.00",
    8: "#,##0.00",
    9: "#,##0.00",
    10: "#,##0.00",
    11: "#,##0.00",
    12: "#,##0",
}

# calc_metrics 导出 Sheet 的列名。
_METRICS_HEADERS = (
    "股票代码",
    "公司名称",
    "报告期",
    "指标",
    "指标值",
    "计算公式",
    "原因",
)

__all__ = [
    "DEFAULT_EXPORT_DIR",
    "MAX_COLUMN_WIDTH",
    "export_excel",
]


@dataclass(frozen=True)
class _SheetSpec:
    """描述一个待写入工作簿的 Sheet。

    属性
    ----
    sheet_title:
        Excel 工作表名称。
    headers:
        第一行表头，顺序即列顺序。
    rows:
        数据行，每行是与 ``headers`` 等长的元组。
    number_formats:
        ``{1 基列号: Excel 数字格式}``，仅影响显示格式，不改变单元格值。
    """

    sheet_title: str
    headers: tuple[str, ...]
    rows: list[tuple[Any, ...]]
    number_formats: dict[int, str]


def _validate_filename(filename: object) -> str:
    """校验并规范化导出文件名。

    参数
    ----
    filename:
        调用方传入的文件名，必须是非空字符串、只包含纯文件名，并且以
        ``.xlsx`` 结尾。

    返回
    ----
    str
        去掉首尾空白后的安全文件名。

    异常
    ----
    ValueError
        文件名为空、不是字符串、包含路径分隔符或 Windows 非法字符、
        或者不是 ``.xlsx`` 后缀时抛出。
    """
    normalized = validate_non_empty_str(filename, "filename").strip()

    # 拒绝 "." / ".."、任何路径分隔符以及带目录部分的写法，防止路径穿越。
    if (
        normalized in {".", ".."}
        or "/" in normalized
        or "\\" in normalized
        or Path(normalized).name != normalized
    ):
        raise ValueError("filename 必须是纯文件名，不能包含路径或目录部分")

    # 拒绝 Windows 文件名非法字符和控制字符：即使当前在 Linux 上也按
    # Windows 规则约束，避免导出文件在用户 Windows 机器上无法创建。
    if any(char in normalized for char in '<>:"|?*') or any(
        ord(char) < 32 for char in normalized
    ):
        raise ValueError("filename 包含不允许的文件名字符")

    # 只允许生成 .xlsx，避免调用方误以为可以导出 .xls/.csv 等其他格式。
    if normalized == ".xlsx" or not normalized.lower().endswith(".xlsx"):
        raise ValueError("filename 必须以 .xlsx 结尾")

    return normalized


def _resolve_output_dir(output_dir: str | Path | None) -> Path:
    """解析并校验导出目录。

    参数
    ----
    output_dir:
        导出目录；传 None 时使用项目默认的 ``result/`` 目录。

    返回
    ----
    Path
        规范化后的导出目录路径。

    异常
    ----
    ValueError
        ``output_dir`` 类型不是 str / Path，或传入空白字符串时抛出。
    """
    if output_dir is None:
        return DEFAULT_EXPORT_DIR
    if isinstance(output_dir, str):
        if not output_dir.strip():
            raise ValueError("output_dir 必须是非空字符串或 Path")
        return Path(output_dir)
    if isinstance(output_dir, Path):
        return output_dir
    raise ValueError("output_dir 必须是非空字符串或 Path")


def _validate_cell_value(value: Any, *, context: str) -> Any:
    """校验单个单元格值是否可安全写入 Excel。

    参数
    ----
    value:
        待写入的单元格值。
    context:
        出错时用于定位字段的说明，例如“第 1 条筛选结果的 metrics.roe”。

    返回
    ----
    Any
        原样返回允许写入的标量值：str / int / float / bool / None。

    异常
    ----
    ValueError
        值为 dict / list 等非标量，或浮点数是 NaN / Infinity 时抛出。
        Excel 单元格不支持这些值，提前拒绝比写入后打开报错更清晰。
    """
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"{context} 必须是有限数值，实际为：{value!r}")
        return value
    raise ValueError(
        f"{context} 必须是标量值（str/int/float/bool/None），"
        f"实际类型为：{type(value).__name__}"
    )


def _require_fields(
    mapping: Mapping[str, Any],
    fields: tuple[str, ...],
    *,
    context: str,
) -> None:
    """检查字典中是否包含全部必需字段。

    参数
    ----
    mapping:
        待检查的字典或映射对象。
    fields:
        必需字段名元组。
    context:
        出错时用于定位数据项的说明。

    异常
    ----
    ValueError
        存在缺失字段时抛出，错误信息列出所有缺失字段。
    """
    missing = [field for field in fields if field not in mapping]
    if missing:
        raise ValueError(f"{context} 缺少字段：{'、'.join(missing)}")


def _build_screen_sheet(rows: list[Any]) -> _SheetSpec:
    """把 screen_stocks 结果转换为「股票筛选」Sheet 描述。

    参数
    ----
    rows:
        ``screen_stocks`` 返回的列表；允许为空列表（导出仅表头）。
        每项应为包含 code / company_name / industry / period / metrics
        的字典。

    返回
    ----
    _SheetSpec
        表头、数据行与列显示格式。

    异常
    ----
    ValueError
        某条结果不是字典、缺少必需字段、metrics 不是字典或指标值
        不是可写入的标量时抛出。
    """
    result_rows: list[tuple[Any, ...]] = []
    required_fields = ("code", "company_name", "industry", "period", "metrics")

    for index, item in enumerate(rows, start=1):
        context = f"第 {index} 条筛选结果"
        if not isinstance(item, Mapping):
            raise ValueError(f"{context} 必须是字典")
        _require_fields(item, required_fields, context=context)

        metrics = item["metrics"]
        if not isinstance(metrics, Mapping):
            raise ValueError(f"{context}的 metrics 必须是字典")
        _require_fields(metrics, SUPPORTED_METRICS, context=f"{context}的 metrics")

        row: list[Any] = [
            _validate_cell_value(item["code"], context=f"{context}的 code"),
            _validate_cell_value(
                item["company_name"],
                context=f"{context}的 company_name",
            ),
            _validate_cell_value(
                item["industry"],
                context=f"{context}的 industry",
            ),
            _validate_cell_value(item["period"], context=f"{context}的 period"),
        ]
        for metric_name in SUPPORTED_METRICS:
            row.append(
                _validate_cell_value(
                    metrics[metric_name],
                    context=f"{context}的 metrics.{metric_name}",
                )
            )
        result_rows.append(tuple(row))

    return _SheetSpec(
        sheet_title="股票筛选",
        headers=_SCREEN_HEADERS,
        rows=result_rows,
        number_formats=dict(_SCREEN_NUMBER_FORMATS),
    )


def _build_financials_sheet(data: Mapping[str, Any]) -> _SheetSpec:
    """把 get_financials 结果转换为「财务数据」Sheet 描述。

    参数
    ----
    data:
        ``get_financials`` 返回的字典，包含 code、company_name 和
        periods 列表；periods 允许为空列表（导出仅表头）。

    返回
    ----
    _SheetSpec
        表头、数据行与列显示格式。

    异常
    ----
    ValueError
        缺少顶层字段、periods 不是列表、某期不是字典、缺少字段或
        单元格值不合法时抛出。
    """
    _require_fields(data, ("code", "company_name", "periods"), context="get_financials 结果")

    periods = data["periods"]
    if not isinstance(periods, list):
        raise ValueError("get_financials 结果的 periods 必须是列表")

    code = _validate_cell_value(data["code"], context="get_financials 结果的 code")
    company_name = _validate_cell_value(
        data["company_name"],
        context="get_financials 结果的 company_name",
    )

    result_rows: list[tuple[Any, ...]] = []
    for index, item in enumerate(periods, start=1):
        context = f"第 {index} 条财务数据"
        if not isinstance(item, Mapping):
            raise ValueError(f"{context} 必须是字典")
        _require_fields(item, _FINANCIAL_PERIOD_FIELDS, context=context)

        row: list[Any] = [code, company_name]
        for field in _FINANCIAL_PERIOD_FIELDS:
            row.append(
                _validate_cell_value(
                    item[field],
                    context=f"{context}的 {field}",
                )
            )
        result_rows.append(tuple(row))

    return _SheetSpec(
        sheet_title="财务数据",
        headers=_FINANCIAL_HEADERS,
        rows=result_rows,
        number_formats=dict(_FINANCIAL_NUMBER_FORMATS),
    )


def _build_metrics_sheet(data: Mapping[str, Any]) -> _SheetSpec:
    """把 calc_metrics 结果转换为「财务指标」Sheet 描述。

    参数
    ----
    data:
        ``calc_metrics`` 返回的字典，包含 code、company_name、period
        和 metrics 映射。每个指标项需要包含 value / formula / reason；
        其余字段（如 inputs）不导出到主表。

    返回
    ----
    _SheetSpec
        表头、数据行；该 Sheet 指标值混合比率和倍数，不统一设置数字格式。

    异常
    ----
    ValueError
        缺少顶层字段、metrics 不是字典、指标项不是字典或缺少字段、
        单元格值不合法时抛出。
    """
    _require_fields(
        data,
        ("code", "company_name", "period", "metrics"),
        context="calc_metrics 结果",
    )
    metrics = data["metrics"]
    if not isinstance(metrics, Mapping):
        raise ValueError("calc_metrics 结果的 metrics 必须是字典")

    code = _validate_cell_value(data["code"], context="calc_metrics 结果的 code")
    company_name = _validate_cell_value(
        data["company_name"],
        context="calc_metrics 结果的 company_name",
    )
    period = _validate_cell_value(data["period"], context="calc_metrics 结果的 period")

    result_rows: list[tuple[Any, ...]] = []
    for metric_name, detail in metrics.items():
        context = f"指标 {metric_name}"
        if not isinstance(detail, Mapping):
            raise ValueError(f"{context} 必须是字典")
        _require_fields(detail, ("value", "formula", "reason"), context=context)

        metric_label = _METRIC_LABELS.get(str(metric_name), str(metric_name))
        result_rows.append(
            (
                code,
                company_name,
                period,
                metric_label,
                _validate_cell_value(
                    detail["value"],
                    context=f"{context}的 value",
                ),
                _validate_cell_value(
                    detail["formula"],
                    context=f"{context}的 formula",
                ),
                _validate_cell_value(
                    detail["reason"],
                    context=f"{context}的 reason",
                ),
            )
        )

    return _SheetSpec(
        sheet_title="财务指标",
        headers=_METRICS_HEADERS,
        rows=result_rows,
        number_formats={},
    )


def _build_export_sheet(data: object) -> _SheetSpec:
    """根据返回数据结构选择导出 Sheet 并完成数据校验。

    参数
    ----
    data:
        ``screen_stocks`` 的 list 结果，或 ``get_financials`` /
        ``calc_metrics`` 的 dict 结果。

    返回
    ----
    _SheetSpec
        对应类型的工作表描述。

    异常
    ----
    ValueError
        data 不属于支持的三种结构，或结构内部字段不合法时抛出。
    """
    if isinstance(data, list):
        return _build_screen_sheet(data)
    if isinstance(data, Mapping):
        if "periods" in data:
            return _build_financials_sheet(data)
        if "period" in data and "metrics" in data:
            return _build_metrics_sheet(data)
    raise ValueError(
        "data 必须是 screen_stocks 的 list 结果，或 get_financials / "
        "calc_metrics 的 dict 结果"
    )


def _display_width(value: Any) -> int:
    """估算单元格内容在 Excel 中的显示宽度。

    参数
    ----
    value:
        单元格值，None 视为宽度 0。

    返回
    ----
    int
        估算的字符宽度：中文等全角字符按 2 计，其他字符按 1 计。
    """
    if value is None:
        return 0
    return sum(
        2 if unicodedata.east_asian_width(char) in ("W", "F") else 1
        for char in str(value)
    )


def _style_worksheet(worksheet: Worksheet, spec: _SheetSpec) -> None:
    """设置表头样式、冻结首行、筛选、数字格式与列宽。

    参数
    ----
    worksheet:
        openpyxl 工作表对象。
    spec:
        导出 Sheet 描述，提供列显示格式。

    返回
    ----
    None
    """
    header_fill = PatternFill(
        fill_type="solid",
        start_color="DDEBF7",
        end_color="DDEBF7",
    )
    for cell in worksheet[1]:
        cell.font = Font(bold=True)
        cell.fill = header_fill
        cell.alignment = Alignment(horizontal="center", vertical="center")

    # 冻结表头，滚动数据时列名始终可见；自动筛选方便按条件查看。
    worksheet.freeze_panes = "A2"
    worksheet.auto_filter.ref = worksheet.dimensions

    # 数字格式只影响显示，不改变单元格中保存的原始数值。
    for column_index, number_format in spec.number_formats.items():
        for row_index in range(2, worksheet.max_row + 1):
            worksheet.cell(
                row=row_index,
                column=column_index,
            ).number_format = number_format

    # 根据表头和内容估算列宽，限制最大宽度，避免公告文本等撑破表格。
    for column_cells in worksheet.columns:
        column_letter = get_column_letter(column_cells[0].column)
        width = max(
            (_display_width(cell.value) for cell in column_cells),
            default=0,
        )
        worksheet.column_dimensions[column_letter].width = min(
            max(width + 2, 10),
            MAX_COLUMN_WIDTH,
        )


def _save_workbook_atomic(workbook: Workbook, target_path: Path) -> None:
    """把工作簿原子保存到目标路径。

    参数
    ----
    workbook:
        已经填充好数据的 openpyxl Workbook。
    target_path:
        最终目标文件路径。

    异常
    ----
    RuntimeError
        临时文件创建、工作簿保存或 ``os.replace`` 失败时抛出。

    说明
    ----
    1. 先在同一目录创建临时 ``.xlsx`` 文件，保证与目标文件处于同一文件系统；
    2. 保存成功后用 ``os.replace`` 原子替换目标文件，避免出现半截文件；
    3. 任何失败路径都会尝试删除临时文件，不污染导出目录。
    """
    temp_path: Path | None = None
    try:
        fd, temp_name = tempfile.mkstemp(
            prefix=f".{target_path.stem}.",
            suffix=".xlsx",
            dir=str(target_path.parent),
        )
        temp_path = Path(temp_name)
        os.close(fd)
        workbook.save(str(temp_path))
        os.replace(temp_path, target_path)
    except Exception as exc:
        raise RuntimeError(
            f"导出 Excel 失败（filename={target_path.name}）："
            f"{type(exc).__name__}: {exc}"
        ) from exc
    finally:
        if temp_path is not None and temp_path.exists():
            try:
                temp_path.unlink()
            except OSError:
                # 清理临时文件失败不覆盖原始导出异常，也不影响主流程。
                pass


# 统一工具守卫：参数绑定校验、30 秒超时兜底、异常归一和调用审计。
@tool_guard(timeout_seconds=_EXPORT_TIMEOUT_SECONDS)
def export_excel(
    data: list[dict] | dict,
    filename: str,
    *,
    output_dir: str | Path | None = None,
) -> str:
    """把筛选、财务原始科目或指标计算结果导出为 Excel 文件。

    参数
    ----
    data:
        支持三种返回值结构：
        - ``screen_stocks`` 返回的 ``list[dict]``；
        - ``get_financials`` 返回的 ``dict``（包含 ``periods``）；
        - ``calc_metrics`` 返回的 ``dict``（包含 ``period`` 和 ``metrics``）。
    filename:
        输出文件名，必须是纯文件名并以 ``.xlsx`` 结尾，例如
        ``"screen_stocks_20261219.xlsx"``；不能包含路径分隔符。
    output_dir:
        可选输出目录；传 None 时保存到项目根目录的 ``result/``。
        测试或显式指定目录时可传入，对外 MCP 适配层不应暴露该参数。

    返回
    ----
    str
        导出文件的绝对路径字符串。

    异常
    ----
    ValueError
        ``data``、``filename`` 或 ``output_dir`` 不合法。
    RuntimeError
        创建导出目录、保存工作簿或替换目标文件失败。

    说明
    ----
    - 文件格式为 Office Open XML（``.xlsx``），由 openpyxl 读写；
    - 表头为中文列名，冻结首行并开启自动筛选；
    - 筛选结果的比率列显示为百分比、金额列显示千分位，但底层数值不四舍五入；
    - ``None`` 保持空单元格，不补 0；
    - 空筛选列表或空 ``periods`` 会生成只有表头的合法工作簿。
    """
    # 1. 先完成全部校验，非法输入不创建目录或文件。
    normalized_filename = _validate_filename(filename)
    base_dir = _resolve_output_dir(output_dir)
    sheet_spec = _build_export_sheet(data)
    target_path = base_dir / normalized_filename

    # 2. 创建输出目录；权限不足、路径被文件占用等 IO 错误统一包装。
    try:
        base_dir.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise RuntimeError(
            f"导出 Excel 失败（filename={normalized_filename}）："
            f"{type(exc).__name__}: {exc}"
        ) from exc

    # 3. 生成工作簿并原子保存。
    workbook = Workbook()
    try:
        worksheet = workbook.active
        worksheet.title = sheet_spec.sheet_title
        worksheet.append(list(sheet_spec.headers))
        for row in sheet_spec.rows:
            worksheet.append(list(row))
        _style_worksheet(worksheet, sheet_spec)
        _save_workbook_atomic(workbook, target_path)
    finally:
        workbook.close()

    return str(target_path.resolve())
