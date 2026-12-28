"""端到端评测公共 IO 工具：版本化路径、路径展示、结果读取与 JSON 写出。

本模块集中维护 ``runner.py`` / ``judge.py`` / ``metrics.py`` 共用的文件交互逻辑，
避免各模块重复实现版本扫描、路径展示与独占写入：

- 路径常量：评测目录 ``EVAL_DIR``、结果目录 ``RESULTS_DIR``、项目根目录 ``PROJECT_ROOT``；
- 版本化文件：``e2e_results_v{N}.json`` / ``judge_results_v{N}.json`` / ``metrics_v{N}.json``；
- 读取校验：端到端结果、Judge 结果、指标文件的顶层结构与 id 唯一性检查；
- 写出：先序列化再独占创建 ``"x"``，拒绝覆盖已有结果。

本模块只做本地文件读写，不访问网络、LLM、数据库，也不依赖具体评测业务逻辑。
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any


EVAL_DIR = Path(__file__).resolve().parent
RESULTS_DIR = EVAL_DIR / "results"

# 项目根目录（app/eval/e2e/storage.py 向上 4 层为仓库根）。
PROJECT_ROOT = Path(__file__).resolve().parents[3]

# 版本化文件默认后缀。
RESULT_SUFFIX = ".json"

__all__ = [
    "EVAL_DIR",
    "PROJECT_ROOT",
    "RESULTS_DIR",
    "RESULT_SUFFIX",
    "display_path",
    "latest_versioned_path",
    "load_e2e_results",
    "load_judge_results",
    "load_metrics",
    "next_versioned_path",
    "versioned_paths",
    "write_versioned_json",
]


def display_path(path: Path) -> str:
    """把路径规范化为便于写入元数据的展示字符串。

    参数
    ----
    path:
        文件路径。

    返回
    ----
    str
        位于项目根目录内时返回 POSIX 风格相对路径（例如
        ``app/eval/e2e/gold_set.json``）；项目外路径返回原字符串。

    说明
    ----
    只用于结果元数据展示，不参与文件定位；判断是否匹配时应按实际路径解析。
    """
    resolved = Path(path).resolve()
    try:
        return resolved.relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        return str(path)


def versioned_paths(
    results_dir: Path,
    prefix: str,
    suffix: str = RESULT_SUFFIX,
) -> list[tuple[int, Path]]:
    """扫描结果目录下指定前缀的版本化 JSON 文件，按版本号升序返回。

    参数
    ----
    results_dir:
        结果文件所在目录；不存在时返回空列表。
    prefix:
        文件名前缀（含版本占位前的部分），例如 ``e2e_results_v``。
    suffix:
        文件后缀，默认 ``.json``。

    返回
    ----
    list[tuple[int, Path]]
        ``(版本号, 路径)`` 列表，按版本号升序；只匹配前缀后紧跟数字的面板。
    """
    results_path = Path(results_dir)
    if not results_path.exists():
        return []

    pattern = re.compile(
        rf"^{re.escape(prefix)}(\d+){re.escape(suffix)}$"
    )
    found: list[tuple[int, Path]] = []
    for existing_path in results_path.glob(f"{prefix}*{suffix}"):
        match = pattern.match(existing_path.name)
        if match:
            found.append((int(match.group(1)), existing_path))
    return sorted(found, key=lambda item: item[0])


def latest_versioned_path(
    results_dir: Path,
    prefix: str,
    suffix: str = RESULT_SUFFIX,
) -> Path | None:
    """返回指定前缀中版本号最大的文件路径；不存在时返回 None。"""
    versions = versioned_paths(results_dir, prefix, suffix)
    if not versions:
        return None
    return versions[-1][1]


def next_versioned_path(
    results_dir: Path,
    prefix: str,
    suffix: str = RESULT_SUFFIX,
) -> Path:
    """返回指定前缀的下一个版本化文件路径，不创建目录、不写文件。"""
    versions = versioned_paths(results_dir, prefix, suffix)
    max_version = versions[-1][0] if versions else 0
    return Path(results_dir) / f"{prefix}{max_version + 1}{suffix}"


def write_versioned_json(
    payload: dict[str, Any],
    *,
    prefix: str,
    label: str,
    path: Path | None = None,
    results_dir: Path | None = None,
    suffix: str = RESULT_SUFFIX,
) -> Path:
    """把字典写出为新的版本化 UTF-8 JSON 文件，不覆盖已有文件。

    参数
    ----
    payload:
        待写出的字典；必须可被 JSON 序列化。
    prefix:
        自动生成版本文件时的前缀，例如 ``e2e_results_v``。
    label:
        错误文案中的文件类别名称，例如 ``结果文件`` / ``Judge 结果文件``。
    path:
        可选显式输出路径；显式路径已存在时拒绝覆盖。
    results_dir:
        自动生成版本文件时使用的目录；为 None 时使用模块默认
        ``RESULTS_DIR``。
    suffix:
        自动生成版本文件时的后缀，默认 ``.json``。

    返回
    ----
    Path
        实际写入的文件路径。

    异常
    ----
    ValueError
        payload 不是字典时抛出。
    FileExistsError
        目标文件已存在（含并发创建场景）时抛出。
    OSError
        目录创建或文件写入失败时抛出。

    说明
    ----
    - 先序列化 JSON 再打开文件，避免序列化失败留下空文件；
    - 使用独占创建模式 ``"x"``，保证不会覆盖历史版本；
    - 中文使用 ``ensure_ascii=False`` 保留原文，并统一以换行结尾。
    """
    if not isinstance(payload, dict):
        raise ValueError(f"{label}必须是字典")

    base_dir = RESULTS_DIR if results_dir is None else Path(results_dir)
    if path is None:
        result_path = next_versioned_path(base_dir, prefix, suffix)
    else:
        result_path = Path(path)
        if result_path.exists():
            raise FileExistsError(f"{label}已存在，拒绝覆盖：{result_path}")

    # 先完成 JSON 序列化，再创建目录与文件，避免序列化失败留下空文件。
    serialized = json.dumps(payload, ensure_ascii=False, indent=2) + "\n"
    result_path.parent.mkdir(parents=True, exist_ok=True)

    try:
        # 使用独占创建模式 x，即使并发运行也不会覆盖历史版本。
        with result_path.open("x", encoding="utf-8") as handle:
            handle.write(serialized)
    except FileExistsError as exc:
        raise FileExistsError(
            f"{label}已存在，拒绝覆盖：{result_path}"
        ) from exc

    return result_path


def load_e2e_results(path: Path) -> dict[str, Any]:
    """读取并做最小校验后返回一次端到端评测结果文件内容。

    参数
    ----
    path:
        ``e2e_results_v{N}.json`` 路径。

    返回
    ----
    dict[str, Any]
        顶层结果字典，包含 ``results`` 列表等字段。

    异常
    ----
    OSError
        文件不存在或读取失败时透传。
    ValueError
        JSON 顶层不是对象、``results`` 不是列表、结果条目不是对象、
        缺少非空字符串 ``id`` 或 ``id`` 重复时抛出。

    说明
    ----
    只校验配对所需的最小结构；待评答案、引用等字段在使用处按缺失或非法值
    做安全跳过处理。
    """
    resolved_path = Path(path)
    data = json.loads(resolved_path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"端到端结果顶层必须是对象：{resolved_path}")

    results = data.get("results")
    if not isinstance(results, list):
        raise ValueError(f"端到端结果 results 必须是列表：{resolved_path}")

    seen_ids: set[str] = set()
    for index, item in enumerate(results, start=1):
        if not isinstance(item, dict):
            raise ValueError(
                f"端到端结果第 {index} 条必须是对象：{resolved_path}"
            )
        case_id = item.get("id")
        if not isinstance(case_id, str) or not case_id.strip():
            raise ValueError(
                f"端到端结果第 {index} 条缺少非空字符串 id：{resolved_path}"
            )
        if case_id in seen_ids:
            raise ValueError(f"端到端结果 id 重复：{case_id}")
        seen_ids.add(case_id)

    return data


def load_judge_results(path: Path) -> dict[str, Any]:
    """读取并做最小校验后返回 Judge 结果文件内容。

    参数
    ----
    path:
        ``judge_results_v{N}.json`` 路径。

    返回
    ----
    dict[str, Any]
        顶层 Judge 结果字典，包含 ``records`` 列表。

    异常
    ----
    OSError
        文件不存在或读取失败时透传。
    ValueError
        顶层不是对象、``records`` 不是列表、条目不是对象、缺少非空字符串
        ``id`` 或 ``id`` 重复时抛出。
    """
    resolved_path = Path(path)
    data = json.loads(resolved_path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Judge 结果顶层必须是对象：{resolved_path}")

    records = data.get("records")
    if not isinstance(records, list):
        raise ValueError(f"Judge 结果 records 必须是列表：{resolved_path}")

    seen_ids: set[str] = set()
    for index, item in enumerate(records, start=1):
        if not isinstance(item, dict):
            raise ValueError(
                f"Judge 结果第 {index} 条必须是对象：{resolved_path}"
            )
        case_id = item.get("id")
        if not isinstance(case_id, str) or not case_id.strip():
            raise ValueError(
                f"Judge 结果第 {index} 条缺少非空字符串 id：{resolved_path}"
            )
        if case_id in seen_ids:
            raise ValueError(f"Judge 结果 id 重复：{case_id}")
        seen_ids.add(case_id)

    return data


def load_metrics(path: Path) -> dict[str, Any]:
    """读取基线条目使用的指标文件。

    参数
    ----
    path:
        已有 ``metrics_v{N}.json`` 路径。

    返回
    ----
    dict[str, Any]
        顶层指标文件内容，必须包含 ``metrics`` 字典。

    异常
    ----
    OSError
        文件不存在或读取失败时透传。
    ValueError
        JSON 顶层不是对象，或缺少 ``metrics`` 字典时抛出。
    """
    resolved_path = Path(path)
    data = json.loads(resolved_path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"指标文件顶层必须是对象：{resolved_path}")
    if not isinstance(data.get("metrics"), dict):
        raise ValueError(f"指标文件缺少 metrics 字段：{resolved_path}")
    return data
