"""密钥与敏感信息扫描脚本。

用途
----
扫描项目工作区中的文本文件，检查是否存在疑似 API Key、私钥、JWT、Bearer
令牌或把密钥直接写在配置/代码中的情况，并检查 ``.env`` / ``.env.local``
是否被 Git 误跟踪。用于本地提交前自检和持续防泄漏测试。

扫描规则与边界
--------------
- 只扫描文本文件；跳过 ``.git``、虚拟环境、``data``、``result``、缓存等目录，
  以及二进制/大文件；
- ``.env`` / ``.env.local`` 是本地唯一合法的密钥存放位置，不扫描它们，
  但若在 Git 仓库中被 ``git ls-files`` 发现已跟踪会单独报出；
- ``.env.example`` 可以存在，但只允许空值或占位符，若出现真实密钥形态会被报出；
- 输出只显示脱敏预览（不输出完整密钥），退出码：0 无发现，1 有发现，2 参数或
  读取错误。

用法：
    python scripts/check_secrets.py
    python scripts/check_secrets.py --root d:\\Work\\ResearchLens
"""

from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]

# 扫描时跳过的目录名（相对任意层级）与文件后缀。
_SKIP_DIR_NAMES = frozenset(
    {
        ".git",
        ".venv",
        ".venv-agent",
        "venv",
        "data",
        "result",
        "__pycache__",
        ".pytest_cache",
        ".mypy_cache",
        ".ruff_cache",
        "node_modules",
        "reference",
        "ResearchLens-企业文档",
    }
)
_SKIP_SUFFIXES = frozenset(
    {
        ".pyc",
        ".pyo",
        ".png",
        ".jpg",
        ".jpeg",
        ".gif",
        ".ico",
        ".pdf",
        ".docx",
        ".xlsx",
        ".duckdb",
        ".parquet",
        ".jar",
        ".zip",
    }
)

# 单个待扫描文件的最大字节数；超大的说明/数据文件不扫描。
_MAX_SCAN_BYTES = 1_000_000

# 高置信度密钥模式；找到后输出脱敏预览。
SECRET_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "private_key",
        re.compile(
            r"-----BEGIN [A-Z ]*PRIVATE KEY-----.*?"
            r"-----END [A-Z ]*PRIVATE KEY-----",
            re.DOTALL,
        ),
    ),
    (
        "sk_key",
        re.compile(r"(?<![A-Za-z0-9])sk-[A-Za-z0-9_-]{16,}"),
    ),
    (
        "aws_access_key",
        re.compile(r"(?<![A-Z0-9])AKIA[0-9A-Z]{16}(?![A-Z0-9])"),
    ),
    (
        "github_token",
        re.compile(r"(?<![A-Za-z0-9])ghp_[A-Za-z0-9]{20,}"),
    ),
    (
        "jwt",
        re.compile(
            r"(?<![A-Za-z0-9_-])eyJ[A-Za-z0-9_-]{10,}"
            r"\.[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}"
        ),
    ),
    (
        "api_key_assignment",
        re.compile(
            r"(?i)(?:^|[^A-Za-z0-9_])"
            r"(?:LLM_API_KEY|EMBED_API_KEY|QDRANT_API_KEY|RERANK_API_KEY|"
            r"api[_-]?key|secret[_-]?key)\b"
            r"[ \t]*[=:][ \t]*[\"']?([A-Za-z0-9_\-/+=]{16,})[\"']?"
        ),
    ),
)


@dataclass(frozen=True)
class SecretFinding:
    """一条疑似密钥扫描结果。

    属性
    ----
    path:
        相对扫描根目录的文件路径。
    line:
        命中行号（从 1 开始）；Git 跟踪检查类发现为 0。
    kind:
        命中的规则名称。
    preview:
        脱敏后的预览文本，绝不包含完整密钥。
    """

    path: str
    line: int
    kind: str
    preview: str


def _masked_preview(secret: str) -> str:
    """生成脱敏预览，只保留少量前缀特征。"""
    if not secret:
        return "***"
    if secret.startswith("sk-"):
        return "sk-***"
    if secret.startswith("AKIA"):
        return "AKIA***"
    if secret.startswith("ghp_"):
        return "ghp_***"
    if secret.startswith("eyJ"):
        return "eyJ***"
    if secret.startswith("-----BEGIN"):
        return "-----BEGIN PRIVATE KEY-----***"
    return "***"


def scan_text(text: str, *, path: str = "") -> list[SecretFinding]:
    """扫描一段文本中的疑似密钥。

    参数
    ----
    text:
        待扫描文本。
    path:
        文件名（用于填充 ``SecretFinding.path``）。

    返回
    ----
    list[SecretFinding]
        按行号、规则名排序的发现列表；同一行同一规则只保留一条。
    """
    if not isinstance(text, str) or not text:
        return []
    findings: list[SecretFinding] = []
    seen: set[tuple[int, str]] = set()
    for kind, pattern in SECRET_PATTERNS:
        for match in pattern.finditer(text):
            line = text.count("\n", 0, match.start()) + 1
            # 同一行同一类型只报告一次，避免多个正则命中同一条密钥产生重复告警。
            dedupe_key = (line, kind)
            if dedupe_key in seen:
                continue
            seen.add(dedupe_key)
            secret = (
                match.group(1)
                if pattern.groups and match.group(1)
                else match.group(0)
            )
            if kind == "api_key_assignment" and re.fullmatch(
                r"[a-z_]+", secret
            ):
                # 代码里的变量引用（如 _resolve_api_key）不是密钥字面量。
                continue
            findings.append(
                SecretFinding(
                    path=path,
                    line=line,
                    kind=kind,
                    preview=_masked_preview(secret),
                )
            )
    findings.sort(key=lambda item: (item.line, item.kind))
    return findings


def _is_skipped_env_file(path: Path) -> bool:
    """跳过本地密钥文件 .env 系列，仅保留 .env.example 可扫描。"""
    name = path.name
    return name != ".env.example" and name.startswith(".env")


def _read_text(path: Path) -> str | None:
    """读取文本文件；二进制或读取失败时返回 None。"""
    try:
        data = path.read_bytes()
    except OSError:
        return None
    if len(data) > _MAX_SCAN_BYTES or b"\x00" in data[:4096]:
        return None
    return data.decode("utf-8", errors="ignore")


def iter_scan_files(root: Path) -> Iterator[Path]:
    """遍历扫描根目录下的候选文本文件。"""
    root = Path(root)
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(
            name
            for name in dirnames
            if name not in _SKIP_DIR_NAMES
            and not name.startswith(".venv")
        )
        for filename in sorted(filenames):
            path = Path(dirpath) / filename
            if _is_skipped_env_file(path):
                continue
            if path.suffix.lower() in _SKIP_SUFFIXES:
                continue
            try:
                if path.stat().st_size > _MAX_SCAN_BYTES:
                    continue
            except OSError:
                continue
            yield path


def _tracked_env_files(root: Path) -> list[str]:
    """在 Git 仓库内检查 .env / .env.* 是否被跟踪；非仓库返回空列表。"""
    try:
        result = subprocess.run(
            ["git", "-C", str(root), "ls-files", "--", ".env", ".env.local", ".env.*"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return []
    if result.returncode != 0:
        return []
    tracked: list[str] = []
    for line in result.stdout.splitlines():
        item = line.strip()
        if not item:
            continue
        name = Path(item).name
        if name != ".env.example" and name.startswith(".env"):
            tracked.append(item)
    return tracked


def scan_repository(root: Path | str = PROJECT_ROOT) -> list[SecretFinding]:
    """扫描整个项目目录并返回全部疑似密钥发现。

    参数
    ----
    root:
        项目根目录路径。

    返回
    ----
    list[SecretFinding]
        所有发现的列表；``path`` 为相对根目录的 POSIX 路径。
    """
    root_path = Path(root).resolve()
    if not root_path.is_dir():
        raise FileNotFoundError(f"扫描目录不存在：{root_path}")

    findings: list[SecretFinding] = []
    # 先扫描文本文件内容，再单独检查 .env 是否被 Git 跟踪（本地 .env 本身不扫描）。
    for path in iter_scan_files(root_path):
        text = _read_text(path)
        if text is None:
            continue
        relative = path.relative_to(root_path).as_posix()
        findings.extend(scan_text(text, path=relative))

    for tracked_env in _tracked_env_files(root_path):
        findings.append(
            SecretFinding(
                path=tracked_env.replace("\\", "/"),
                line=0,
                kind="tracked_env_file",
                preview="***",
            )
        )
    findings.sort(key=lambda item: (item.path, item.line, item.kind))
    return findings


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """解析命令行参数。"""
    parser = argparse.ArgumentParser(
        description="扫描项目中的疑似密钥与误跟踪的 .env 文件"
    )
    parser.add_argument(
        "--root",
        default=str(PROJECT_ROOT),
        help="扫描根目录，默认项目根目录",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    """执行扫描并返回：0 无发现，1 有发现，2 目录/读取错误。"""
    args = parse_args(argv)
    root = Path(args.root)
    if not root.is_dir():
        print(f"扫描失败：目录不存在：{root}", file=sys.stderr)
        return 2
    try:
        findings = scan_repository(root)
    except OSError as exc:
        print(f"扫描失败：{exc}", file=sys.stderr)
        return 2

    if not findings:
        print("密钥扫描通过：未发现疑似密钥。")
        return 0

    print(f"发现 {len(findings)} 处疑似密钥：")
    for item in findings:
        print(f"  {item.path}:{item.line}: [{item.kind}] {item.preview}")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
