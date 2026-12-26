"""密钥扫描工具测试。

全部离线执行：用运行时拼接的假密钥验证扫描模式、脱敏预览、CLI 退出码与
当前仓库无密钥泄漏。测试源码本身不包含完整密钥字面量，避免被守护测试
误报。
"""

from __future__ import annotations

from pathlib import Path

from scripts.check_secrets import main, scan_repository, scan_text


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _fake_sk() -> str:
    """运行时拼接假 sk 密钥，避免扫描器命中测试源码本身。"""
    return "sk-" + "A1b2C3d4E5f6G7h8I9j0K1l2"


def _fake_jwt() -> str:
    return (
        "eyJhbGciOiJIUzI1NiJ9."
        + "eyJzdWIiOiIxMjM0NTY3ODkwIn0."
        + "SflKxwRJSMeKKF2QT4fwpMeJf36POk6yJV_adQssw5c"
    )


def test_scan_text_detects_common_secret_patterns_with_masked_preview():
    """扫描能检出 sk 密钥、私钥、AWS/GitHub token、JWT 与配置赋值，并脱敏预览。"""
    fake_sk = _fake_sk()
    fake_jwt = _fake_jwt()
    fed_aws = "AKIA" + "0123456789ABCDEF"
    github = "ghp_" + "a1b2c3d4e5f6g7h8i9j0k1l2m3n4o5p6q7r8"
    pem = (
        "-----BEGIN " + "RSA PRIVATE KEY-----\n"
        + "FAKEBODYFAKEBODYFAKEBODY\n"
        + "-----END " + "RSA PRIVATE KEY-----"
    )
    text = "\n".join(
        [
            f"LLM_API_KEY={fake_sk}",
            pem,
            f"aws={fed_aws}",
            f"github={github}",
            f"jwt={fake_jwt}",
        ]
    )

    findings = scan_text(text, path="demo.env")

    kinds = {item.kind for item in findings}
    assert {
        "private_key",
        "sk_key",
        "aws_access_key",
        "github_token",
        "jwt",
        "api_key_assignment",
    } <= kinds
    for item in findings:
        assert item.path == "demo.env"
        assert item.line >= 1
        assert fake_sk not in item.preview
        assert fake_jwt not in item.preview
        assert fed_aws not in item.preview
        assert "FAKEBODY" not in item.preview


def test_scan_text_ignores_clean_code_and_placeholder_examples():
    """空配置、变量引用和正常说明文本不误报。"""
    text = "\n".join(
        [
            "LLM_API_KEY=",
            "EMBED_API_KEY=",
            "QDRANT_API_KEY=",
            "RERANK_API_KEY=",
            "api_key = _resolve_api_key()",
            "payload = {'api_key': api_key, 'token': token}",
            "文档说明：密钥只放在 .env，不在代码中写 sk- 前缀密钥。",
        ]
    )

    assert scan_text(text, path="clean.py") == []


def test_scan_repository_skips_local_env_and_reports_leaks(tmp_path):
    """.env 是合法密钥位置不扫描；其他文件泄漏可被扫描到。"""
    (tmp_path / ".env").write_text(
        "LLM_API_KEY=" + _fake_sk() + "\n",
        encoding="utf-8",
    )
    (tmp_path / "app.py").write_text("print('clean')\n", encoding="utf-8")
    assert scan_repository(tmp_path) == []

    (tmp_path / "leak.py").write_text(
        f'API_KEY = "{_fake_sk()}"\n',
        encoding="utf-8",
    )
    findings = scan_repository(tmp_path)
    assert {item.path for item in findings} == {"leak.py"}
    assert all(item.line == 1 for item in findings)
    assert "sk_key" in {item.kind for item in findings}


def test_cli_exit_codes_and_masked_output(tmp_path, capsys):
    """CLI：干净返回 0，有疑似密钥返回 1 且不回显完整密钥，缺目录返回 2。"""
    (tmp_path / "clean.py").write_text("print('ok')\n", encoding="utf-8")

    assert main(["--root", str(tmp_path)]) == 0
    assert "密钥扫描通过" in capsys.readouterr().out

    leak_file = tmp_path / "leak.py"
    leak_file.write_text(f"token = '{_fake_sk()}'\n", encoding="utf-8")
    assert main(["--root", str(tmp_path)]) == 1
    output = capsys.readouterr().out
    assert "leak.py:1" in output
    assert "***" in output
    assert _fake_sk() not in output

    assert main(["--root", str(tmp_path / "missing")]) == 2


def test_current_repository_has_no_detected_secrets():
    """当前项目工作区扫描应无任何疑似密钥。"""
    assert scan_repository(PROJECT_ROOT) == []
