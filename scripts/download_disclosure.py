"""下载单份公告 PDF，并写入同名 JSON 元数据。

用法：
    python scripts/download_disclosure.py \
        --url "http://static.cninfo.com.cn/finalpage/2026-03-31/1225064293.PDF" \
        --code 601088 \
        --title "中国神华2025年度报告" \
        --publish-date 2026-03-31 \
        --doc-id 1225064293

说明：
    - URL 由调用方显式传入，脚本不内置具体公告地址；
    - 默认写入 data/pdfs/，文件名和校验规则见 app/data/disclosures.py；
    - 已存在且校验通过时跳过下载，--force 可强制重新下载；
    - PDF 与同名 JSON sidecar 都受 .gitignore 保护，不进入 git。
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

# 允许直接运行 "python scripts/download_disclosure.py" 时，
# 能从项目根目录导入 app 包。
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")

from app.data.disclosures import PDF_DIR, download_annual_report_pdf


def parse_args() -> argparse.Namespace:
    """解析命令行参数。

    --url          : PDF 完整 URL，必填
    --code         : 6 位股票代码，必填
    --title        : 公告标题，必填
    --publish-date : 公告日期 YYYY-MM-DD，必填
    --doc-id       : 巨潮公告 ID，必填
    --output-dir   : PDF 输出目录，默认 data/pdfs
    --force        : 已存在也重新下载
    --company-name : 可选，公司简称，写入 sidecar 元数据
    --report-year  : 可选，年报所属年度，写入 sidecar 元数据
    """
    parser = argparse.ArgumentParser(description="下载单份公告 PDF 并写入元数据")
    parser.add_argument("--url", required=True, help="PDF 完整 URL")
    parser.add_argument("--code", required=True, help="6 位股票代码，如 601088")
    parser.add_argument("--title", required=True, help="公告标题")
    parser.add_argument(
        "--publish-date",
        required=True,
        help="公告日期，格式 YYYY-MM-DD",
    )
    parser.add_argument("--doc-id", required=True, help="巨潮公告 ID")
    parser.add_argument(
        "--output-dir",
        default=str(PDF_DIR),
        help=f"PDF 输出目录，默认 {PDF_DIR}",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="已存在且校验通过时也重新下载",
    )
    parser.add_argument(
        "--company-name",
        default="",
        help="可选，公司简称，写入 sidecar 元数据",
    )
    parser.add_argument(
        "--report-year",
        type=int,
        default=None,
        help="可选，年报所属年度，例如 2025",
    )
    return parser.parse_args()


def main() -> int:
    """执行下载并打印元数据。

    返回：
        0：下载成功或命中跳过；
        1：参数、下载、校验或文件操作失败。
    """
    args = parse_args()

    try:
        metadata = download_annual_report_pdf(
            pdf_url=args.url,
            code=args.code,
            title=args.title,
            publish_date=args.publish_date,
            doc_id=args.doc_id,
            output_dir=Path(args.output_dir),
            force=args.force,
            company_name=args.company_name,
            report_year=args.report_year,
        )
    except (ValueError, RuntimeError, OSError) as exc:
        print(f"下载失败：{exc}")
        return 1

    print(json.dumps(metadata, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
