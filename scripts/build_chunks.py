"""批量下载年报并导出 chunk JSONL。

用法：
    python scripts/build_chunks.py
    python scripts/build_chunks.py --codes 601088 600519 --year 2025

默认处理 5 家公司：
    601088 中国神华（煤炭）
    600519 贵州茅台（食品饮料）
    300750 宁德时代（电力设备）
    600900 长江电力（公用事业）
    688981 中芯国际（电子）

流程：
    查询年报公告 -> 下载 PDF（已有则跳过） -> 抽取页面文本
      -> 结构切块 -> 拼 Chunk Header -> 写 data/chunks/*.jsonl

失败隔离：
    单家公司失败不会中断其他公司；
    失败信息写入 data/chunks/failures.json，包含代码、阶段和错误；
    重跑时已有 PDF 会跳过，失败公司会重新尝试。
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

# 允许直接运行 "python scripts/build_chunks.py" 时，
# 能从项目根目录导入 app 包。
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")

from app.data.annual_reports import find_annual_report
from app.data.disclosures import (
    PDF_DIR,
    build_pdf_filename,
    download_annual_report_pdf,
)
from app.rag.chunk_store import (
    CHUNKS_DIR,
    add_index_text,
    write_chunks_jsonl,
)
from app.rag.chunker import build_chunks
from app.rag.pdf_parser import extract_pages

# 默认批量范围：覆盖煤炭、食品饮料、电力设备、公用事业、电子五个板块。
DEFAULT_CODES = (
    "601088",
    "600519",
    "300750",
    "600900",
    "688981",
)

# 失败清单文件名；写在 chunk 输出目录下，data/ 不进入 git。
FAILURES_FILENAME = "failures.json"


def parse_args() -> argparse.Namespace:
    """解析命令行参数。

    --codes       : 股票代码列表，空格分隔，默认 5 家公司
    --year        : 年报所属年度，默认 2025
    --max-chars   : 单个 chunk 的最大字符数，默认 1000
    --pdf-dir     : PDF 输出目录，默认 data/pdfs
    --output-dir  : JSONL 输出目录，默认 data/chunks
    --force       : 已存在 PDF 也强制重新下载
    """
    parser = argparse.ArgumentParser(description="批量下载年报并导出 chunk JSONL")
    parser.add_argument(
        "--codes",
        nargs="+",
        default=list(DEFAULT_CODES),
        help="股票代码列表，空格分隔，默认 5 家公司",
    )
    parser.add_argument(
        "--year",
        type=int,
        default=2025,
        help="年报所属年度，默认 2025",
    )
    parser.add_argument(
        "--max-chars",
        type=int,
        default=1000,
        help="单个 chunk 的最大字符数，默认 1000",
    )
    parser.add_argument(
        "--pdf-dir",
        default=str(PDF_DIR),
        help=f"PDF 输出目录，默认 {PDF_DIR}",
    )
    parser.add_argument(
        "--output-dir",
        default=str(CHUNKS_DIR),
        help=f"JSONL 输出目录，默认 {CHUNKS_DIR}",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="已存在 PDF 且校验通过时也重新下载",
    )
    return parser.parse_args()


def main() -> int:
    """批量处理年报并写出 JSONL。

    返回：
        0：所有公司都成功；
        1：至少一家公司失败（失败信息已写入 failures.json）。
    """
    args = parse_args()
    codes = [str(code).strip() for code in args.codes if str(code).strip()]
    pdf_dir = Path(args.pdf_dir)
    output_dir = Path(args.output_dir)

    successes: list[dict] = []
    failures: list[dict] = []

    for code in codes:
        # stage 记录失败发生在哪一步，方便重试时判断是查询、下载还是切块问题。
        stage = "查询年报公告"
        try:
            report = find_annual_report(code, args.year)

            stage = "下载 PDF"
            download_result = download_annual_report_pdf(
                pdf_url=report["pdf_url"],
                code=report["code"],
                title=report["title"],
                publish_date=report["publish_date"],
                doc_id=report["doc_id"],
                output_dir=pdf_dir,
                force=args.force,
                company_name=report.get("company_name", ""),
                report_year=report.get("report_year"),
            )
            pdf_path = pdf_dir / build_pdf_filename(
                report["code"],
                report["publish_date"],
                report["doc_id"],
            )

            stage = "解析页面文本"
            pages = extract_pages(pdf_path)

            stage = "结构切块"
            chunks = build_chunks(pages, report, max_chars=args.max_chars)
            # report 已由 find_annual_report 补充 company_name/report_year；
            # add_index_text 会据此生成完整 Chunk Header。
            enriched_chunks = add_index_text(chunks)

            stage = "写入 JSONL"
            output_path = output_dir / f"{pdf_path.stem}.jsonl"
            written_path = write_chunks_jsonl(enriched_chunks, output_path)

            result = {
                "code": report["code"],
                "company_name": report.get("company_name"),
                "report_year": report.get("report_year"),
                "title": report["title"],
                "publish_date": report["publish_date"],
                "doc_id": report["doc_id"],
                "pdf": str(pdf_path),
                "pdf_skipped": bool(download_result["skipped"]),
                "page_count": download_result["page_count"],
                "chunks": len(enriched_chunks),
                "output": str(written_path),
            }
            successes.append(result)
            print(f"[成功] {code}: {len(enriched_chunks)} chunks -> {written_path}")

        except Exception as exc:
            # 单家公司失败只记录，不中断后面的公司。
            failure = {
                "code": code,
                "stage": stage,
                "error": f"{type(exc).__name__}: {exc}",
            }
            failures.append(failure)
            print(f"[失败] {code} ({stage}): {type(exc).__name__}: {exc}")

    # 无论是否全部成功都覆盖失败清单，便于重跑时确认当前状态。
    output_dir.mkdir(parents=True, exist_ok=True)
    failures_path = output_dir / FAILURES_FILENAME
    failures_payload = {
        "year": args.year,
        "codes": codes,
        "failures": failures,
    }
    failures_path.write_text(
        json.dumps(failures_payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    summary = {
        "year": args.year,
        "success_count": len(successes),
        "failure_count": len(failures),
        "successes": successes,
        "failures": failures,
        "failures_path": str(failures_path),
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0 if not failures else 1


if __name__ == "__main__":
    raise SystemExit(main())
