import re
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[2]))

from app.rag.pdf_parser import extract_pages

PDF_PATH = "data/pdfs/601088_2026-03-31_1225064293.pdf"

# 年报章节标题，如“第一节 释义”“第十一节 近 5 年主要财务信息摘要”。
SECTION_PATTERN = re.compile(r"^第[一二三四五六七八九十百零]+节")


def clean_page_text(text: str, page: int) -> str:
    cleaned_lines = [
        line.strip()
        for line in text.splitlines()
        if line.strip()
    ]

    if (
        cleaned_lines
        and "年度报告" in cleaned_lines[0]
        and len(cleaned_lines[0]) <= 80
    ):
        cleaned_lines.pop(0)

    if cleaned_lines and cleaned_lines[-1] == str(page):
        cleaned_lines.pop()

    return "\n".join(cleaned_lines)

def split_sections(pages: list[dict]) -> list[dict]:
    """把清洗后的页文本按“第X节”拆成页内段落块。

    参数：
        pages: extract_pages 返回的页面列表，每项含 page/text。

    返回：
        list[dict]，每项为：
        {"section": 节标题, "section_index": 节序号, "page": 页码, "text": 文本}

    规则：
        - 每个 segment 只来自一页，不跨页；
        - 目录页（含“目录”且点线行 >= 5）跳过；
        - 第一节之前的内容归入 section_index=0；
        - 同一页出现新章节标题时，前半页仍属于旧节；
        - 空 segment 不输出。
    """
    section = "封面与重要提示"
    section_index = 0
    segments: list[dict] = []

    for page in pages:
        cleaned = clean_page_text(page["text"], page["page"])
        lines = cleaned.splitlines()

        # 目录页特征：大量点线 + “目录”字样。
        dot_lines = sum(1 for line in lines if "..." in line or "…" in line)
        if dot_lines >= 5 and "目录" in cleaned:
            continue

        buffer: list[str] = []
        for line in lines:
            if SECTION_PATTERN.match(line):
                # 先结束上一节在本页的内容，再开始新节。
                if buffer:
                    segments.append(
                        {
                            "section": section,
                            "section_index": section_index,
                            "page": page["page"],
                            "text": "\n".join(buffer),
                        }
                    )
                section_index += 1
                section = line
                buffer = [line]
            else:
                buffer.append(line)

        if buffer:
            segments.append(
                {
                    "section": section,
                    "section_index": section_index,
                    "page": page["page"],
                    "text": "\n".join(buffer),
                }
            )

    return segments

if __name__ == "__main__":
    pages = extract_pages(PDF_PATH)
    for n in [1, 302, 303, 310]:
        if n < 1 or n > len(pages):
            continue
        p = pages[n - 1]
        cleaned = clean_page_text(p["text"], p["page"])
        lines = cleaned.splitlines()
        print("page", n, "lines", len(lines))
        print("  first:", lines[0][:60])
        print("  last :", lines[-1][:60])