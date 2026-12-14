import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[2]))
from app.rag.pdf_parser import extract_pages

PDF_PATH = "data/pdfs/601088_2026-03-31_1225064293.pdf"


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