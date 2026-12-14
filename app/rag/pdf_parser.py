"""PDF 按页文本抽取。

只负责把 PDF 逐页转成 ``{"page": ..., "text": ...}`` 结构，
不做页眉页脚清洗、切块或入库；清洗和切块由后续模块处理。
"""

from pathlib import Path

import pdfplumber

from app.rag.page_text import Page


def extract_pages(pdf_path: str | Path) -> list[dict]:
    """按页抽取 PDF 文本。

    参数：
        pdf_path: PDF 文件路径。

    返回：
        list[dict]，每项形如 {"page": 1, "text": "..."}；
        page 从 1 开始。

    异常：
        FileNotFoundError: 文件不存在。
        ValueError: PDF 没有页面。
        RuntimeError: PDF 打开失败或单页抽取失败。
    """

    # 只抽取、不清洗，供后续清洗/切块模块使用。
    path = Path(pdf_path)
    if not path.is_file():
        raise FileNotFoundError(f"找不到PDF文件：{path}")

    # 存储按页拆分后的文本，每项是 {"page": int, "text": str}。
    pages_text: list[dict] = []

    try:
        with pdfplumber.open(path) as pdf:
            if not pdf.pages:
                raise ValueError("未获取到 PDF 文本内容")
            for page in pdf.pages:
                try:
                    text = page.extract_text() or ""
                except Exception as exc:
                    raise RuntimeError(
                        f"第 {page.page_number} 页抽取失败"
                    ) from exc

                page_obj = Page(
                    page=page.page_number,
                    text=text.strip(),
                )
                pages_text.append(page_obj.to_dict())

        return pages_text
    except ValueError:
        raise
    except RuntimeError:
        # 单页抽取失败已经带了页码，原样抛出，避免被包装成“PDF 解析失败”。
        raise
    except Exception as exc:
        raise RuntimeError(f"PDF 解析失败：{path}") from exc
