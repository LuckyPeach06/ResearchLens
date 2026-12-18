"""年报文本清洗与切块工具。

处理链路：
    PDF 页面
      -> clean_page_text()   去掉页眉、页脚和空行
      -> split_sections()    按“第X节”拆成页内 segment
      -> chunk_page_text()   按行和标点切成长度受限的 chunk
      -> build_chunks()      补全文档级字段和编号，组装最终 chunk 列表

本模块只做文本处理，不访问数据库、不调用 embedding、不写磁盘。
"""

import re
import sys
from pathlib import Path

# 允许直接运行本文件（python app/rag/chunker.py）时也能导入 app 包。
sys.path.append(str(Path(__file__).resolve().parents[2]))

from app.rag.pdf_parser import extract_pages

# 本地演示和验证使用的年报 PDF 路径，仅 __main__ 使用。
PDF_PATH = "data/pdfs/601088_2026-03-31_1225064293.pdf"

# 年报章节标题，如“第一节 释义”“第十一节 近 5 年主要财务信息摘要”。
# “节”后要求有空白字符，避免把“第九节七、68”这类表格引用误判成章节标题。
SECTION_PATTERN = re.compile(r"^第[一二三四五六七八九十百零]+节[\s　]+\S")

# 目录页标题。部分 PDF 字体编码异常会把“目录”抽取成“Ŀ¼”，
# 两种写法都作为目录页标记。
TOC_TITLE_MARKERS = ("目录", "Ŀ¼")

# 常见页码页脚格式：
#   第 3 页 / 3 / 310 / Page 3 of 310
# 纯数字页码“3”用字符串相等直接判断，不需要正则。
_CN_PAGE_PATTERN = re.compile(r"^第\s*(\d+)\s*页$")
_SLASH_PAGE_PATTERN = re.compile(r"^(\d+)\s*/\s*(\d+)$")
_EN_PAGE_PATTERN = re.compile(
    r"^Page\s+(\d+)\s+of\s+(\d+)$",
    re.IGNORECASE,
)

# 句末标点：长行切分时优先在这些位置切开，尽量保证一个 chunk 包含完整句子。
SENTENCE_ENDINGS = ("。", "；", "！", "？")

# 句内标点：找不到合适的句末标点时，退而求其次在这些位置切开。
# 这里只使用全角逗号和顿号，避免把财务数字中的半角千分位逗号切断。
CLAUSE_ENDINGS = ("，", "、")


def _is_page_footer(
    line: str,
    page: int,
    total_pages: int | None = None,
) -> bool:
    """判断一行文本是否是当前页的页码页脚。

    参数：
        line: 待判断的文本行，通常是页面最后一行。
        page: 当前页码，从 1 开始。
        total_pages: 总页数；提供时会校验 X/Y、Page X of Y 的总页数部分。

    返回：
        True 表示是当前页的页码页脚；False 表示不是。

    支持的格式：
        - 纯数字：3
        - 第 3 页
        - 3 / 310
        - Page 3 of 310
    """
    text = line.strip()
    if not text:
        return False

    # 纯数字页码：直接和当前页码比较。
    if text == str(page):
        return True

    # “第 3 页”格式只包含当前页，不含总页数。
    match = _CN_PAGE_PATTERN.fullmatch(text)
    if match and int(match.group(1)) == page:
        return True

    # “3 / 310”和“Page 3 of 310”同时包含当前页和总页数。
    for pattern in (_SLASH_PAGE_PATTERN, _EN_PAGE_PATTERN):
        match = pattern.fullmatch(text)
        if not match:
            continue
        current = int(match.group(1))
        total = int(match.group(2))
        if current != page:
            continue
        if total_pages is not None and total != total_pages:
            continue
        return True

    return False


def clean_page_text(
    text: str,
    page: int,
    total_pages: int | None = None,
) -> str:
    """清洗单页 PDF 文本，去掉空行、页眉和页码页脚。

    参数：
        text: PDF 抽取出的单页原始文本，通常包含页眉、正文、页脚。
        page: 当前页码，用于识别页码页脚。
        total_pages: 总页数；用于识别“3 / 310”“Page 3 of 310”这类页脚。

    返回：
        str，清洗后的多行文本：每行已去掉首尾空白，空行已删除，
        匹配的页眉和页码页脚已移除，行与行之间用 "\n" 连接。

    规则：
        - 逐行 strip，空行直接丢弃；
        - 首行包含“年度报告”且长度 <= 80 时，视为页眉并删除；
        - 最后一行是当前页码的常见页码格式时，视为页脚并删除；
        - 只删除一行页眉和一行页脚，不删除正文中的表格行。

    说明：
        页脚支持：3、第 3 页、3 / 310、Page 3 of 310。
    """
    # 逐行去掉首尾空白，并丢弃空行，保证后续按行处理时每行都有内容。
    cleaned_lines = [
        line.strip()
        for line in text.splitlines()
        if line.strip()
    ]

    # 页眉特征：首行包含“年度报告”且长度较短（<= 80），
    # 用长度限制避免误删正文中恰好包含“年度报告”的长行。
    if (
        cleaned_lines
        and "年度报告" in cleaned_lines[0]
        and len(cleaned_lines[0]) <= 80
    ):
        cleaned_lines.pop(0)

    # 页脚特征：最后一行是当前页码的常见写法；
    # 只认整行格式，避免误删表格中的数字或分式。
    if cleaned_lines and _is_page_footer(
        cleaned_lines[-1],
        page,
        total_pages=total_pages,
    ):
        cleaned_lines.pop()

    # 用换行符拼回多行文本；clean_page_text 的调用方都按行继续处理。
    return "\n".join(cleaned_lines)


def split_sections(pages: list[dict]) -> list[dict]:
    """把清洗后的页文本按“第X节”拆成页内段落块。

    参数：
        pages: extract_pages 返回的页面列表，每项含 page/text。

    返回：
        list[dict]，每项为：
        {"section": 节标题, "section_index": 节序号, "page": 页码, "text": 文本}

    异常：
        KeyError: pages 中的元素缺少 page 或 text 字段。
        AttributeError: page["text"] 不是字符串，无法调用 splitlines()。

    规则：
        - 每个 segment 只来自一页，不跨页；
        - 目录页（含目录标题标记且点线行 >= 5）跳过；
        - 第一节之前的内容归入 section_index=0；
        - 同一页出现新章节标题时，前半页仍属于旧节；
        - 空 segment 不输出。

    注意：
        - 目录页判断是基于文本特征的启发式规则，不是解析 PDF 目录结构；
        - 有些 PDF 会把“目录”抽取成“Ŀ¼”，两种写法都识别；
        - 章节标题行会保留在 segment["text"] 中，同时写入 section 字段；
        - section_index 只在遇到新章节标题时递增，同一节跨多页时序号不变。
    """
    # 初始状态对应“第一节”之前的内容：封面和重要提示，序号为 0。
    section = "封面与重要提示"
    section_index = 0
    segments: list[dict] = []

    # 逐页处理：先清洗，再跳过目录页，最后按行拆出页内 segment。
    total_pages = len(pages)
    for page in pages:
        cleaned = clean_page_text(
            page["text"],
            page["page"],
            total_pages=total_pages,
        )
        lines = cleaned.splitlines()

        # 目录页特征：大量点线（... 或 …）且页面含目录标题标记。
        # 目录页没有正文价值，跳过，不参与后续切块。
        dot_lines = sum(1 for line in lines if "..." in line or "…" in line)
        has_toc_marker = any(
            marker in cleaned for marker in TOC_TITLE_MARKERS
        )
        if dot_lines >= 5 and has_toc_marker:
            continue

        # 当前页内、当前章节的行缓冲；遇到新章节标题或页尾时输出。
        buffer: list[str] = []
        for line in lines:
            if SECTION_PATTERN.match(line):
                # 先把本页中属于上一节的内容输出，保证同一页出现新标题时
                # 前半页仍归旧节，而不是整页都归新节。
                if buffer:
                    # 生成本页旧节的 segment，字段与页尾收尾处保持一致。
                    segments.append(
                        {
                            "section": section,
                            "section_index": section_index,
                            "page": page["page"],
                            "text": "\n".join(buffer),
                        }
                    )
                # 进入新章节：序号加 1，更新标题，并把标题行作为新节第一行。
                section_index += 1
                section = line
                buffer = [line]
            else:
                # 普通正文行归入当前章节的 buffer。
                buffer.append(line)

        # 页尾收尾：把当前页、当前章节剩余的行输出成一个 segment。
        if buffer:
            # 结构与新章节前输出的 segment 相同，保证所有 segment 字段一致。
            segments.append(
                {
                    "section": section,
                    "section_index": section_index,
                    "page": page["page"],
                    "text": "\n".join(buffer),
                }
            )

    return segments


# ============================================================================
# 切块算法：设计思路与实现说明
# ============================================================================
#
# 切块的三个要求：
#   1. 年报问答经常要引用页码，所以每个 chunk 必须能准确回溯到原文页；
#   2. 块不能太碎，否则表格行、句子和数字会失去上下文；
#   3. 块不能太长，否则一个向量混入多个主题，检索精度会下降。
#
# 基于这三点，这里没有采用固定长度硬切，而是做了“结构感知 + 页内递归”的
# 两级切分：
#   - 第一级是结构：split_sections() 先按“第X节”把页文本拆成 segment。
#     segment 只来自一页，chunk 再在 segment 内生成，因此 chunk 不会跨页，
#     并且天然继承所属章节和页码，引用可以直接定位到原文页。
#   - 第二级是页内递归：在一个 segment 内按“行 -> 标点 -> 字符”逐级降级，
#     直到每一块都不超过 max_chars（默认 1000 字符）。
#
# 普通行按行贪心装桶：
#   clean_page_text() 已经去掉了空行，留在 segment 里的行是最小可靠单位；
#   PDF 的一行通常对应正文一行或表格一行，整行保留可以避免把科目名、年份
#   和数字拆散。具体做法是维护一个 buffer：能装就装，加入下一行会超限时，
#   先把当前 buffer 输出成一个 chunk，再从这条新行开始下一块。
#   每段文本只进入一个 chunk，不回退、不重叠，所以它不是滑动窗口，
#   而是顺序的贪心切分。
#
# 超长行单独处理：
#   如果某一行的长度本身就超过上限，按行装桶已经无法解决，只能在这一行内部切。
#   这里同样不直接按第 max_chars 个字符硬切，而是按语义边界从强到弱降级：
#   句末标点（。；！？）优先，其次句内标点（，、），最后才按字符硬切。
#   同时加了两层保护：
#   - 标点位置太靠前（不到窗口一半）就不采用，避免切出只有几个字的碎片；
#   - 剩余文本不到两倍上限且没有标点时从中间均分，避免最后留下很短的尾巴。
#   只使用全角逗号/顿号、不把半角逗号当切点，是为了不切断
#   1,234,567.89 这类财务数字；标点本身会留在前一段末尾。
#
# 设计取舍：
#   - 按页切的代价是同一节跨页时会变成多个 chunk，但换来了 chunk 到 page
#     的精确引用，适合年报问答里的“第几页”溯源；
#   - 不做 overlap，避免重复召回和索引膨胀；如果后续评测发现边界丢上下文，
#     再考虑父子回填或相邻块扩展；
#   - 1000 字符是初始参数，不是定论，后面会用检索评测在 500/800/1000/1500
#     之间校准；
#   - 超长行切分是兜底逻辑，当前这份年报没有超过 1000 字符的单行，
#     它主要应对长表格行或排版异常的报告。
#
# 总结：结构切分解决“在哪里切、不跨页”，贪心装桶解决“普通内容尽量
#       完整”，三级切分解决“单行过长时如何降级”。最终每个 chunk 都保留所属章节和
#       页码，可以回溯原文，也为后续的 Chunk Header、BM25 和向量检索提供干净文本。
# ============================================================================


def _find_long_line_cut(window: str, remaining_length: int, max_chars: int) -> int:
    """为超长行选择一个切分位置。

    参数：
        window: 当前允许的最大字符窗口，长度不超过 max_chars。
        remaining_length: 尚未切分的原始文本总长度。
        max_chars: 单个片段允许的最大字符数。

    返回：
        切分位置，满足 1 <= 返回值 <= len(window)。
        返回值之前的字符会进入当前片段。

    规则：
        - 先在窗口中倒着找句末标点，标点位置至少达到窗口的一半才采用；
        - 句末标点不合适时，再找逗号/顿号，同样要求至少达到一半；
        - 都没有时，如果剩余文本不到两倍上限，就从中间均分，
          避免最后切出过短的尾巴；否则直接从 max_chars 处硬切。
    """
    # 标点太靠前时不采用，防止切出“一两个字符”的碎片。
    min_fill = max_chars // 2

    for punctuation_group in (SENTENCE_ENDINGS, CLAUSE_ENDINGS):
        # rfind 找不到时返回 -1，max 之后仍然可以统一比较。
        positions = [
            window.rfind(punctuation)
            for punctuation in punctuation_group
        ]
        best_position = max(positions)
        if best_position >= min_fill:
            # +1 是为了把标点本身留在前一个片段末尾。
            return best_position + 1

    # 没有合适标点，且剩余文本不足两倍上限：均分，避免产生很短的尾块。
    if remaining_length < max_chars * 2:
        return max(1, remaining_length // 2)

    # 剩余文本还很长：直接按字符上限硬切，后续循环继续处理剩余部分。
    return max_chars


def _split_long_line(line: str, max_chars: int) -> list[str]:
    """把一行超长文本切成若干不超过 max_chars 的片段。

    参数：
        line: 待切分的单行文本，调用方应保证已去掉首尾空白。
        max_chars: 每个片段允许的最大字符数。

    返回：
        list[str]，按原文顺序排列的片段。每个片段长度都不超过
        max_chars，且至少包含一个非空白字符。

    异常：
        ValueError: max_chars 小于等于 0。

    切分规则：
        1. 优先在句末标点（。；！？）处切开；
        2. 没有合适的句末标点时，在逗号或顿号（，、）处切开；
        3. 仍然没有标点时，按字符硬切；
        4. 标点位置太靠前时不用它，避免切出过短的片段。

    说明：
        财务表格中的千分位逗号是半角“,”，不在切分标点里，
        因此不会把 1,234,567.89 这类数字切断。
    """
    if max_chars <= 0:
        raise ValueError("max_chars 必须大于 0")

    # remaining 表示还没有切分的文本；parts 收集已经切出的片段。
    remaining = line.strip()
    parts: list[str] = []

    # 只要剩余文本超过上限，就必须继续切。
    # 每次切掉的 cut 至少为 1，所以 remaining 会不断变短，循环必然终止。
    while len(remaining) > max_chars:
        # 只看剩余文本开头的 max_chars 个字符，避免切点超过单个片段上限。
        window = remaining[:max_chars]
        # 在当前窗口内按“句末标点 -> 句内标点 -> 硬切”的优先级选切点；
        # 返回值是切点之后的位置，因此标点会保留在前一个片段末尾。
        cut = _find_long_line_cut(window, len(remaining), max_chars)
        # 切点之前的字符构成一个片段；strip 去掉切点附近可能留下的空白。
        part = remaining[:cut].strip()
        if part:
            parts.append(part)
        # 切点之后的文本继续作为剩余部分；因为 cut >= 1，不会原地打转。
        remaining = remaining[cut:].strip()

    # 剩余文本已经不超过上限，作为最后一个片段追加。
    if remaining:
        parts.append(remaining)

    return parts


def chunk_page_text(segment: dict, max_chars: int = 1000) -> list[dict]:
    """把单个页内段落块切成长度受限的 chunk。

    参数：
        segment: split_sections 返回的一项，必须包含 section、
            section_index、page、text 四个字段。
        max_chars: 单个 chunk 的最大字符数，默认 1000。

    返回：
        list[dict]，每项包含 section、section_index、page、text。
        返回顺序与原文顺序一致；空文本不产生 chunk；每个 chunk
        的 text 长度不超过 max_chars。

    异常：
        ValueError: max_chars 小于等于 0，segment 不是字典，
            缺少必要字段，或 text 不是字符串。

    处理规则：
        - 按行读取 segment["text"]，普通行只做拼装，不切分；
        - 当前 chunk 加入下一行会超长时，先输出当前 chunk；
        - 单行本身超过 max_chars 时，先输出当前 chunk，再用
          _split_long_line 把这一行切成若干片段；
        - 页内不跨页，section/section_index/page 原样复制到每个 chunk。
    """
    # max_chars 必须为正数，否则无法保证 chunk 的长度上限。
    if max_chars <= 0:
        raise ValueError("max_chars 必须大于 0")

    # 输入必须是字典，并且包含构造 chunk 所需的四个字段。
    if not isinstance(segment, dict):
        raise ValueError("segment 必须是字典")

    required_keys = ("section", "section_index", "page", "text")
    missing_keys = [key for key in required_keys if key not in segment]
    if missing_keys:
        raise ValueError(f"segment 缺少字段: {', '.join(missing_keys)}")

    # 字段存在不代表类型正确，text 必须是字符串才能按行拆分。
    text = segment["text"]
    if not isinstance(text, str):
        raise ValueError("segment['text'] 必须是字符串")

    # 去掉首尾空白；纯空白文本没有可切内容，直接返回空列表。
    text = text.strip()
    if not text:
        return []

    # chunks 是最终输出；buffer 是当前正在装行的 chunk，超限或遇到长行时 flush。
    chunks: list[dict] = []
    buffer: list[str] = []

    def build_chunk(content: str) -> dict:
        """为一段正文补上页码和章节信息，生成一个 chunk。

        参数：
            content: 已经拼接好的 chunk 正文。

        返回：
            dict，包含 section、section_index、page、text 四个字段。
        """
        return {
            "section": segment["section"],
            "section_index": segment["section_index"],
            "page": segment["page"],
            "text": content,
        }

    def flush() -> None:
        """把 buffer 中的行合成一个 chunk，并清空 buffer。

        返回：
            None；结果通过闭包追加到外层 chunks 列表。

        说明：
            buffer 是外层函数中定义的列表，这里需要把它重新绑定为新列表，
            所以必须声明 nonlocal；只读或调用 append 时不需要 nonlocal。
        """
        nonlocal buffer
        # 行与行之间用换行连接，保持原文按行组织的结构。
        content = "\n".join(buffer).strip()
        # 空 buffer 不产生 chunk，避免输出空文本。
        if content:
            chunks.append(build_chunk(content))
        # 清空当前 buffer，为下一个 chunk 做准备。
        buffer = []

    # 逐行扫描 segment 文本；每行先去掉首尾空白，空行直接跳过。
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue

        # 单行自己就超过上限：先收尾当前 chunk，再单独切这一行。
        if len(line) > max_chars:
            flush()
            # 超长行切出的每个片段直接作为一个 chunk；
            # 单行内部没有换行，无法再按行装桶。
            for part in _split_long_line(line, max_chars):
                chunks.append(build_chunk(part))
            continue

        # 加入这一行会超过上限：先输出当前 chunk，再开始新 chunk。
        # 这里直接计算 join 后的长度，避免手动维护长度变量出错。
        if buffer and len("\n".join(buffer + [line])) > max_chars:
            flush()

        # 当前行加入 buffer；如果 buffer 刚被清空，这一行就是新 chunk 的第一行。
        buffer.append(line)

    # 收尾：把最后没有输出的行合成一个 chunk。
    flush()
    return chunks


def build_chunks(
    pages: list[dict],
    metadata: dict,
    max_chars: int = 1000,
) -> list[dict]:
    """把一份 PDF 的页面列表组装成完整的文档级 chunk 列表。

    参数：
        pages: extract_pages() 返回的页面列表，每项含 page/text。
        metadata: PDF 同名 sidecar 元数据字典，至少包含非空的
            doc_id（巨潮公告 ID）、code（6 位股票代码）、
            company_name（公司简称）和 report_year（年报所属年度，正整数）。
        max_chars: 单个 chunk 的最大字符数，默认 1000。

    返回：
        list[dict]，按原文顺序排列。每个 chunk 包含：
        doc_id、code、company_name、report_year、page、section、
        section_index、parent_id、chunk_index、text。
        其中 parent_id 指向所属章节，同一节跨页共享；
        chunk_index 在整份文档内从 0 开始连续递增。

    异常：
        ValueError: max_chars 小于等于 0；metadata 不是字典；
            metadata 缺少 doc_id/code/company_name/report_year，
            或对应字段为空/类型非法。
        KeyError: pages 中的元素缺少 split_sections 需要的字段。
        AttributeError: page["text"] 不是字符串。

    说明：
        - 本函数只负责组装文档级字段，不写 JSONL、不拼 Chunk Header；
        - parent_id 当前只标记章节归属，不做父块回填。
    """
    # max_chars 先校验，保证后续所有 chunk 都受同一个长度上限约束。
    if max_chars <= 0:
        raise ValueError("max_chars 必须大于 0")

    # metadata 必须提供文档标识、股票代码、公司简称和年份，
    # 否则生成的引用和 Chunk Header 会不完整。
    if not isinstance(metadata, dict):
        raise ValueError("metadata 必须是字典")

    required_keys = ("doc_id", "code", "company_name", "report_year")
    missing_keys = [key for key in required_keys if key not in metadata]
    if missing_keys:
        raise ValueError(f"metadata 缺少字段: {', '.join(missing_keys)}")

    doc_id = str(metadata["doc_id"]).strip()
    code = str(metadata["code"]).strip()
    company_name = str(metadata["company_name"]).strip()
    report_year = metadata["report_year"]
    if not doc_id:
        raise ValueError("metadata['doc_id'] 不能为空")
    if not code:
        raise ValueError("metadata['code'] 不能为空")
    if not company_name:
        raise ValueError("metadata['company_name'] 不能为空")
    if (
        isinstance(report_year, bool)
        or not isinstance(report_year, int)
        or report_year <= 0
    ):
        raise ValueError(
            f"metadata['report_year'] 必须是正整数，收到：{report_year!r}"
        )

    # 先按页和“第X节”拆出 segment，再在每个 segment 内切块；
    # 这样每个 chunk 只来自一页，并自然继承页码和章节信息。
    segments = split_sections(pages)
    chunks: list[dict] = []

    # 按原文顺序遍历 segment，把页内 chunk 扩展成文档级 chunk。
    for segment in segments:
        segment_chunks = chunk_page_text(segment, max_chars=max_chars)
        # 同一 section_index 的 chunk 共享 parent_id，便于后续按章节聚合。
        parent_id = f"{doc_id}:sec:{segment['section_index']}"

        for chunk in segment_chunks:
            # 用当前已生成的 chunk 数量作为全局连续编号，保证不漏号、不重号。
            chunks.append(
                {
                    "doc_id": doc_id,
                    "code": code,
                    "company_name": company_name,
                    "report_year": report_year,
                    "page": chunk["page"],
                    "section": chunk["section"],
                    "section_index": chunk["section_index"],
                    "parent_id": parent_id,
                    "chunk_index": len(chunks),
                    "text": chunk["text"],
                }
            )

    return chunks


if __name__ == "__main__":
    # 加载 PDF 并逐页抽取文本，仅用于本地验证。
    pages = extract_pages(PDF_PATH)

    # 抽查几页清洗结果：打印行数、首行和末行，确认页眉、页脚已被去掉。
    for n in [1, 302, 303, 310]:
        if n < 1 or n > len(pages):
            continue
        p = pages[n - 1]
        cleaned = clean_page_text(p["text"], p["page"])
        lines = cleaned.splitlines()
        print("page", n, "lines", len(lines))
        print("  first:", lines[0][:60])
        print("  last :", lines[-1][:60])

    # 跑完整切块链路并输出统计，确认 chunk 数、长度和页码覆盖情况。
    segments = split_sections(pages)
    chunks = [
        chunk
        for segment in segments
        for chunk in chunk_page_text(segment)
    ]
    lengths = [len(chunk["text"]) for chunk in chunks]

    # 每项统计的含义：
    # segments: split_sections 产出的页内段落块数量；
    # chunks: chunk_page_text 产出的最终 chunk 数量；
    # max/min chunk chars: 单个 chunk 的最大/最小字符数；
    # empty chunks: 空文本 chunk 数量，应为 0；
    # pages covered: chunk 覆盖的页码数量。
    print("segments:", len(segments))
    print("chunks:", len(chunks))
    print("max chunk chars:", max(lengths) if lengths else 0)
    print("min chunk chars:", min(lengths) if lengths else 0)
    print("empty chunks:", sum(1 for length in lengths if length == 0))
    print("pages covered:", len({chunk["page"] for chunk in chunks}))
