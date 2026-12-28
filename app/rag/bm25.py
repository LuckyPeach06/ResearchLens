"""jieba 分词与 BM25 稀疏索引。

处理链路：
    data/chunks/*.jsonl
      -> load_chunks_jsonl() 读回 chunk
      -> 取 chunk["index_text"]（已带 Chunk Header）
      -> tokenize()：jieba 自定义词典 + lcut_for_search + 停用词/标点过滤
      -> BM25Okapi(tokenized_corpus, k1=1.5, b=0.75)
      -> BM25Index

本模块负责分词和索引构建；查询与 Top-K 检索接口由后续检索模块实现。
"""

from __future__ import annotations

import threading
from dataclasses import dataclass, field
from pathlib import Path

import jieba
from rank_bm25 import BM25Okapi

from app.common.validation import (
    validate_non_empty_str,
    validate_positive_int,
    validate_stock_code,
)
from app.rag.chunk_store import CHUNKS_DIR, load_chunks_jsonl

# 项目自建的金融词典和轻量停用词文件。
FINANCE_DICT_PATH = Path(__file__).with_name("finance_dict.txt")
STOPWORDS_PATH = Path(__file__).with_name("stopwords.txt")

# BM25Okapi 默认参数；先固定，后续用检索评测再调。
DEFAULT_K1 = 1.5
DEFAULT_B = 0.75

# 模块级缓存：自定义词典只加载一次，停用词只读取一次。
_DICT_LOADED = False
_STOPWORDS: set[str] | None = None


def load_stopwords(path: str | Path = STOPWORDS_PATH) -> set[str]:
    """读取停用词文件。

    参数：
        path: 停用词文件路径，每行一个词；空行和以 # 开头的行会跳过。

    返回：
        停用词集合；英文词统一转成小写。

    异常：
        FileNotFoundError: 停用词文件不存在。
        OSError: 文件读取失败。
    """
    stopwords_path = Path(path)
    if not stopwords_path.is_file():
        raise FileNotFoundError(f"找不到停用词文件：{stopwords_path}")

    stopwords: set[str] = set()
    for raw_line in stopwords_path.read_text(encoding="utf-8").splitlines():
        word = raw_line.strip()
        if not word or word.startswith("#"):
            continue
        stopwords.add(word.lower())
    return stopwords


def _ensure_resources_loaded() -> set[str]:
    """确保 jieba 自定义词典和停用词已经加载。

    返回：
        当前进程内缓存的停用词集合。

    异常：
        FileNotFoundError: 词典或停用词文件不存在。
    """
    global _DICT_LOADED, _STOPWORDS

    if not _DICT_LOADED:
        if not FINANCE_DICT_PATH.is_file():
            raise FileNotFoundError(f"找不到金融词典文件：{FINANCE_DICT_PATH}")
        # 自定义词典只向 jieba 加载一次，避免每次查询重复注册。
        jieba.load_userdict(str(FINANCE_DICT_PATH))
        _DICT_LOADED = True

    if _STOPWORDS is None:
        _STOPWORDS = load_stopwords(STOPWORDS_PATH)

    return _STOPWORDS


def _has_word_character(token: str) -> bool:
    """判断 token 是否至少包含一个字母、数字或汉字。

    参数：
        token: 待判断的词项。

    返回：
        True 表示不是纯标点/空白；False 表示应被过滤。
    """
    return any(char.isalnum() for char in token)


def tokenize(text: str) -> list[str]:
    """用 jieba 对文本分词，并过滤停用词和纯标点。

    参数：
        text: 待分词的文本，通常是 chunk["index_text"] 或用户问题。

    返回：
        list[str]，分词后的词项列表：
            - 使用 jieba.lcut_for_search 搜索引擎模式；
            - 去掉首尾空白并转小写；
            - 过滤停用词；
            - 过滤纯标点和空白 token。

    异常：
        ValueError: text 不是字符串。
        FileNotFoundError: 词典或停用词文件不存在。
    """
    if not isinstance(text, str):
        raise ValueError("text 必须是字符串")

    stopwords = _ensure_resources_loaded()
    tokens: list[str] = []

    # 使用搜索引擎模式分词，并过滤空白、停用词和纯标点 token。
    for raw_token in jieba.lcut_for_search(text):
        token = raw_token.strip().lower()
        if not token:
            continue
        if token in stopwords:
            continue
        if not _has_word_character(token):
            continue
        tokens.append(token)

    return tokens


def _validate_search_params(
    query: str,
    top_k: int,
    code: str | None,
    year: int | None,
) -> tuple[str | None, int | None]:
    """校验 BM25 检索参数。

    参数：
        query: 用户问题。
        top_k: 返回结果数量。
        code: 可选股票代码。
        year: 可选年报年份，正整数。

    返回：
        ``(规范化后的 code, 规范化后的 year)``；对应参数为 None 时返回 None。
        调用方应使用返回值做过滤，避免首尾空白或类型差异导致条件不一致。

    异常：
        ValueError: query 为空、top_k 不是正整数、year 不是正整数，
            或 code 不是 6 位数字字符串。
    """
    validate_non_empty_str(query, "query")
    validate_positive_int(top_k, "top_k")
    normalized_code = validate_stock_code(code) if code is not None else None
    normalized_year = (
        validate_positive_int(year, "year") if year is not None else None
    )
    return normalized_code, normalized_year


@dataclass
class BM25Index:
    """BM25 索引及其来源数据。

    属性：
        chunks: 与 tokenized_corpus 顺序一致的 chunk 列表。
        tokenized_corpus: 每个 chunk 的分词结果，顺序与 chunks 一致。
        bm25: rank_bm25.BM25Okapi 实例。
        k1: 词频饱和参数。
        b: 文档长度归一化参数。
        source_files: 构建索引时读取的 JSONL 文件路径列表。
    """

    chunks: list[dict]
    tokenized_corpus: list[list[str]]
    bm25: BM25Okapi
    k1: float = DEFAULT_K1
    b: float = DEFAULT_B
    source_files: list[str] = field(default_factory=list)

    def search(
        self,
        query: str,
        top_k: int = 5,
        code: str | None = None,
        year: int | None = None,
    ) -> list[dict]:
        """使用当前 BM25 索引执行关键词检索。

        参数：
            query: 用户问题，必须是非空字符串。
            top_k: 返回结果数量，默认 5，必须是正整数。
            code: 可选股票代码，6 位数字；传入后只在该公司内排序。
            year: 可选年报年份，正整数；传入后只在该年度年报 chunk 内排序。

        返回：
            list[dict]，按 BM25 分数从高到低排列。每项包含：
            score、doc_id、code、company_name、report_year、page、section、
            section_index、parent_id、text、index_text、chunk_index。
            查询词为空或没有正分候选时返回空列表。

        异常：
            ValueError: query、top_k、code 或 year 非法。
        """
        code, year = _validate_search_params(query, top_k, code, year)

        query_tokens = tokenize(query)
        if not query_tokens:
            return []

        # BM25 一次性计算全部 chunk 分数，后续在过滤范围内排序截断。
        scores = self.bm25.get_scores(query_tokens)

        # 只保留正分且满足 code/year 过滤条件的候选；
        # 过滤必须发生在 top_k 截断之前，保证 top_k 是过滤范围内的前 N 条。
        candidates: list[tuple[float, int]] = []
        for index, raw_score in enumerate(scores):
            chunk = self.chunks[index]
            if code is not None and chunk.get("code") != code:
                continue
            if year is not None and chunk.get("report_year") != year:
                continue
            score = float(raw_score)
            if score <= 0:
                continue
            candidates.append((score, index))

        # 分数降序；同分按原始 chunk 顺序稳定排列。
        candidates.sort(key=lambda item: (-item[0], item[1]))

        results: list[dict] = []
        for score, index in candidates[:top_k]:
            chunk = self.chunks[index]
            results.append(
                {
                    "score": score,
                    "doc_id": chunk.get("doc_id"),
                    "code": chunk.get("code"),
                    "company_name": chunk.get("company_name"),
                    "report_year": chunk.get("report_year"),
                    "page": chunk.get("page"),
                    "section": chunk.get("section"),
                    "section_index": chunk.get("section_index"),
                    "parent_id": chunk.get("parent_id"),
                    "text": chunk.get("text"),
                    "index_text": chunk.get("index_text"),
                    "chunk_index": chunk.get("chunk_index"),
                }
            )

        return results


def build_bm25_index(
    chunks: list[dict],
    *,
    k1: float = DEFAULT_K1,
    b: float = DEFAULT_B,
    source_files: list[str] | None = None,
) -> BM25Index:
    """根据 chunk 列表构建 BM25 索引。

    参数：
        chunks: chunk 字典列表，每项必须包含非空的字符串 index_text。
        k1: BM25 词频饱和参数，默认 1.5。
        b: BM25 文档长度归一化参数，默认 0.75。
        source_files: 可选，记录来源 JSONL 文件路径。

    返回：
        BM25Index，包含原始 chunks、分词语料和 BM25Okapi 实例。

    异常：
        ValueError: chunks 为空、chunk 非法、index_text 为空，
            某个 chunk 分词后为空，或 k1/b 参数不合法。
    """
    if not isinstance(chunks, list) or not chunks:
        raise ValueError("chunks 必须是非空列表")
    if (
        not isinstance(k1, (int, float))
        or isinstance(k1, bool)
        or k1 < 0
    ):
        raise ValueError("k1 必须是非负数")
    if (
        not isinstance(b, (int, float))
        or isinstance(b, bool)
        or not 0 <= b <= 1
    ):
        raise ValueError("b 必须在 0 到 1 之间")

    # 必须使用带 Chunk Header 的 index_text 建索引，让公司名/年份参与 BM25。
    tokenized_corpus: list[list[str]] = []
    for index, chunk in enumerate(chunks):
        if not isinstance(chunk, dict):
            raise ValueError(f"第 {index} 个 chunk 必须是字典")
        index_text = chunk.get("index_text")
        if not isinstance(index_text, str) or not index_text.strip():
            raise ValueError(f"第 {index} 个 chunk 缺少非空的 index_text")
        tokens = tokenize(index_text)
        if not tokens:
            raise ValueError(f"第 {index} 个 chunk 分词后为空")
        tokenized_corpus.append(tokens)

    # 语料顺序与 chunks 一一对应，检索时才能用得分下标回查元数据。
    bm25 = BM25Okapi(tokenized_corpus, k1=float(k1), b=float(b))
    return BM25Index(
        chunks=list(chunks),
        tokenized_corpus=tokenized_corpus,
        bm25=bm25,
        k1=float(k1),
        b=float(b),
        source_files=list(source_files or []),
    )


# 进程级 BM25 索引缓存：年报语料扩展到数万 chunks 后，每次查询都用 jieba
# 重新分词并构建 BM25Okapi 需要数十秒；缓存命中后可降到毫秒级。缓存键包含
# 文件路径、mtime_ns、大小和 k1/b，文件变化或参数变化时自动失效。
_BM25_CACHE_LOCK = threading.RLock()
_BM25_CACHE_KEY: tuple | None = None
_BM25_CACHE_INDEX: BM25Index | None = None


def clear_bm25_cache() -> None:
    """清空进程级 BM25 索引缓存。

    说明：
        主要用于测试或语料热更新后强制重建索引；正常检索无需调用，
        文件 mtime/size 变化会自动使缓存失效。
    """
    global _BM25_CACHE_KEY, _BM25_CACHE_INDEX
    with _BM25_CACHE_LOCK:
        _BM25_CACHE_KEY = None
        _BM25_CACHE_INDEX = None


def _build_bm25_cache_key(
    jsonl_paths: list[Path],
    k1: float,
    b: float,
) -> tuple:
    """构造 BM25 索引缓存键。

    参数：
        jsonl_paths: 本次要读取的 JSONL 路径列表。
        k1: BM25 词频饱和参数。
        b: BM25 文档长度归一化参数。

    返回：
        tuple，包含按顺序排列的文件（绝对路径、mtime_ns、size）以及 k1/b。

    异常：
        OSError: 文件不存在或无法 stat 时抛出。
    """
    file_stats: list[tuple[str, int, int]] = []
    for path in jsonl_paths:
        resolved = path.resolve()
        stat = resolved.stat()
        file_stats.append(
            (str(resolved), stat.st_mtime_ns, stat.st_size)
        )
    return (tuple(file_stats), float(k1), float(b))


def load_bm25_index(
    paths: list[str | Path] | None = None,
    *,
    k1: float = DEFAULT_K1,
    b: float = DEFAULT_B,
) -> BM25Index:
    """读取 chunk JSONL 文件并构建 BM25 索引（进程级缓存）。

    参数：
        paths: JSONL 文件路径列表；为 None 时扫描 data/chunks/*.jsonl，
            并排除 failures.json。
        k1: BM25 词频饱和参数，默认 1.5。
        b: BM25 文档长度归一化参数，默认 0.75。

    返回：
        BM25Index，其中 source_files 记录实际读取的文件。相同文件集合
        （路径、mtime_ns、size 一致）和相同 k1/b 在进程内复用同一索引对象。

    异常：
        FileNotFoundError: 没有找到任何 JSONL 文件。
        ValueError: chunk 字段不完整或分词结果为空。
        OSError: 文件读取失败。

    说明：
        - 构建过程持有模块级 RLock，并发首查只构建一次；
        - 文件内容或列表变化、k1/b 变化时缓存键变化并自动重建；
        - 测试或热更新可调用 ``clear_bm25_cache()`` 主动清空缓存。
    """
    global _BM25_CACHE_KEY, _BM25_CACHE_INDEX

    if paths is None:
        jsonl_paths = sorted(
            path
            for path in CHUNKS_DIR.glob("*.jsonl")
            if path.name != "failures.json"
        )
    else:
        jsonl_paths = [Path(path) for path in paths]

    if not jsonl_paths:
        raise FileNotFoundError(f"没有找到 chunk JSONL 文件：{CHUNKS_DIR}")

    # 只在缓存未命中时构建；持锁期间其他线程等待，避免重复分词与重复建索引。
    with _BM25_CACHE_LOCK:
        cache_key = _build_bm25_cache_key(jsonl_paths, k1, b)
        if _BM25_CACHE_INDEX is not None and _BM25_CACHE_KEY == cache_key:
            return _BM25_CACHE_INDEX

        all_chunks: list[dict] = []
        source_files: list[str] = []
        for path in jsonl_paths:
            file_chunks = load_chunks_jsonl(path)
            all_chunks.extend(file_chunks)
            source_files.append(str(path))

        built_index = build_bm25_index(
            all_chunks,
            k1=k1,
            b=b,
            source_files=source_files,
        )
        _BM25_CACHE_KEY = cache_key
        _BM25_CACHE_INDEX = built_index
        return built_index


def bm25_retrieve(
    query: str,
    index: BM25Index | None = None,
    top_k: int = 5,
    code: str | None = None,
    year: int | None = None,
) -> list[dict]:
    """使用 BM25 索引执行关键词检索。

    参数：
        query: 用户问题，必须是非空字符串。
        index: 已构建的 BM25Index；为 None 时自动从 data/chunks 加载。
        top_k: 返回结果数量，默认 5，必须是正整数。
        code: 可选股票代码，6 位数字；传入后只在该公司内检索。
        year: 可选年报年份，正整数；传入后只在该年度年报内检索。

    返回：
        list[dict]，字段与 dense_retrieve() 对齐：score、doc_id、
        code、company_name、report_year、page、section、section_index、
        parent_id、text、index_text、chunk_index；按 BM25 分数从高到低排列。

    异常：
        ValueError: query、top_k、code、year 或 index 非法。
        FileNotFoundError: 默认 chunk JSONL 文件不存在。
        OSError: 读取索引文件失败。
    """
    code, year = _validate_search_params(query, top_k, code, year)
    if index is None:
        index = load_bm25_index()
    if not isinstance(index, BM25Index):
        raise ValueError("index 必须是 BM25Index")

    return index.search(query, top_k=top_k, code=code, year=year)
