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

from dataclasses import dataclass, field
from pathlib import Path

import jieba
from rank_bm25 import BM25Okapi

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

    bm25 = BM25Okapi(tokenized_corpus, k1=float(k1), b=float(b))
    return BM25Index(
        chunks=list(chunks),
        tokenized_corpus=tokenized_corpus,
        bm25=bm25,
        k1=float(k1),
        b=float(b),
        source_files=list(source_files or []),
    )


def load_bm25_index(
    paths: list[str | Path] | None = None,
    *,
    k1: float = DEFAULT_K1,
    b: float = DEFAULT_B,
) -> BM25Index:
    """读取 chunk JSONL 文件并构建 BM25 索引。

    参数：
        paths: JSONL 文件路径列表；为 None 时扫描 data/chunks/*.jsonl，
            并排除 failures.json。
        k1: BM25 词频饱和参数，默认 1.5。
        b: BM25 文档长度归一化参数，默认 0.75。

    返回：
        BM25Index，其中 source_files 记录实际读取的文件。

    异常：
        FileNotFoundError: 没有找到任何 JSONL 文件。
        ValueError: chunk 字段不完整或分词结果为空。
        OSError: 文件读取失败。
    """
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

    all_chunks: list[dict] = []
    source_files: list[str] = []
    for path in jsonl_paths:
        file_chunks = load_chunks_jsonl(path)
        all_chunks.extend(file_chunks)
        source_files.append(str(path))

    return build_bm25_index(
        all_chunks,
        k1=k1,
        b=b,
        source_files=source_files,
    )
