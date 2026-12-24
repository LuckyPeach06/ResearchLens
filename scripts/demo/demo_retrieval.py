"""5 家公司年报 dense 检索 demo。

用法：
    python scripts/demo/demo_retrieval.py
    python scripts/demo/demo_retrieval.py --top-k 3

说明：
    - 使用 app.rag.retriever.dense_retrieve() 查询 Qdrant 中已建好的索引；
    - 每条样例带股票代码和期望页码，检查期望页码是否出现在 Top-K 中；
    - 5 条全部命中返回退出码 0，否则返回 1；
    - 本脚本只做只读检索，不修改 Qdrant 数据。
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# 允许直接运行 "python scripts/demo/demo_retrieval.py" 时，
# 能从项目根目录导入 app 包。
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")

from app.rag.retriever import dense_retrieve

# 样例问题覆盖 5 家公司，每条的期望页码已在实际索引上验证过。
SAMPLES: list[dict] = [
    {
        "code": "601088",
        "company": "中国神华",
        "query": "中国神华2025年商品煤产量是多少？",
        "expected_page": 303,
    },
    {
        "code": "600519",
        "company": "贵州茅台",
        "query": "贵州茅台的主要业务是什么？",
        "expected_page": 8,
    },
    {
        "code": "300750",
        "company": "宁德时代",
        "query": "宁德时代2025年12月31日合并资产负债表货币资金是多少？",
        "expected_page": 111,
    },
    {
        "code": "600900",
        "company": "长江电力",
        "query": "长江电力2025年境内六座流域梯级电站发电量是多少？",
        "expected_page": 12,
    },
    {
        "code": "688981",
        "company": "中芯国际",
        "query": "中芯国际截至2025年底累计申请专利多少件？",
        "expected_page": 80,
    },
]


def parse_args() -> argparse.Namespace:
    """解析命令行参数。

    --top-k : 每条问题返回的结果数量，默认 5。
    """
    parser = argparse.ArgumentParser(description="运行 5 家年报 dense 检索 demo")
    parser.add_argument(
        "--top-k",
        type=int,
        default=5,
        help="每条问题返回的结果数量，默认 5",
    )
    return parser.parse_args()


def _preview(text: object, limit: int = 100) -> str:
    """把 chunk 正文压成单行摘要，避免终端输出过长。

    参数：
        text: chunk 正文，可能是 None。
        limit: 摘要最大字符数，默认 100。

    返回：
        单行字符串；超过 limit 时在末尾加省略号。
    """
    single_line = " ".join(str(text or "").split())
    if len(single_line) <= limit:
        return single_line
    return single_line[:limit] + "..."


def main() -> int:
    """运行全部检索样例并打印命中汇总。

    返回：
        0：所有样例都命中期望页码；
        1：至少一条未命中或发生异常，或 top_k 非法。
    """
    args = parse_args()
    if args.top_k <= 0:
        print("top_k 必须是正整数")
        return 1

    total = len(SAMPLES)
    passed = 0

    print(f"开始运行 {total} 条 dense 检索样例，top_k={args.top_k}\n")

    for index, sample in enumerate(SAMPLES, start=1):
        company = sample["company"]
        code = sample["code"]
        query = sample["query"]
        expected_page = sample["expected_page"]

        print("=" * 88)
        print(f"[{index}/{total}] {company}（{code}）")
        print(f"问题：{query}")
        print(f"期望页码：{expected_page}")

        try:
            results = dense_retrieve(query, top_k=args.top_k, code=code)
        except Exception as exc:
            print(f"结果：异常 {type(exc).__name__}: {exc}")
            print()
            continue

        pages = [result.get("page") for result in results]
        hit = expected_page in pages
        if hit:
            passed += 1
        print(f"结果：{'命中' if hit else '未命中'}，返回页码 {pages}")

        for rank, result in enumerate(results, start=1):
            section = result.get("section") or ""
            print(
                f"  {rank}. score={result['score']:.4f} "
                f"page={result.get('page')} "
                f"section={section} "
                f"chunk={result.get('chunk_index')}"
            )
            print(f"     {_preview(result.get('text'))}")
        print()

    print("=" * 88)
    print(f"汇总：{passed}/{total} 条样例命中期望页码")
    return 0 if passed == total else 1


if __name__ == "__main__":
    raise SystemExit(main())
