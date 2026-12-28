"""Rerank 重排接口封装：DashScope text-rerank API。

职责：
    - 通过 hybrid_retrieve 获取初筛候选；
    - 调用 rerank 模型对 query 与候选正文重新计算相关性分数；
    - 按 rerank 分数重新排序并截断到最终 top_k；
    - 对参数、候选、模型响应做严格校验，并把网络/接口异常包装为 RuntimeError。

结果字段约定：
    - 保留候选原有字段，其中 score 仍是混合检索阶段的 RRF 融合分数；
    - 新增 rerank_score 表示 rerank 模型给出的相关性分数；
    - 新增 original_rank 表示候选进入 rerank 前的 1-based 原始排名；
    - 返回列表按 rerank_score 降序排列，同分时按 original_rank 升序排列。
"""

from __future__ import annotations

import math

import httpx

from app.common.network import create_http_client, prefer_ipv4_enabled
from app.common.validation import (
    validate_non_empty_str,
    validate_positive_int,
)
from app.config import settings
from app.rag.hybrid import hybrid_retrieve

# 连接和读取分开设置：连接慢时尽快失败，读取给足模型重排时间。
RERANK_TIMEOUT = httpx.Timeout(60.0, connect=15.0)


def _build_rerank_endpoint() -> str:
    """读取并校验 Rerank 接口地址。

    返回：
        非空的 Rerank 接口完整 URL。

    异常：
        RuntimeError: 未配置 rerank_base_url。
    """
    base_url = str(settings.rerank_base_url or "").strip()
    if not base_url:
        raise RuntimeError("未配置 rerank_base_url，无法调用 Rerank 接口")
    return base_url


def _resolve_api_key() -> str:
    """解析 Rerank 接口使用的 API Key。

    返回：
        rerank_api_key，若为空则回退到 embed_api_key。

    异常：
        RuntimeError: 两个 Key 都未配置。
    """
    api_key = str(settings.rerank_api_key or "").strip()
    if not api_key:
        api_key = str(settings.embed_api_key or "").strip()
    if not api_key:
        raise RuntimeError(
            "未配置 rerank_api_key 或 embed_api_key，无法调用 Rerank 接口"
        )
    return api_key


def _parse_rerank_response(
    payload: object,
    expected_count: int,
    document_count: int,
) -> list[tuple[int, float]]:
    """解析并校验 Rerank 接口响应。

    参数：
        payload: 接口返回的 JSON 对象。
        expected_count: 本次请求期望返回的结果数量。
        document_count: 本次请求发送的文档数量，用于校验 index 范围。

    返回：
        list[tuple[int, float]]，每项为 (候选下标, 相关性分数)，顺序保持
        响应中的原始顺序，后续由调用方按分数排序。

    异常：
        RuntimeError: 响应结构不合法、返回数量不匹配、index 越界或重复、
            relevance_score 不是有限数值。
    """
    if not isinstance(payload, dict):
        raise RuntimeError("Rerank 接口返回的不是 JSON 对象")

    output = payload.get("output")
    if not isinstance(output, dict):
        raise RuntimeError("Rerank 接口返回缺少 output 对象")

    results = output.get("results")
    if not isinstance(results, list):
        raise RuntimeError("Rerank 接口返回缺少 output.results 列表")

    # 返回数量、下标范围和分数类型都必须严格匹配，防止错位/脏数据进入排序。
    if len(results) != expected_count:
        raise RuntimeError(
            f"Rerank 返回数量不匹配：期望 {expected_count}，实际 {len(results)}"
        )

    parsed_results: list[tuple[int, float]] = []
    seen_indexes: set[int] = set()

    for position, item in enumerate(results):
        if not isinstance(item, dict):
            raise RuntimeError(f"Rerank 返回的第 {position} 条结果不是对象")

        index = item.get("index")
        if (
            not isinstance(index, int)
            or isinstance(index, bool)
            or index < 0
            or index >= document_count
        ):
            raise RuntimeError(f"Rerank 返回的 index 不合法：{index!r}")

        if index in seen_indexes:
            raise RuntimeError(f"Rerank 返回了重复的 index：{index}")
        seen_indexes.add(index)

        relevance_score = item.get("relevance_score")
        if (
            not isinstance(relevance_score, (int, float))
            or isinstance(relevance_score, bool)
        ):
            raise RuntimeError(
                f"Rerank 返回的 relevance_score 不合法：{relevance_score!r}"
            )

        score = float(relevance_score)
        if not math.isfinite(score):
            raise RuntimeError(
                f"Rerank 返回的 relevance_score 不是有限数值：{relevance_score!r}"
            )

        parsed_results.append((index, score))

    return parsed_results


def _request_rerank(
    query: str,
    documents: list[str],
    api_key: str,
    top_k: int,
) -> list[tuple[int, float]]:
    """向 DashScope text-rerank 接口发送一次请求并返回解析结果。

    参数：
        query: 用户查询文本。
        documents: 与有效候选顺序一致的文档文本列表，不能为空。
        api_key: DashScope API Key。
        top_k: 最终需要保留的结果数量。

    返回：
        list[tuple[int, float]]，每项为 (文档下标, relevance_score)。

    异常：
        ValueError: documents 不是非空字符串列表。
        RuntimeError: 未配置模型、HTTP 请求失败、响应不是合法 JSON，
            或响应结构/数量/index/score 校验失败。
    """
    if not isinstance(documents, list) or not documents:
        raise ValueError("documents 必须是非空列表")
    for index, document in enumerate(documents):
        if not isinstance(document, str) or not document.strip():
            raise ValueError(f"第 {index} 条文档必须是非空字符串")

    model = str(settings.rerank_model or "").strip()
    if not model:
        raise RuntimeError("未配置 rerank_model，无法调用 Rerank 接口")

    endpoint = _build_rerank_endpoint()
    # 请求 top_n 不超过实际文档数，避免接口因参数越界报错。
    top_n = min(top_k, len(documents))

    request_payload = {
        "model": model,
        "input": {
            "query": query,
            "documents": documents,
        },
        "parameters": {"top_n": top_n},
    }
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }

    try:
        if prefer_ipv4_enabled(settings):
            # 本机 IPv6 出口异常时走 IPv4 客户端；httpx.post 没有 transport 参数。
            with create_http_client(
                timeout=RERANK_TIMEOUT,
                prefer_ipv4=True,
            ) as client:
                response = client.post(
                    endpoint,
                    headers=headers,
                    json=request_payload,
                )
        else:
            response = httpx.post(
                endpoint,
                headers=headers,
                json=request_payload,
                timeout=RERANK_TIMEOUT,
            )
        response.raise_for_status()
    except httpx.HTTPStatusError as exc:
        # 截取一段响应体，便于定位模型名、配额或参数问题；不包含 API Key。
        status_code = exc.response.status_code
        response_text = exc.response.text[:500]
        raise RuntimeError(
            f"Rerank 请求失败（HTTP {status_code}）：{response_text}"
        ) from exc
    except httpx.HTTPError as exc:
        raise RuntimeError(f"Rerank 请求失败：{exc}") from exc

    try:
        response_payload = response.json()
    except ValueError as exc:
        raise RuntimeError("Rerank 接口返回的不是合法 JSON") from exc

    return _parse_rerank_response(
        payload=response_payload,
        expected_count=top_n,
        document_count=len(documents),
    )


def rerank(
    query: str,
    candidates: list[dict],
    top_k: int = 5,
) -> list[dict]:
    """对候选检索结果调用 rerank 模型重新排序。

    参数：
        query: 用户问题，必须是非空字符串。
        candidates: 混合检索返回的候选结果列表，每项应为字典；
            优先使用候选的 index_text（包含公司名、代码、年份、章节标题的
            Chunk Header）作为重排文档文本；index_text 缺失或为空时回退 text；
            index_text 和 text 都为空或不是字符串的候选会被跳过，不参与重排。
        top_k: 重排后最多返回多少条结果，默认 5。

    返回：
        list[dict]，按 rerank_score 降序排列的结果列表，最多 top_k 条。
        每条结果保留候选原有字段（包括原 RRF 分数 score），并新增：
        - rerank_score: rerank 模型给出的相关性分数；
        - original_rank: 候选在输入列表中的 1-based 原始排名。
        候选为空或全部被过滤时返回空列表，不调用外部接口。

    异常：
        ValueError: query、top_k 或 candidates 不合法，或候选中存在非字典项。
        RuntimeError: 配置缺失、Rerank 请求失败或响应校验失败。
    """
    query = validate_non_empty_str(query, "query")
    top_k = validate_positive_int(top_k, "top_k")
    if not isinstance(candidates, list):
        raise ValueError("candidates 必须是列表")
    if not candidates:
        return []

    # 保存“原始排名 + 候选副本 + 有效文档文本”。
    # 发送给接口的 documents 与这里的有效候选列表一一对应，
    # 接口返回的 index 可以直接定位到同一列表，避免过滤后索引错位。
    valid_candidates: list[tuple[int, dict, str]] = []
    for original_rank, item in enumerate(candidates, start=1):
        if not isinstance(item, dict):
            raise ValueError(f"第 {original_rank} 条候选必须是字典")

        # 优先发送带 Chunk Header 的 index_text，让 rerank 模型也能看到
        # 公司名、股票代码、年份和章节标题；旧候选没有 index_text 时回退 text。
        document_text = item.get("index_text")
        if not isinstance(document_text, str) or not document_text.strip():
            document_text = item.get("text")
        if not isinstance(document_text, str) or not document_text.strip():
            # 没有可用文本无法参与重排；跳过但保留其它候选的原始排名。
            continue

        valid_candidates.append((original_rank, dict(item), document_text))

    if not valid_candidates:
        return []

    api_key = _resolve_api_key()
    documents = [document_text for _, _, document_text in valid_candidates]
    rerank_results = _request_rerank(
        query=query,
        documents=documents,
        api_key=api_key,
        top_k=top_k,
    )

    # 响应 index 指向 valid_candidates 的位置（已跳过空文本候选），不会错位。
    reranked: list[dict] = []
    for index, rerank_score in rerank_results:
        original_rank, candidate, _ = valid_candidates[index]
        result_item = dict(candidate)
        result_item["rerank_score"] = rerank_score
        result_item["original_rank"] = original_rank
        reranked.append(result_item)

    # 分数从高到低；同分时按进入 rerank 前的原始顺序排列，保证结果稳定。
    reranked.sort(key=lambda item: (-item["rerank_score"], item["original_rank"]))
    return reranked[:top_k]


def rerank_retrieve(
    query: str,
    top_k: int = 5,
    candidate_k: int = 20,
    code: str | None = None,
    year: int | None = None,
) -> list[dict]:
    """先执行混合检索召回候选，再进行 rerank 重排。

    参数：
        query: 用户问题，必须是非空字符串。
        top_k: rerank 后最终返回的结果数量，默认 5。
        candidate_k: 混合检索阶段返回的候选数量，也是 dense 和 BM25
            各自召回的候选数量，默认 20。
        code: 可选股票代码，6 位数字；传入后两路召回都只检索该公司。
        year: 可选年报年份，正整数；传入后两路召回都只检索该年度年报。

    返回：
        list[dict]，rerank 重排后的 Top-K 结果，字段见 rerank()。

    异常：
        ValueError: query、top_k、candidate_k 或 year 不合法。
        RuntimeError: 混合检索或 rerank 调用失败。
    """
    query = validate_non_empty_str(query, "query")
    top_k = validate_positive_int(top_k, "top_k")
    candidate_k = validate_positive_int(candidate_k, "candidate_k")
    if year is not None:
        year = validate_positive_int(year, "year")

    # hybrid_retrieve 的 top_k 控制融合后的候选数量：
    # 这里需要拿到 candidate_k 条候选再交给 rerank 精排，而不是直接只要 top_k 条。
    # 混合检索阶段取 candidate_k 条（大于最终 top_k），给 rerank 足够重排空间。
    candidates = hybrid_retrieve(
        query=query,
        top_k=candidate_k,
        candidate_k=candidate_k,
        code=code,
        year=year,
    )
    return rerank(
        query=query,
        candidates=candidates,
        top_k=top_k,
    )
