"""巨潮年报公告查询：按股票代码和年度定位年报 PDF。

数据流：
    股票代码 + 年度
      -> AkShare 公告查询接口获取公告列表
      -> 过滤目标年度报告（排除摘要、英文版、更正、取消）
      -> 从详情页链接解析 announcementId / orgId
      -> 调巨潮原始查询接口获取 adjunctUrl
      -> 拼出 PDF 完整 URL

本模块只负责查询和整理元数据，不下载文件；
下载与 sidecar 写入交给 app.data.disclosures.download_annual_report_pdf()。
"""

from __future__ import annotations

import re
from datetime import datetime, timedelta
from urllib.parse import parse_qs, urljoin, urlparse

import httpx

# 巨潮公告查询接口与静态文件域名。
CNINFO_QUERY_URL = "http://www.cninfo.com.cn/new/hisAnnouncement/query"
CNINFO_STATIC_BASE = "http://static.cninfo.com.cn/"
CNINFO_REFERER = (
    "http://www.cninfo.com.cn/new/commonUrl/pageOfSearch"
    "?url=disclosure/list/search"
)

# 巨潮接口对浏览器标识有一定要求，这里与探测脚本保持一致。
CNINFO_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/124.0.0.0 Safari/537.36"
    ),
    "Referer": CNINFO_REFERER,
    "Origin": "http://www.cninfo.com.cn",
    "X-Requested-With": "XMLHttpRequest",
}

# 原始接口每页 30 条；限制最大页数，避免接口异常时无限翻页。
PAGE_SIZE = 30
MAX_PAGES = 20
REQUEST_TIMEOUT = 15.0


def parse_detail_url(url: str) -> tuple[str | None, str | None]:
    """从巨潮公告详情页 URL 中解析 announcementId 和 orgId。

    参数：
        url: AkShare 返回的“公告链接”，形如：
            http://www.cninfo.com.cn/new/disclosure/detail?stockCode=601088&
            announcementId=...&orgId=...&announcementTime=...

    返回：
        (announcementId, orgId)；缺失的字段返回 None。

    异常：
        URL 格式非法时 urlparse/parse_qs 不会抛异常，只会返回空结果，
        因此调用方需要检查返回值是否为 None。
    """
    query = parse_qs(urlparse(str(url)).query)
    announcement_id = query.get("announcementId", [None])[0]
    org_id = query.get("orgId", [None])[0]
    return announcement_id, org_id


def build_pdf_url(adjunct_url: str) -> str:
    """把巨潮返回的 PDF 相对路径拼成完整 URL。

    参数：
        adjunct_url: 原始接口中的 adjunctUrl，通常是
            finalpage/YYYY-MM-DD/xxxx.PDF 这样的相对路径。

    返回：
        完整 PDF URL；如果 adjunct_url 本身已是绝对地址，urljoin 会原样返回。
    """
    return urljoin(CNINFO_STATIC_BASE, str(adjunct_url).lstrip("/"))


def _fetch_announcement_records(
    code: str,
    market: str,
    start_date: str,
    end_date: str,
) -> list[dict]:
    """查询指定股票在日期范围内的公告列表。

    参数：
        code: 6 位股票代码。
        market: AkShare 市场参数，默认“沪深京”。
        start_date: 起始日期，格式 YYYYMMDD。
        end_date: 结束日期，格式 YYYYMMDD。

    返回：
        list[dict]，每行包含代码、简称、公告标题、公告时间、公告链接。

    异常：
        AkShare 或底层网络异常会原样抛出，由调用方决定是否继续。
    """
    # 延迟导入 AkShare，避免未使用查询功能时承担其初始化开销。
    import akshare as ak

    df = ak.stock_zh_a_disclosure_report_cninfo(
        symbol=code,
        market=market,
        keyword="",
        category="",
        start_date=start_date,
        end_date=end_date,
    )
    if df is None or getattr(df, "empty", True):
        return []
    return df.to_dict("records")


def _select_annual_report(
    records: list[dict],
    code: str,
    year: int,
) -> dict:
    """从公告列表里选出目标年度的年度报告。

    规则：
        1. 标题包含 `{year}年度报告`，兼容 `{year}年年度报告` 和空格写法；
        2. 排除摘要、英文版、更正、取消公告；
        3. 有多条匹配时取第一条，由调用方在日志中观察即可。

    参数：
        records: _fetch_announcement_records() 返回的公告记录列表。
        code: 股票代码，用于错误信息。
        year: 年报所属年度，例如 2025。

    返回：
        选中的公告记录 dict。

    异常：
        ValueError: 没有匹配的年报公告。
    """
    title_pattern = re.compile(rf"{year}\s*年?\s*年度报告")
    exclude_pattern = re.compile(r"摘要|英文|更正|取消")

    matches: list[dict] = []
    for record in records:
        title = str(record.get("公告标题") or "")
        if not title_pattern.search(title):
            continue
        if exclude_pattern.search(title):
            continue
        matches.append(record)

    if not matches:
        raise ValueError(f"未找到 {code} {year} 年年度报告公告")

    return matches[0]


def _fetch_raw_announcement(
    code: str,
    org_id: str,
    date_text: str,
    announcement_id: str,
) -> dict | None:
    """查询巨潮原始公告接口，按 announcementId 找到目标公告。

    参数：
        code: 股票代码，如 601088。
        org_id: 巨潮机构 ID，从详情页 URL 解析。
        date_text: 公告时间字符串，取前 10 位作为日期。
        announcement_id: 目标公告 ID，兼容逗号分隔的多个 ID。

    返回：
        目标原始记录 dict；找不到时返回 None。

    异常：
        httpx.HTTPError: 网络错误、超时或非 2xx 状态码。
        ValueError: 接口返回的不是 JSON，或日期格式无法解析。
    """
    day = datetime.strptime(str(date_text)[:10], "%Y-%m-%d").date()
    start_date = (day - timedelta(days=1)).isoformat()
    end_date = (day + timedelta(days=1)).isoformat()
    target_ids = {
        item.strip()
        for item in str(announcement_id).split(",")
        if item.strip()
    }

    # 参数与 AkShare 内部请求保持一致；column="szse" 对应沪深京市场。
    payload = {
        "pageNum": "1",
        "pageSize": str(PAGE_SIZE),
        "column": "szse",
        "tabName": "fulltext",
        "plate": "",
        "stock": f"{code},{org_id}",
        "searchkey": "",
        "secid": "",
        "category": "",
        "trade": "",
        "seDate": f"{start_date}~{end_date}",
        "sortName": "",
        "sortType": "",
        "isHLtitle": "true",
    }

    total_pages = 1
    for page in range(1, MAX_PAGES + 1):
        payload["pageNum"] = str(page)
        response = httpx.post(
            CNINFO_QUERY_URL,
            data=payload,
            headers=CNINFO_HEADERS,
            timeout=REQUEST_TIMEOUT,
            follow_redirects=True,
        )
        response.raise_for_status()
        data = response.json()

        if not isinstance(data, dict):
            raise ValueError(
                f"原始接口返回格式不是对象：{type(data).__name__}"
            )

        announcements = data.get("announcements") or []
        if not isinstance(announcements, list):
            raise ValueError("原始接口的 announcements 字段不是列表")

        for item in announcements:
            if not isinstance(item, dict):
                continue
            item_id = str(item.get("announcementId", "")).strip()
            if item_id in target_ids:
                return item

        if page == 1:
            total_text = str(data.get("totalAnnouncement") or "0").replace(",", "")
            try:
                total_count = int(total_text)
            except ValueError:
                total_count = 0
            total_pages = max(1, (total_count + PAGE_SIZE - 1) // PAGE_SIZE)

        if page >= total_pages:
            break

    return None


def find_annual_report(
    code: str,
    year: int,
    market: str = "沪深京",
) -> dict:
    """按股票代码和年度查找年报公告，并返回下载所需元数据。

    参数：
        code: 6 位股票代码，如 601088。
        year: 年报所属年度，如 2025。
        market: AkShare 市场参数，默认“沪深京”。

    返回：
        dict，字段包括：
            doc_id: 巨潮公告 ID；
            code: 6 位股票代码；
            company_name: 公司简称（如“中国神华”）；
            report_year: 年报所属年度（如 2025）；
            title: 年报标题；
            publish_date: 公告日期 YYYY-MM-DD；
            pdf_url: PDF 完整 URL。

    异常：
        ValueError: 股票代码、年度非法，未找到年报/PDF 链接，
            或公告记录缺少公司简称。
        httpx.HTTPError: 查询巨潮接口失败。
        AkShare 内部异常: 公告查询失败。
    """
    code_text = str(code).strip()
    if not re.fullmatch(r"\d{6}", code_text):
        raise ValueError(f"股票代码必须是 6 位数字，收到：{code_text!r}")
    if not isinstance(year, int) or year <= 0:
        raise ValueError(f"年度必须是正整数，收到：{year!r}")

    # 年报在次年 1–6 月披露，例如 2025 年度报告在 2026 年上半年披露。
    start_date = f"{year + 1}0101"
    end_date = f"{year + 1}0630"

    records = _fetch_announcement_records(
        code=code_text,
        market=market,
        start_date=start_date,
        end_date=end_date,
    )
    selected = _select_annual_report(records, code_text, year)

    title = str(selected.get("公告标题") or "").strip()
    announce_time = str(selected.get("公告时间") or "").strip()
    detail_url = str(selected.get("公告链接") or "").strip()
    if not title:
        raise ValueError(f"{code_text} 年报公告缺少标题")
    if not announce_time:
        raise ValueError(f"{code_text} 年报公告缺少公告时间")
    if not detail_url:
        raise ValueError(f"{code_text} 年报公告缺少详情页链接")

    announcement_id, org_id = parse_detail_url(detail_url)
    if not announcement_id or not org_id:
        raise ValueError(
            f"{code_text} 详情页缺少 announcementId 或 orgId：{detail_url}"
        )

    raw_item = _fetch_raw_announcement(
        code=str(selected.get("代码") or code_text),
        org_id=org_id,
        date_text=announce_time,
        announcement_id=announcement_id,
    )
    if raw_item is None:
        raise ValueError(
            f"{code_text} 原始接口未找到 announcementId={announcement_id} 的记录"
        )

    adjunct_url = raw_item.get("adjunctUrl")
    if not adjunct_url:
        raise ValueError(
            f"{code_text} 原始记录缺少 adjunctUrl，无法定位 PDF"
        )

    # 公告查询记录的“简称”是公司简称，用于构造 Chunk Header；原始接口的
    # secName 作为兜底，避免不同接口字段名差异导致公司名丢失。
    company_name = str(
        selected.get("简称")
        or selected.get("证券简称")
        or raw_item.get("secName")
        or ""
    ).strip()
    if not company_name:
        raise ValueError(f"{code_text} 年报公告缺少公司简称")

    return {
        "doc_id": str(raw_item.get("announcementId") or announcement_id),
        "code": code_text,
        "company_name": company_name,
        "report_year": year,
        "title": title,
        "publish_date": announce_time[:10],
        "pdf_url": build_pdf_url(str(adjunct_url)),
    }
