"""探测巨潮资讯公告查询接口。

用途：
1. 确认 AkShare 公告查询函数的参数、返回列和公告时间口径；
2. 从公告详情页链接中解析 announcementId 与 orgId；
3. 通过巨潮原始查询接口确认年报 PDF 的相对路径（adjunctUrl）和完整链接规则。

本脚本只做只读探测：不下载 PDF、不写数据库、不修改生产代码。
"""

from __future__ import annotations

import json
from datetime import datetime, timedelta
from urllib.parse import parse_qs, urljoin, urlparse

import akshare as ak
import httpx
import pandas as pd

# 如需确认 AkShare 是否新增了巨潮相关函数，可临时取消下一行注释：
# print([name for name in dir(ak) if "cninfo" in name.lower()])

# 探测目标：中国神华 2025 年年度报告，披露时间落在 2026 年上半年。
SYMBOL = "601088"
MARKET = "沪深京"
START_DATE = "20260101"
END_DATE = "20260630"
# 巨潮实际标题写作“中国神华2025年度报告”，不一定带“年年度”三个字，
# 因此用可选“年”的正则，兼容“2025年度报告”和“2025年年度报告”两种写法。
TITLE_KEYWORD = r"2025(?:年)?年度报告"
TITLE_DESCRIPTION = "2025年度报告（兼容“2025年年度报告”）"

# 巨潮公告查询接口与静态文件域名。
# 这里只固定接口地址和域名前缀，不固定具体公告的 URL；具体路径由接口返回。
CNINFO_QUERY_URL = "http://www.cninfo.com.cn/new/hisAnnouncement/query"
CNINFO_STATIC_BASE = "http://static.cninfo.com.cn/"
CNINFO_REFERER = (
    "http://www.cninfo.com.cn/new/commonUrl/pageOfSearch?url=disclosure/list/search"
)

# 巨潮接口对浏览器标识有一定要求，带上常用请求头，避免被当成空请求。
HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/124.0.0.0 Safari/537.36"
    ),
    "Referer": CNINFO_REFERER,
    "Origin": "http://www.cninfo.com.cn",
    "X-Requested-With": "XMLHttpRequest",
}

# 原始接口每页 30 条；设置页数上限，防止接口异常时无限翻页。
PAGE_SIZE = 30
MAX_PAGES = 20
REQUEST_TIMEOUT = 15.0


def fetch_announcements() -> pd.DataFrame:
    """查询巨潮公告列表。

    参数：
        无，使用模块级 SYMBOL / MARKET / START_DATE / END_DATE。

    返回：
        pandas.DataFrame，列固定为：
        代码、简称、公告标题、公告时间、公告链接。

    异常：
        AkShare 内部的网络异常、股票代码不存在时的 KeyError 会原样抛出，
        由调用方决定是否终止探测。
    """
    return ak.stock_zh_a_disclosure_report_cninfo(
        symbol=SYMBOL,
        market=MARKET,
        keyword="",
        category="",
        start_date=START_DATE,
        end_date=END_DATE,
    )


def filter_annual_reports(df: pd.DataFrame) -> pd.DataFrame:
    """从公告列表中筛出目标年度报告。

    规则：
    1. 标题包含 TITLE_KEYWORD；
    2. 排除摘要、英文版、更正公告和取消公告，避免同一份年报的附属文件干扰；
    3. 不做“只取第一条”，把所有匹配项都返回，便于观察修订版等情况。

    参数：
        df: fetch_announcements() 返回的公告表。

    返回：
        过滤后的 DataFrame；没有匹配时为空表，列与原表一致。
    """
    if df.empty or "公告标题" not in df.columns:
        return df.iloc[0:0].copy()

    mask = df["公告标题"].str.contains(TITLE_KEYWORD, na=False)
    mask &= ~df["公告标题"].str.contains("摘要|英文|更正|取消", na=False)
    return df[mask].copy()


def parse_detail_url(url: str) -> tuple[str | None, str | None]:
    """从公告详情页 URL 中解析 announcementId 和 orgId。

    巨潮详情页形如：
    http://www.cninfo.com.cn/new/disclosure/detail?stockCode=601088&
    announcementId=...&orgId=...&announcementTime=...

    参数：
        url: AkShare 返回的“公告链接”。

    返回：
        (announcementId, orgId)；缺失的字段返回 None。

    异常：
        URL 格式非法时 urlparse/parse_qs 不会抛异常，只会返回空结果，
        因此调用方需要检查返回值是否为 None。
    """
    query = parse_qs(urlparse(url).query)
    announcement_id = query.get("announcementId", [None])[0]
    org_id = query.get("orgId", [None])[0]
    return announcement_id, org_id


def fetch_raw_announcement(
    code: str,
    org_id: str,
    date_text: str,
    announcement_id: str,
) -> tuple[dict | None, list[dict]]:
    """查询巨潮原始公告接口，按 announcementId 找到目标公告。

    参数：
        code: 股票代码，如 601088。
        org_id: 巨潮机构 ID，从详情页 URL 解析。
        date_text: 公告时间字符串，取前 10 位作为日期。
        announcement_id: 目标公告 ID；兼容逗号分隔的多个 ID。

    返回：
        (目标原始记录, 同日期窗口内的公告列表)。
        目标找不到时第一项为 None，第二项用于打印诊断。

    异常：
        httpx.HTTPError：网络错误、超时或非 2xx 状态码。
        ValueError：接口返回的不是 JSON，或日期格式无法解析。
    """
    day = datetime.strptime(date_text[:10], "%Y-%m-%d").date()
    start_date = (day - timedelta(days=1)).isoformat()
    end_date = (day + timedelta(days=1)).isoformat()
    target_ids = {
        item.strip() for item in str(announcement_id).split(",") if item.strip()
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

    seen_items: list[dict] = []
    total_pages = 1

    for page in range(1, MAX_PAGES + 1):
        payload["pageNum"] = str(page)
        response = httpx.post(
            CNINFO_QUERY_URL,
            data=payload,
            headers=HEADERS,
            timeout=REQUEST_TIMEOUT,
            follow_redirects=True,
        )
        response.raise_for_status()
        data = response.json()

        if not isinstance(data, dict):
            raise ValueError(f"原始接口返回格式不是对象：{type(data).__name__}")

        announcements = data.get("announcements") or []
        if not isinstance(announcements, list):
            raise ValueError("原始接口的 announcements 字段不是列表")

        for item in announcements:
            if not isinstance(item, dict):
                continue
            seen_items.append(item)
            item_id = str(item.get("announcementId", "")).strip()
            if item_id in target_ids:
                return item, seen_items

        if page == 1:
            total_text = str(data.get("totalAnnouncement") or "0").replace(",", "")
            total_count = int(total_text)
            total_pages = max(1, (total_count + PAGE_SIZE - 1) // PAGE_SIZE)
            if total_pages > MAX_PAGES:
                print(
                    f"提示：接口报告 {total_pages} 页，"
                    f"脚本最多检查 {MAX_PAGES} 页。"
                )

        if page >= total_pages:
            break

    return None, seen_items


def build_pdf_url(adjunct_url: str) -> str:
    """把巨潮返回的 PDF 相对路径拼成完整 URL。

    参数：
        adjunct_url: 原始接口中的 adjunctUrl，通常是
            finalpage/YYYY-MM-DD/xxxx.PDF 这样的相对路径。

    返回：
        完整 PDF URL；如果 adjunct_url 本身已是绝对地址，urljoin 会原样返回。
    """
    return urljoin(CNINFO_STATIC_BASE, adjunct_url.lstrip("/"))


def check_pdf_url(url: str) -> None:
    """用 HEAD 请求检查 PDF 链接是否可访问。

    只读取响应头，不下载正文。403/405 等状态只作为提示，
    因为部分静态服务器不允许 HEAD，不能据此判定链接错误。

    参数：
        url: 完整 PDF URL。

    异常：
        httpx.HTTPError：网络错误或超时；由调用方打印后继续。
    """
    response = httpx.head(
        url,
        headers=HEADERS,
        timeout=REQUEST_TIMEOUT,
        follow_redirects=True,
    )
    content_type = response.headers.get("Content-Type", "-")
    content_length = response.headers.get("Content-Length", "-")
    print(
        f"HEAD 检查：status={response.status_code}, "
        f"Content-Type={content_type}, Content-Length={content_length}"
    )
    if response.status_code not in (200, 206):
        print("提示：HEAD 未返回 200/206，可能是服务器限制；以实际下载结果为准。")


def main() -> None:
    """执行探测流程并打印结果。"""
    try:
        df = fetch_announcements()
    except Exception as exc:
        print(f"AkShare 公告查询失败：{exc!r}")
        return

    print(f"接口返回：{df.shape[0]} 行 × {df.shape[1]} 列")
    print(f"列名：{df.columns.tolist()}")
    print("字段类型：")
    print(df.dtypes.to_string())

    if df.empty:
        print("接口返回空表，请检查股票代码、日期范围或接口是否变更。")
        return

    print("前 5 行：")
    print(df.head(5).to_string(index=False))
    print("-" * 100)

    annual_reports = filter_annual_reports(df)
    print(f"标题匹配“{TITLE_DESCRIPTION}”且未被排除的公告：{len(annual_reports)} 条")

    if annual_reports.empty:
        print("没有匹配到目标年报，下面是标题里带“年度/年报”的前 20 条：")
        diagnostic = df[df["公告标题"].str.contains("年度|年报", na=False)]
        print(diagnostic["公告标题"].head(20).to_string(index=False))
        print("可调整 TITLE_KEYWORD 或 START_DATE/END_DATE 后重跑。")
        return

    columns = ["代码", "简称", "公告标题", "公告时间", "公告链接"]
    print(annual_reports[columns].to_string(index=False))
    print("-" * 100)

    for _, row in annual_reports.iterrows():
        code = str(row["代码"])
        title = str(row["公告标题"])
        announce_time = str(row["公告时间"])
        detail_url = str(row["公告链接"])
        announcement_id, org_id = parse_detail_url(detail_url)

        print(f"公告标题：{title}")
        print(f"公告时间：{announce_time}")
        print(f"详情页：{detail_url}")
        print(f"announcementId：{announcement_id}")
        print(f"orgId：{org_id}")

        if not announcement_id or not org_id:
            print("详情页 URL 缺少 announcementId 或 orgId，跳过 PDF 探测。")
            print("-" * 100)
            continue

        try:
            raw_item, seen_items = fetch_raw_announcement(
                code=code,
                org_id=org_id,
                date_text=announce_time,
                announcement_id=announcement_id,
            )
        except (httpx.HTTPError, ValueError) as exc:
            print(f"原始接口查询失败：{exc!r}")
            print("-" * 100)
            continue

        if raw_item is None:
            print(f"原始接口未找到 announcementId={announcement_id} 的记录。")
            print(f"同日期窗口内返回 {len(seen_items)} 条，前 5 条如下：")
            for item in seen_items[:5]:
                print(
                    f"  - {item.get('announcementId')} | "
                    f"{item.get('announcementTitle')} | "
                    f"{item.get('adjunctUrl')}"
                )
            print("-" * 100)
            continue

        print("原始记录字段：")
        for key in (
            "announcementId",
            "secCode",
            "secName",
            "announcementTitle",
            "announcementTime",
            "adjunctUrl",
            "adjunctSize",
            "adjunctType",
        ):
            print(f"  {key}: {raw_item.get(key)}")

        adjunct_url = raw_item.get("adjunctUrl")
        if not adjunct_url:
            print("原始记录没有 adjunctUrl，无法确认 PDF 规则。")
            print("-" * 100)
            continue

        pdf_url = build_pdf_url(str(adjunct_url))
        candidate_url = (
            f"{CNINFO_STATIC_BASE}finalpage/{announce_time[:10]}/{announcement_id}.PDF"
        )
        print(f"PDF 相对路径：{adjunct_url}")
        print(f"PDF 完整链接：{pdf_url}")
        print(f"候选规则链接：{candidate_url}")
        print(f"候选规则与实际一致：{candidate_url == pdf_url}")

        record = {
            "doc_id": str(raw_item.get("announcementId") or announcement_id),
            "code": str(raw_item.get("secCode") or code),
            "title": str(raw_item.get("announcementTitle") or title),
            "date": announce_time[:10],
            "pdf_url": pdf_url,
        }
        print("规范化记录：")
        print(json.dumps(record, ensure_ascii=False, indent=2))

        try:
            check_pdf_url(pdf_url)
        except httpx.HTTPError as exc:
            print(f"HEAD 检查失败：{exc!r}")

        print("-" * 100)


if __name__ == "__main__":
    main()
