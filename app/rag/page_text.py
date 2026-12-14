from dataclasses import dataclass, asdict

@dataclass
class Page:
    """表示 PDF 中的一页"""
    page: int    # 页码
    text: str    # 文本内容

    def to_dict(self) -> dict:
        return asdict(self)