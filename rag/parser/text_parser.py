"""
WisdomHub — 文本解析器

负责: 纯文本文件 → Document

支持:
- .txt 文件
- .md (Markdown) 文件
- 字符串直接解析
"""

import sys
from pathlib import Path
from typing import List, Optional

_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from rag.schemas.document import Document, PageContent
from utils.logger import get_logger

logger = get_logger(__name__)


class TextParser:
    """
    纯文本解析器。

    将文本文件或字符串转换为 Document。
    默认行为: 整个文本作为 1 个 PageContent（不分页）。
    """

    SUPPORTED_EXTENSIONS = {".txt", ".md", ".text", ".rst"}

    def __init__(
        self,
        chars_per_page: int = 5000,
    ):
        """
        Args:
            chars_per_page: 每页最大字符数（用于自动分页）
        """
        self.chars_per_page = chars_per_page

    def parse(
        self,
        text_source: str,
        doc_id: Optional[str] = None,
        is_file: bool = True,
    ) -> Document:
        """
        解析文本为 Document。

        Args:
            text_source: 文本内容 或 文件路径
            doc_id:      文档 ID
            is_file:     True=text_source 是文件路径, False=文本内容

        Returns:
            Document 实例
        """
        if is_file:
            path = Path(text_source)
            if not path.exists():
                raise FileNotFoundError(f"文本文件不存在: {text_source}")

            if doc_id is None:
                doc_id = path.stem

            with open(path, "r", encoding="utf-8") as f:
                content = f.read()

            source = str(path.absolute())
            metadata = {
                "format": path.suffix.lstrip("."),
                "file_size": path.stat().st_size,
            }
        else:
            if doc_id is None:
                doc_id = "text_input"
            content = text_source
            source = "direct_input"
            metadata = {"format": "text"}

        # 按字符数分页
        pages = self._split_to_pages(content)

        return Document(
            id=doc_id,
            content=content,
            pages=pages,
            metadata=metadata,
            source=source,
        )

    def parse_string(self, text: str, doc_id: str = "inline") -> Document:
        """
        解析字符串为 Document（便捷方法）。

        Args:
            text:   文本内容
            doc_id: 文档 ID

        Returns:
            Document 实例
        """
        return self.parse(text, doc_id=doc_id, is_file=False)

    def _split_to_pages(self, content: str) -> List[PageContent]:
        """按字符数将文本分割为页面"""
        pages = []
        start = 0
        page_idx = 0

        while start < len(content):
            end = min(start + self.chars_per_page, len(content))
            page_text = content[start:end]
            pages.append(
                PageContent(
                    page_index=page_idx,
                    text=page_text,
                )
            )
            start = end
            page_idx += 1

        if not pages:
            pages.append(PageContent(page_index=0, text=""))

        return pages
