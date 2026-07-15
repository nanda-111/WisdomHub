"""
WisdomHub — Document 数据模型

RAG Pipeline 的基础数据单元，表示一个完整的文档（如 PDF 文件）。

从 mydatasets/base_dataset.py 的 Content dataclass 升级而来：
- 旧: Content(image, image_path, txt) — 单页
- 新: Document(id, content, pages, metadata) — 完整文档
"""

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


@dataclass
class PageContent:
    """
    文档中单页的内容。

    对应旧代码中的 Content dataclass (mydatasets/base_dataset.py:11-14)。
    """

    page_index: int
    """页码 (0-based)"""

    text: str = ""
    """页面文本内容"""

    image_path: Optional[str] = None
    """页面图像文件路径"""

    metadata: Dict[str, Any] = field(default_factory=dict)
    """页面级别元数据 (尺寸, 字体等)"""

    def has_image(self) -> bool:
        """是否有图像"""
        return self.image_path is not None

    def has_text(self) -> bool:
        """是否有文本"""
        return len(self.text.strip()) > 0


@dataclass
class Document:
    """
    RAG Pipeline 的文档单元。

    表示一个完整的文档（PDF 文件、图片集或纯文本），
    后续经过 Splitter 分割为多个 Chunk。

    Attributes:
        id:          文档唯一标识（如文件名/数据库ID）
        content:     文档全文内容（可选，大文档可能不加载全文）
        pages:       按页组织的内容列表
        metadata:    文档级别元数据
        source:      来源路径
    """

    id: str
    """文档唯一标识"""

    content: str = ""
    """文档全文文本（可能为空，按需加载）"""

    pages: List[PageContent] = field(default_factory=list)
    """按页组织的内容"""

    metadata: Dict[str, Any] = field(default_factory=dict)
    """文档元数据:
        - title: 文档标题
        - author: 作者
        - page_count: 总页数
        - file_size: 文件大小
        - format: 文件格式 (pdf/png/txt)
        - created_at: 创建时间
    """

    source: str = ""
    """文档来源路径"""

    @property
    def page_count(self) -> int:
        """文档总页数"""
        return len(self.pages) if self.pages else self.metadata.get("page_count", 0)

    @property
    def full_text(self) -> str:
        """获取文档全部文本"""
        if self.content:
            return self.content
        return "\n".join(page.text for page in self.pages if page.text)

    def get_page(self, index: int) -> Optional[PageContent]:
        """获取指定页"""
        if 0 <= index < len(self.pages):
            return self.pages[index]
        return None

    def get_page_texts(self) -> List[str]:
        """获取所有页面文本"""
        return [page.text for page in self.pages]

    def get_page_image_paths(self) -> List[str]:
        """获取所有页面图像路径"""
        return [page.image_path for page in self.pages if page.image_path]

    def to_dict(self) -> Dict[str, Any]:
        """导出为字典"""
        return {
            "id": self.id,
            "content": self.content[:200] + "..." if len(self.content) > 200 else self.content,
            "page_count": self.page_count,
            "metadata": self.metadata,
            "source": self.source,
        }

    def __repr__(self) -> str:
        return f"Document(id='{self.id}', pages={self.page_count}, source='{self.source}')"
