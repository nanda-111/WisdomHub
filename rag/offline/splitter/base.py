"""
WisdomHub — BaseSplitter 抽象接口

所有文档分块器必须继承此类。
"""

from abc import ABC, abstractmethod
from typing import Any, List, Optional

from rag.offline.models.document import Document, Chunk


class BaseSplitter(ABC):
    """
    文档分块器抽象基类。

    职责: Document → List[Chunk]

    分块策略:
    - recursive:  递归字符分割 (保留语义边界)
    - semantic:   语义分割 (基于 embedding 相似度断点)
    - page:       按页分割
    - fixed:      固定大小分割
    """

    def __init__(self, config: Optional[Any] = None):
        self.config = config
        self._name = self.__class__.__name__

    @property
    def name(self) -> str:
        return self._name

    @abstractmethod
    def split(self, document: Document, **kwargs) -> List[Chunk]:
        """
        将文档分割为 Chunk 列表。

        Args:
            document: 待分割的 Document
            **kwargs: 分割器特定参数

        Returns:
            Chunk 列表
        """
        ...

    def validate(self, document: Document) -> bool:
        """验证文档是否可分割"""
        return document is not None and not document.is_empty

    def __repr__(self) -> str:
        return f"<{self.name}>"
