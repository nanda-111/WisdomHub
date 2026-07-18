"""
WisdomHub — BaseParser 抽象接口

所有文档解析器必须继承此类。
"""

from abc import ABC, abstractmethod
from typing import Any, Optional

from rag.offline.models.document import Document


class BaseParser(ABC):
    """
    文档解析器抽象基类。

    职责: Document (原始) → Document (结构化)

    子类可以执行:
    - 章节识别
    - 目录提取
    - OCR 文本提取
    - 公式/表格结构化

    子类不可执行:
    - 文件 I/O (Loader 的职责)
    - Embedding (Embedding 服务的职责)
    """

    def __init__(self, config: Optional[Any] = None):
        self.config = config
        self._name = self.__class__.__name__

    @property
    def name(self) -> str:
        return self._name

    @abstractmethod
    def parse(self, document: Document, **kwargs) -> Document:
        """
        解析文档。

        Args:
            document: 原始 Document
            **kwargs: 解析器特定参数

        Returns:
            结构化后的 Document (增强 metadata + sections)
        """
        ...

    def validate(self, document: Document) -> bool:
        """验证文档是否可解析"""
        return document is not None and not document.is_empty

    def __repr__(self) -> str:
        return f"<{self.name}>"
