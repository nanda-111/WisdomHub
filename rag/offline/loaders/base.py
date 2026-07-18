"""
WisdomHub — BaseLoader 抽象接口

所有文档加载器必须继承此类。

设计原则:
1. load() — 核心加载方法，子类必须实现
2. validate() — 文件格式验证
3. 只做加载 + 基础元数据提取，不做解析/清洗/向量化
4. 统一返回 Document 对象
"""

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Optional

from rag.offline.models.document import Document


class BaseLoader(ABC):
    """
    文档加载器抽象基类。

    职责: 读取文件 → 提取原始内容 + 元数据 → 返回 Document

    子类必须实现:
    - load(): 核心加载方法

    子类可选实现:
    - validate(): 文件格式/完整性验证
    - supported_formats(): 返回支持的文件扩展名列表

    用法:
        loader = PDFLoader()
        if loader.validate("document.pdf"):
            doc = loader.load("document.pdf")
            print(doc.title, doc.content_length)
    """

    def __init__(self, config: Optional[Any] = None):
        """
        Args:
            config: 可选的加载器配置 (OmegaConf / dict / Settings)
        """
        self.config = config
        self._name = self.__class__.__name__

    @property
    def name(self) -> str:
        return self._name

    # ---- 抽象方法 ----

    @abstractmethod
    def load(self, source: str, **kwargs) -> Document:
        """
        加载文档。

        Args:
            source:  文件路径或 URL
            **kwargs: 加载器特定参数

        Returns:
            Document 实例 (含原始文本 + 元数据)

        Raises:
            FileNotFoundError: 文件不存在
            ValueError: 格式不支持或文件损坏
        """
        ...

    # ---- 可选方法 ----

    def validate(self, source: str) -> bool:
        """
        验证文件是否可加载。

        基类默认按扩展名判断。

        Args:
            source: 文件路径

        Returns:
            True 如果文件存在且格式受支持
        """
        path = Path(source)
        if not path.exists():
            return False
        ext = path.suffix.lower()
        return ext in self.supported_formats()

    def supported_formats(self) -> set:
        """
        返回支持的文件扩展名集合。

        子类必须覆盖此方法。

        Returns:
            扩展名集合，如 {'.pdf', '.PDF'}
        """
        return set()

    def cleanup(self) -> None:
        """清理加载器资源"""
        pass

    def __repr__(self) -> str:
        return f"<{self.name}>"
