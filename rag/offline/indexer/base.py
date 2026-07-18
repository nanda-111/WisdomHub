"""
WisdomHub — BaseIndexer 抽象接口

所有向量索引器必须继承此类。

支持:
- Milvus (生产)
- FAISS (本地开发)
- Chroma (轻量级)
"""

from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional

from rag.offline.models.document import Chunk


class BaseIndexer(ABC):
    """
    向量索引器抽象基类。

    职责:
    - create_collection(): 创建索引集合
    - insert_chunks():     批量插入 Chunk
    - delete_document():   删除文档的所有 Chunk
    - update_document():   更新文档 (先删后插)
    - search():            向量检索 (Phase 2 在线检索使用)
    """

    def __init__(self, config: Optional[Any] = None):
        self.config = config
        self._name = self.__class__.__name__

    @property
    def name(self) -> str:
        return self._name

    @abstractmethod
    def create_collection(self, collection_name: str, dimension: int, **kwargs) -> bool:
        """
        创建 Collection。

        Args:
            collection_name: Collection 名称
            dimension:       向量维度
            **kwargs:        索引参数

        Returns:
            True 如果创建成功
        """
        ...

    @abstractmethod
    def insert_chunks(
        self,
        chunks: List[Chunk],
        collection_name: str = "knowledge_chunks",
        **kwargs,
    ) -> int:
        """
        批量插入 Chunk。

        Args:
            chunks:          Chunk 列表 (必须已填充 embedding)
            collection_name: 目标 Collection
            **kwargs:        插入参数

        Returns:
            成功插入的数量
        """
        ...

    @abstractmethod
    def delete_document(self, document_id: str, collection_name: str = "knowledge_chunks", **kwargs) -> int:
        """
        删除文档的所有 Chunk。

        Args:
            document_id:     文档 ID
            collection_name: Collection 名称
            **kwargs:        删除参数

        Returns:
            删除的数量
        """
        ...

    def update_document(
        self,
        document_id: str,
        chunks: List[Chunk],
        collection_name: str = "knowledge_chunks",
        **kwargs,
    ) -> int:
        """
        更新文档 (先删除旧 Chunk，再插入新 Chunk)。

        Args:
            document_id:     文档 ID
            chunks:          新的 Chunk 列表
            collection_name: Collection 名称
            **kwargs:        参数

        Returns:
            插入的数量
        """
        self.delete_document(document_id, collection_name, **kwargs)
        return self.insert_chunks(chunks, collection_name, **kwargs)

    @abstractmethod
    def collection_exists(self, collection_name: str) -> bool:
        """
        检查 Collection 是否存在。

        Args:
            collection_name: Collection 名称

        Returns:
            True 如果存在
        """
        ...

    @abstractmethod
    def drop_collection(self, collection_name: str) -> bool:
        """删除 Collection"""
        ...

    def cleanup(self) -> None:
        """清理连接"""
        pass

    def __repr__(self) -> str:
        return f"<{self.name}>"
