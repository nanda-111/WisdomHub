"""
WisdomHub — Base Vector Store Abstractions

统一向量存储接口。
"""

from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional, Tuple


class BaseVectorStore(ABC):
    """
    向量存储抽象基类 (Dense Retrieval)。

    子类:
    - MilvusStore:  Milvus 向量数据库
    - FAISSStore:   FAISS 本地索引 (备选)
    - ChromaStore:  Chroma 向量数据库 (备选)
    """

    def __init__(self, config: Optional[Any] = None):
        self.config = config
        self._name = self.__class__.__name__

    @property
    def name(self) -> str:
        return self._name

    # ---- 连接管理 ----

    @abstractmethod
    def connect(self, **kwargs) -> bool:
        """建立连接"""
        ...

    @abstractmethod
    def disconnect(self) -> None:
        """断开连接"""
        ...

    @abstractmethod
    def is_connected(self) -> bool:
        """是否已连接"""
        ...

    @abstractmethod
    def health_check(self) -> Dict[str, Any]:
        """健康检查"""
        ...

    # ---- Collection 管理 ----

    @abstractmethod
    def create_collection(
        self, name: str, dimension: int, **kwargs
    ) -> bool:
        """创建 Collection"""
        ...

    @abstractmethod
    def drop_collection(self, name: str) -> bool:
        """删除 Collection"""
        ...

    @abstractmethod
    def collection_exists(self, name: str) -> bool:
        """检查 Collection 是否存在"""
        ...

    # ---- 数据操作 ----

    @abstractmethod
    def insert(
        self,
        collection_name: str,
        vectors: List[List[float]],
        payloads: List[Dict[str, Any]],
        ids: Optional[List[str]] = None,
        **kwargs,
    ) -> List[str]:
        """插入向量 + 元数据"""
        ...

    @abstractmethod
    def delete(
        self,
        collection_name: str,
        ids: List[str],
        **kwargs,
    ) -> int:
        """按 ID 删除"""
        ...

    @abstractmethod
    def delete_by_filter(
        self,
        collection_name: str,
        filter_expr: str,
        **kwargs,
    ) -> int:
        """按条件删除"""
        ...

    # ---- 搜索 ----

    @abstractmethod
    def search(
        self,
        collection_name: str,
        query_vector: List[float],
        top_k: int = 10,
        filter_expr: Optional[str] = None,
        **kwargs,
    ) -> List[Dict[str, Any]]:
        """向量相似搜索"""
        ...


class BaseSparseStore(ABC):
    """
    稀疏检索存储抽象基类 (Sparse/BM25 Retrieval)。

    子类:
    - ElasticsearchStore: ES BM25 索引
    """

    def __init__(self, config: Optional[Any] = None):
        self.config = config
        self._name = self.__class__.__name__

    @property
    def name(self) -> str:
        return self._name

    @abstractmethod
    def connect(self, **kwargs) -> bool:
        """建立连接"""
        ...

    @abstractmethod
    def disconnect(self) -> None:
        """断开连接"""
        ...

    @abstractmethod
    def is_connected(self) -> bool:
        """是否已连接"""
        ...

    @abstractmethod
    def create_index(self, index_name: str, **kwargs) -> bool:
        """创建索引"""
        ...

    @abstractmethod
    def index_documents(
        self, index_name: str, documents: List[Dict[str, Any]], **kwargs
    ) -> int:
        """索引文档"""
        ...

    @abstractmethod
    def search(
        self, index_name: str, query: str, top_k: int = 10, **kwargs
    ) -> List[Dict[str, Any]]:
        """全文搜索 (BM25)"""
        ...

    @abstractmethod
    def delete_by_id(self, index_name: str, doc_ids: List[str]) -> int:
        """按 ID 删除"""
        ...
