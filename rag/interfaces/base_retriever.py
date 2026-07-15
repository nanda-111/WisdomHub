"""
WisdomHub — BaseRetriever 抽象接口

定义 RAG 检索器的统一接口。设计原则：
1. 与 ColBERT/ColPali 具体实现解耦
2. 输入输出使用标准的 Document/Chunk/SearchResult
3. 支持搜索引擎的关键操作：索引、搜索、删除
4. 未来可替换为任意向量数据库（FAISS/Milvus/Pinecone）
"""

from abc import ABC, abstractmethod
from typing import List, Optional

from rag.schemas.document import Document
from rag.schemas.chunk import Chunk, SearchResult


class BaseRetriever(ABC):
    """
    检索器抽象基类。

    职责:
    - add_documents: 索引文档
    - search:        执行检索
    - delete:        删除文档

    与旧 BaseRetrieval 的区别:
    - 旧: prepare(dataset: BaseDataset) → 依赖具体数据集
    - 新: add_documents(documents: List[Document]) → 纯数据驱动
    - 旧: find_top_k(dataset) → 结果写回 dataset
    - 新: search(query, top_k) → 返回 List[SearchResult]
    """

    def __init__(self, config: Optional[object] = None):
        """
        Args:
            config: 可选的检索器配置
        """
        self.config = config
        self._retriever_name: str = self.__class__.__name__

    @property
    def name(self) -> str:
        """检索器名称"""
        return self._retriever_name

    @abstractmethod
    def search(
        self,
        query: str,
        top_k: int = 10,
        **kwargs,
    ) -> List[SearchResult]:
        """
        执行语义检索。

        Args:
            query:  查询文本
            top_k:  返回结果数
            **kwargs: 检索器特定参数

        Returns:
            按分数降序排列的 SearchResult 列表

        Raises:
            ValueError: 检索器未初始化时
        """
        ...

    @abstractmethod
    def add_documents(
        self,
        documents: List[Document],
        **kwargs,
    ) -> int:
        """
        索引文档（解析 → 分块 → 嵌入 → 存储）。

        Args:
            documents: 要索引的文档列表
            **kwargs:  索引参数

        Returns:
            成功索引的文档数
        """
        ...

    def delete(
        self,
        document_ids: List[str],
        **kwargs,
    ) -> int:
        """
        从索引中删除文档。

        Args:
            document_ids: 要删除的文档 ID 列表
            **kwargs: 删除参数

        Returns:
            成功删除的文档数
        """
        raise NotImplementedError(
            f"{self.name} 不支持删除操作。"
        )

    def is_ready(self) -> bool:
        """
        检查检索器是否就绪（索引已构建 / 模型已加载）。

        Returns:
            True 如果可立即执行 search()
        """
        return True

    def cleanup(self) -> None:
        """清理资源（GPU 缓存、索引文件等）"""
        pass

    def __repr__(self) -> str:
        return f"<{self.name}>"
