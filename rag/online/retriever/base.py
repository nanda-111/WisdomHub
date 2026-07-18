"""
WisdomHub — BaseOnlineRetriever 抽象接口

所有在线检索器必须继承此类。
"""

from abc import ABC, abstractmethod
from typing import Any, List, Optional

from rag.online.schemas.retrieval import RetrievalResult


class BaseOnlineRetriever(ABC):
    """
    在线检索器抽象基类。

    职责: query → 检索 → List[RetrievalResult]

    子类:
    - DenseRetriever:  向量语义检索
    - SparseRetriever: 关键词检索 (BM25)
    - HybridRetriever: 混合检索
    """

    def __init__(self, config: Optional[Any] = None):
        self.config = config
        self._name = self.__class__.__name__

    @property
    def name(self) -> str:
        return self._name

    @abstractmethod
    def search(
        self,
        query: str,
        top_k: int = 10,
        **kwargs,
    ) -> List[RetrievalResult]:
        """
        执行检索。

        Args:
            query:  查询文本
            top_k:  返回结果数
            **kwargs: 检索器特定参数

        Returns:
            RetrievalResult 列表 (按 score 降序)
        """
        ...

    def is_ready(self) -> bool:
        """检查检索器是否就绪"""
        return True

    def cleanup(self) -> None:
        """清理资源"""
        pass

    def __repr__(self) -> str:
        return f"<{self.name}>"
