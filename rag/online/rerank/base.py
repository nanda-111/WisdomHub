"""
WisdomHub — Reranker Interface

检索结果重排序。

职责:
- 接收检索结果列表
- 使用 Cross-encoder 模型重新计算相关性分数
- 返回重排序后的结果

Phase 2: 接口定义 (NoOpReranker 直通)
Phase 3: 加载 BGE-Reranker / Cohere Rerank 模型

用法:
    from rag.online.rerank import NoOpReranker

    reranker = NoOpReranker()
    reranked = reranker.rerank(query, results, top_k=5)
"""

from __future__ import annotations

import sys
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, List, Optional

_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from rag.online.schemas.retrieval import RetrievalResult
from utils.logger import get_logger

logger = get_logger(__name__)


class BaseReranker(ABC):
    """
    Reranker 抽象基类。

    子类必须实现:
    - rerank(): 重排序核心方法

    子类可选实现:
    - is_available(): 模型是否可用
    """

    def __init__(self, config: Optional[Any] = None):
        self.config = config
        self._name = self.__class__.__name__

    @property
    def name(self) -> str:
        return self._name

    @abstractmethod
    def rerank(
        self,
        query: str,
        results: List[RetrievalResult],
        top_k: int = 10,
        **kwargs,
    ) -> List[RetrievalResult]:
        """
        重排序检索结果。

        Args:
            query:   原始查询
            results: 检索结果列表
            top_k:   返回结果数
            **kwargs: 模型特定参数

        Returns:
            重排序后的检索结果列表
        """
        ...

    def is_available(self) -> bool:
        """检查 Reranker 模型是否可用"""
        return True

    def cleanup(self) -> None:
        """清理资源 (GPU 缓存)"""
        pass

    def __repr__(self) -> str:
        return f"<{self.name}>"


class NoOpReranker(BaseReranker):
    """
    空操作 Reranker — Phase 2 默认实现。

    不对检索结果进行重排序，直接返回 Top-K。

    用法:
        reranker = NoOpReranker()
        results = reranker.rerank(query, retrieval_results, top_k=5)
    """

    def rerank(
        self,
        query: str,
        results: List[RetrievalResult],
        top_k: int = 10,
        **kwargs,
    ) -> List[RetrievalResult]:
        """
        直接返回 Top-K 结果 (不重排序)。

        Args:
            query:   查询 (未使用)
            results: 检索结果列表
            top_k:   返回结果数

        Returns:
            前 top_k 个结果
        """
        return results[:top_k]


# ============================================================
# 预留: BGE-Reranker 实现 (Phase 3)
# ============================================================

class BGEReranker(BaseReranker):
    """
    BGE-Reranker (Phase 3 实现)。

    模型: BAAI/bge-reranker-v2-m3
    类型: Cross-encoder
    维度: 输出相关性分数

    用法 (Phase 3):
        reranker = BGEReranker(model_name="BAAI/bge-reranker-v2-m3")
        results = reranker.rerank(query, retrieval_results, top_k=5)
    """

    DEFAULT_MODEL = "BAAI/bge-reranker-v2-m3"

    def __init__(
        self,
        model_name: str = DEFAULT_MODEL,
        device: str = "auto",
        config: Optional[Any] = None,
    ):
        super().__init__(config)
        self.model_name = model_name
        self.device = device
        self._model = None

    def rerank(
        self,
        query: str,
        results: List[RetrievalResult],
        top_k: int = 10,
        **kwargs,
    ) -> List[RetrievalResult]:
        """
        Cross-encoder 重排序。

        Args:
            query:   原始查询
            results: 检索结果列表
            top_k:   返回结果数

        Returns:
            重排序后的结果 (按 cross-encoder 分数降序)
        """
        if not results:
            return []

        if self._model is None:
            self._load_model()

        try:
            # 构建 query-document pairs
            pairs = [[query, r.content] for r in results]

            scores = self._model.compute_score(
                pairs,
                batch_size=kwargs.get("batch_size", 16),
                max_length=kwargs.get("max_length", 512),
            )

            # 按分数排序
            scored = list(zip(results, scores))
            scored.sort(key=lambda x: x[1], reverse=True)

            reranked = []
            for result, score in scored[:top_k]:
                reranked.append(
                    RetrievalResult(
                        chunk_id=result.chunk_id,
                        document_id=result.document_id,
                        content=result.content,
                        score=float(score),
                        source_type="reranked",
                        page_index=result.page_index,
                        metadata={
                            **result.metadata,
                            "rerank_score": float(score),
                            "reranker": self.model_name,
                        },
                        embedding=result.embedding,
                    )
                )

            logger.info("BGEReranker: %d → %d results", len(results), len(reranked))
            return reranked

        except Exception as e:
            logger.error("BGEReranker 失败: %s, 回退到 NoOp", e)
            return NoOpReranker().rerank(query, results, top_k)

    def _load_model(self):
        """惰性加载模型"""
        try:
            from sentence_transformers import CrossEncoder
            from utils.device import is_cuda_available

            device = self.device
            if device == "auto":
                device = "cuda" if is_cuda_available() else "cpu"

            self._model = CrossEncoder(
                self.model_name,
                device=device,
            )
            logger.info("BGEReranker: 模型已加载 %s (device=%s)", self.model_name, device)
        except ImportError:
            raise ImportError("sentence-transformers 未安装。pip install sentence-transformers")

    def is_available(self) -> bool:
        try:
            import sentence_transformers
            return True
        except ImportError:
            return False
