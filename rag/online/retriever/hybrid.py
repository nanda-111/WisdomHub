"""
WisdomHub — Hybrid Retriever

混合检索器: Dense (语义) + Sparse (关键词) → RRF 融合

流程:
    Query
      │
      ├── DenseRetriever (向量语义)
      │
      ├── SparseRetriever (BM25 关键词)
      │
      └── RRF Fusion → HybridSearchResult

特性:
- 并行执行 Dense + Sparse 检索
- RRF 融合排序
- 统一的 RetrievalResult 输出
"""

from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import Any, List, Optional

_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from rag.online.retriever.base import BaseOnlineRetriever
from rag.online.schemas.retrieval import RetrievalResult, HybridSearchResult
from rag.online.fusion.rrf import rrf_fusion, weighted_rrf_fusion
from utils.logger import get_logger

logger = get_logger(__name__)


class HybridRetriever(BaseOnlineRetriever):
    """
    Hybrid (混合) 检索器。

    同时调用 Dense + Sparse 检索器，RRF 融合结果。

    用法:
        dense = DenseRetriever(embedding_service=emb, indexer=idx)
        sparse = SparseRetriever()
        sparse.add_documents(chunks)

        hybrid = HybridRetriever(dense_retriever=dense, sparse_retriever=sparse)
        results = hybrid.search("员工请假流程", top_k=20)
    """

    def __init__(
        self,
        dense_retriever: Optional[BaseOnlineRetriever] = None,
        sparse_retriever: Optional[BaseOnlineRetriever] = None,
        rrf_k: int = 60,
        dense_weight: float = 0.6,
        sparse_weight: float = 0.4,
        config: Optional[Any] = None,
    ):
        """
        Args:
            dense_retriever:  Dense (向量) 检索器
            sparse_retriever: Sparse (BM25) 检索器
            rrf_k:            RRF 平滑参数 (默认 60)
            dense_weight:     Dense 检索权重 (0-1)
            sparse_weight:    Sparse 检索权重 (0-1)
            config:           额外配置
        """
        super().__init__(config)
        self.dense_retriever = dense_retriever
        self.sparse_retriever = sparse_retriever
        self.rrf_k = rrf_k
        self.dense_weight = dense_weight
        self.sparse_weight = sparse_weight

    # ---- 核心接口 ----

    def search(
        self,
        query: str,
        top_k: int = 20,
        **kwargs,
    ) -> List[RetrievalResult]:
        """
        混合检索 (返回融合后的结果)。

        Args:
            query:   查询文本
            top_k:   返回结果数
            **kwargs:
                dense_top_k:  Dense 检索候选数
                sparse_top_k: Sparse 检索候选数

        Returns:
            RetrievalResult 列表 (RRF 融合后)
        """
        hybrid_result = self.search_hybrid(query, top_k, **kwargs)
        return hybrid_result.best

    def search_hybrid(
        self,
        query: str,
        top_k: int = 20,
        **kwargs,
    ) -> HybridSearchResult:
        """
        混合检索 (返回完整 HybridSearchResult)。

        Args:
            query:   查询文本
            top_k:   返回结果数
            **kwargs:
                dense_top_k:  Dense 检索候选数 (默认 top_k * 2)
                sparse_top_k: Sparse 检索候选数 (默认 top_k * 2)

        Returns:
            HybridSearchResult (含 dense/sparse/fused 结果)
        """
        t_start = time.perf_counter()

        dense_top_k = kwargs.get("dense_top_k", top_k * 2)
        sparse_top_k = kwargs.get("sparse_top_k", top_k * 2)

        logger.info(
            "HybridRetriever: search '%s' (top_k=%d, dense_k=%d, sparse_k=%d)",
            query[:60], top_k, dense_top_k, sparse_top_k,
        )

        dense_results: List[RetrievalResult] = []
        sparse_results: List[RetrievalResult] = []

        # Dense 检索
        if self.dense_retriever and self.dense_retriever.is_ready():
            try:
                dense_results = self.dense_retriever.search(query, top_k=dense_top_k, **kwargs)
            except Exception as e:
                logger.error("Dense 检索失败: %s", e)

        # Sparse 检索
        if self.sparse_retriever and self.sparse_retriever.is_ready():
            try:
                sparse_results = self.sparse_retriever.search(query, top_k=sparse_top_k, **kwargs)
            except Exception as e:
                logger.error("Sparse 检索失败: %s", e)

        # RRF 融合
        if dense_results and sparse_results:
            fused = weighted_rrf_fusion(
                dense_results,
                sparse_results,
                k=self.rrf_k,
                top_k=top_k,
                dense_weight=self.dense_weight,
                sparse_weight=self.sparse_weight,
            )
        elif dense_results:
            fused = dense_results[:top_k]
        elif sparse_results:
            fused = sparse_results[:top_k]
        else:
            fused = []

        elapsed = (time.perf_counter() - t_start) * 1000

        result = HybridSearchResult(
            query=query,
            dense_results=dense_results,
            sparse_results=sparse_results,
            fused_results=fused,
            total_latency_ms=elapsed,
        )

        logger.info(
            "HybridRetriever: dense=%d sparse=%d fused=%d (%.1fms)",
            len(dense_results), len(sparse_results), len(fused), elapsed,
        )

        return result

    def is_ready(self) -> bool:
        return (
            (self.dense_retriever is not None and self.dense_retriever.is_ready())
            or (self.sparse_retriever is not None and self.sparse_retriever.is_ready())
        )
