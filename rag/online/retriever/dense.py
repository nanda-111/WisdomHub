"""
WisdomHub — Dense Retriever

向量语义检索器。

流程:
    Query → EmbeddingService → Vector → Milvus Search → RetrievalResult[]

依赖:
- EmbeddingService (Phase 1): 文本向量化
- MilvusIndexer (Phase 1): 向量相似搜索

注意:
- 禁止重新加载 Embedding 模型 (使用 Phase 1 统一服务)
- Milvus 不可用时降级为空结果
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
from rag.online.schemas.retrieval import RetrievalResult
from utils.logger import get_logger

logger = get_logger(__name__)


class DenseRetriever(BaseOnlineRetriever):
    """
    Dense (向量语义) 检索器。

    使用 Milvus 进行向量相似搜索。

    用法:
        from rag.offline.embedding import BGEEmbedding
        from rag.offline.indexer import MilvusIndexer

        embedding = BGEEmbedding()
        indexer = MilvusIndexer(uri="./data/milvus.db")

        retriever = DenseRetriever(embedding_service=embedding, indexer=indexer)
        results = retriever.search("什么是机器学习？", top_k=10)
    """

    def __init__(
        self,
        embedding_service: Optional[Any] = None,
        indexer: Optional[Any] = None,
        collection_name: str = "knowledge_chunks",
        top_k: int = 10,
        config: Optional[Any] = None,
    ):
        """
        Args:
            embedding_service: BaseEmbedding 实例 (Phase 1 BGEEmbedding)
            indexer:           BaseIndexer 实例 (Phase 1 MilvusIndexer)
            collection_name:   Milvus Collection 名称
            top_k:             默认返回结果数
            config:            额外配置
        """
        super().__init__(config)
        self.embedding_service = embedding_service
        self.indexer = indexer
        self.collection_name = collection_name
        self.default_top_k = top_k

    # ---- 核心接口 ----

    def search(
        self,
        query: str,
        top_k: int = 10,
        **kwargs,
    ) -> List[RetrievalResult]:
        """
        向量语义检索。

        Args:
            query:   查询文本
            top_k:   返回结果数
            **kwargs:
                collection:  覆盖 Collection 名称
                filters:     元数据过滤条件
                nprobe:      Milvus 探测参数

        Returns:
            RetrievalResult 列表
        """
        if not query or not query.strip():
            return []

        collection = kwargs.get("collection", self.collection_name)
        filters = kwargs.get("filters", {})

        logger.info("DenseRetriever: search '%s' (top_k=%d)", query[:60], top_k)

        # Step 1: 向量化查询
        if self.embedding_service is None:
            logger.warning("DenseRetriever: 未配置 embedding_service")
            return []

        try:
            query_vector = self.embedding_service.encode(query)
        except Exception as e:
            logger.error("DenseRetriever: 向量化失败: %s", e)
            return []

        # Step 2: Milvus 向量搜索
        if self.indexer is None:
            logger.warning("DenseRetriever: 未配置 indexer，返回空结果")
            return []

        try:
            raw_results = self._search_milvus(
                query_vector, top_k, collection, filters,
            )
        except Exception as e:
            logger.error("DenseRetriever: Milvus 搜索失败: %s", e)
            return []

        # Step 3: 转换为 RetrievalResult
        results = []
        for item in raw_results:
            results.append(
                RetrievalResult(
                    chunk_id=str(item.get("id", "")),
                    document_id=str(item.get("document_id", "")),
                    content=str(item.get("content", "")),
                    score=float(item.get("score", item.get("distance", 0.0))),
                    source_type="dense",
                    metadata=item.get("metadata", {}),
                    embedding=query_vector,
                )
            )

        logger.info("DenseRetriever: 找到 %d 结果", len(results))
        return results

    # ---- 内部 ----

    def _search_milvus(
        self,
        query_vector: List[float],
        top_k: int,
        collection_name: str,
        filters: Optional[dict] = None,
    ) -> List[dict]:
        """通过 Milvus 执行向量搜索"""
        if not self.indexer.collection_exists(collection_name):
            logger.warning("Collection 不存在: %s", collection_name)
            return []

        try:
            from pymilvus import Collection

            collection = Collection(name=collection_name)
            collection.load()

            # 构建搜索参数
            search_params = {
                "metric_type": "COSINE",
                "params": {"nprobe": 16},
            }

            # 构建过滤表达式
            expr = None
            if filters:
                expr_parts = []
                for key, value in filters.items():
                    if isinstance(value, str):
                        expr_parts.append(f'{key} == "{value}"')
                    else:
                        expr_parts.append(f"{key} == {value}")
                expr = " && ".join(expr_parts) if expr_parts else None

            results = collection.search(
                data=[query_vector],
                anns_field="vector",
                param=search_params,
                limit=top_k,
                expr=expr,
                output_fields=["id", "document_id", "content", "metadata"],
            )

            if not results or not results[0]:
                return []

            return [
                {
                    "id": hit.id,
                    "document_id": hit.entity.get("document_id", ""),
                    "content": hit.entity.get("content", ""),
                    "metadata": hit.entity.get("metadata", {}),
                    "score": float(hit.score),
                }
                for hit in results[0]
            ]

        except ImportError:
            logger.debug("pymilvus 未安装，向量搜索不可用")
            return []
        except Exception as e:
            logger.error("Milvus 搜索异常: %s", e)
            return []

    def is_ready(self) -> bool:
        return (
            self.embedding_service is not None
            and self.indexer is not None
            and self.embedding_service.is_available()
        )
