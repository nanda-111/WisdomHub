"""
WisdomHub — Multimodal Retriever

多模态混合检索器。

流程:
    Query → Classifier → Text Retriever / Image Retriever → Fusion → Reranker

支持:
- 文本查询 → Text (Dense + Sparse) 检索
- 图片查询 → Image Vector 检索
- 混合查询 → Text + Image 两路融合
"""

from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import Any, List, Optional

_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from rag.online.schemas.retrieval import RetrievalResult
from rag.online.retriever.base import BaseOnlineRetriever
from rag.online.fusion.rrf import rrf_fusion
from utils.logger import get_logger

logger = get_logger(__name__)


class MultimodalRetriever(BaseOnlineRetriever):
    """
    多模态混合检索器。

    自动选择:
    - 文本查询 → TextRetriever (Dense + Sparse)
    - 图片查询 → Image Vector Search
    - 混合查询 → Text + Image 两路融合

    用法:
        retriever = MultimodalRetriever(
            text_retriever=hybrid_text_retriever,
            image_embedding=clip_service,
            milvus_client=milvus,
        )
        results = retriever.search("分析这个图片和文档", top_k=10)
    """

    def __init__(
        self,
        text_retriever: Optional[Any] = None,
        image_embedding: Optional[Any] = None,
        milvus_client: Optional[Any] = None,
        image_search_collection: str = "multimodal_chunks",
        config: Optional[Any] = None,
    ):
        super().__init__(config)
        self.text_retriever = text_retriever
        self.image_embedding = image_embedding
        self.milvus_client = milvus_client
        self.image_collection = image_search_collection

    def search(
        self,
        query: str,
        top_k: int = 20,
        **kwargs,
    ) -> List[RetrievalResult]:
        """
        多模态检索。

        Args:
            query:   查询文本
            top_k:   返回结果数
            **kwargs:
                query_image: 图片查询路径 (触发视觉检索)
                mode:        text / image / hybrid

        Returns:
            检索结果列表
        """
        query_image = kwargs.get("query_image", None)
        mode = kwargs.get("mode", self._infer_mode(query, query_image))

        t_start = time.perf_counter()

        text_results = []
        image_results = []

        # 文本检索
        if mode in ("text", "hybrid") and self.text_retriever:
            try:
                text_top_k = top_k if mode == "text" else top_k // 2
                text_results = self.text_retriever.search(query, top_k=text_top_k, **kwargs)
            except Exception as e:
                logger.error("Text 检索失败: %s", e)

        # 图片检索
        if mode in ("image", "hybrid") and self.image_embedding and self.milvus_client:
            try:
                image_query = query_image or query
                image_results = self._image_search(image_query, top_k // 2)
            except Exception as e:
                logger.error("Image 检索失败: %s", e)

        # 融合
        if text_results and image_results:
            fused = rrf_fusion(text_results, image_results, k=60, top_k=top_k)
            for r in fused:
                r.source_type = "multimodal"
        elif text_results:
            fused = text_results[:top_k]
        else:
            fused = image_results[:top_k]

        elapsed = (time.perf_counter() - t_start) * 1000
        logger.info(
            "Multimodal: text=%d image=%d fused=%d (%.1fms)",
            len(text_results), len(image_results), len(fused), elapsed,
        )
        return fused

    def _image_search(self, query: str, top_k: int) -> List[RetrievalResult]:
        """图像语义搜索"""
        # 使用文本查询 CLIP (图搜文)
        if self.image_embedding:
            import torch
            model = self.image_embedding._model
            processor = self.image_embedding._processor
            if model and processor:
                inputs = processor(text=[query], return_tensors="pt", padding=True, truncation=True)
                if hasattr(model, 'device'):
                    inputs = {k: v.to(model.device) for k, v in inputs.items()}
                with torch.no_grad():
                    query_vector = model.get_text_features(**inputs)
                    query_vector = query_vector / query_vector.norm(dim=-1, keepdim=True)
                query_vec = query_vector[0].cpu().tolist()
            else:
                return []
        else:
            return []

        # Milvus 搜索 image_vector 字段
        if self.milvus_client:
            try:
                raw = self.milvus_client.search(
                    collection_name=self.image_collection,
                    query_vector=query_vec,
                    top_k=top_k,
                    output_fields=["id", "document_id", "type", "content", "metadata"],
                )
                return [
                    RetrievalResult(
                        chunk_id=r["id"],
                        document_id=r.get("document_id", ""),
                        content=r.get("content", ""),
                        score=r.get("score", 0.0),
                        source_type="image",
                        metadata=r.get("metadata", {}),
                    )
                    for r in raw
                ]
            except Exception:
                return []
        return []

    def _infer_mode(self, query: str, query_image: Optional[str]) -> str:
        """推断检索模式"""
        if query_image:
            return "hybrid"

        image_keywords = ["图片", "图", "图表", "看图", "照片", "图像", "image", "picture", "chart", "figure", "diagram"]
        if any(kw in query.lower() for kw in image_keywords):
            return "hybrid"

        return "text"

    def is_ready(self) -> bool:
        return self.text_retriever is not None or self.image_embedding is not None
