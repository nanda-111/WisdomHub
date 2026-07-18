"""
WisdomHub — Multimodal Indexer

多模态文档索引器。

流程:
    MultimodalDocument → Text Embedding + Image Embedding → Milvus Insert

Collection: multimodal_chunks
    字段: id / type / content / image_vector / text_vector / metadata
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from rag.multimodal.models import MultimodalDocument, ModalType
from utils.logger import get_logger

logger = get_logger(__name__)


class MultimodalIndexer:
    """
    多模态文档索引器。

    用法:
        indexer = MultimodalIndexer(
            text_embedding=text_emb,
            image_embedding=image_emb,
            milvus_client=milvus_client,
        )
        count = indexer.insert(multimodal_documents)
    """

    COLLECTION_NAME = "multimodal_chunks"

    def __init__(
        self,
        text_embedding: Optional[Any] = None,
        image_embedding: Optional[Any] = None,
        milvus_client: Optional[Any] = None,
        collection_name: str = COLLECTION_NAME,
        config: Optional[Any] = None,
    ):
        self.text_embedding = text_embedding
        self.image_embedding = image_embedding
        self.milvus_client = milvus_client
        self.collection_name = collection_name

    def create_collection(self, text_dim: int = 1024, image_dim: int = 512) -> bool:
        """创建多模态 Collection"""
        if not self.milvus_client:
            return False

        try:
            from pymilvus import Collection, CollectionSchema, DataType, FieldSchema

            if self.milvus_client.collection_exists(self.collection_name):
                logger.info("Collection 已存在: %s", self.collection_name)
                return True

            fields = [
                FieldSchema(name="id", dtype=DataType.VARCHAR, is_primary=True, max_length=128),
                FieldSchema(name="document_id", dtype=DataType.VARCHAR, max_length=128),
                FieldSchema(name="type", dtype=DataType.VARCHAR, max_length=32),
                FieldSchema(name="content", dtype=DataType.VARCHAR, max_length=65535),
                FieldSchema(name="text_vector", dtype=DataType.FLOAT_VECTOR, dim=text_dim),
                FieldSchema(name="image_vector", dtype=DataType.FLOAT_VECTOR, dim=image_dim),
                FieldSchema(name="metadata", dtype=DataType.JSON),
                FieldSchema(name="created_at", dtype=DataType.INT64),
            ]

            schema = CollectionSchema(fields=fields, description="WisdomHub Multimodal KB")
            col = Collection(name=self.collection_name, schema=schema)

            # 双索引
            col.create_index(field_name="text_vector", index_params={
                "index_type": "IVF_FLAT", "metric_type": "COSINE", "params": {"nlist": 1024},
            })
            col.create_index(field_name="image_vector", index_params={
                "index_type": "IVF_FLAT", "metric_type": "COSINE", "params": {"nlist": 512},
            })
            col.load()

            logger.info("Multimodal Collection 已创建: %s", self.collection_name)
            return True

        except Exception as e:
            logger.error("创建 Multimodal Collection 失败: %s", e)
            return False

    def insert(self, documents: List[MultimodalDocument], **kwargs) -> int:
        """
        批量索引多模态文档。

        Args:
            documents: MultimodalDocument 列表

        Returns:
            成功插入数量
        """
        if not documents:
            return 0

        # 准备数据
        texts_to_encode = []
        images_to_encode = []

        for doc in documents:
            if doc.has_text:
                texts_to_encode.append(doc.text_content or doc.content)
            else:
                texts_to_encode.append("")
            images_to_encode.append(doc.image_path if doc.has_image else None)

        # Text Embedding
        text_vectors = [[0.0]] * len(documents)
        if self.text_embedding:
            try:
                text_vectors = self.text_embedding.encode_batch(texts_to_encode)
            except Exception as e:
                logger.warning("Text Embedding 失败: %s", e)

        # Image Embedding
        image_vectors = [[0.0]] * len(documents)
        valid_images = [img for img in images_to_encode if img]
        if valid_images and self.image_embedding:
            try:
                img_vecs = self.image_embedding.encode_image_batch(valid_images)
                img_idx = 0
                for i, img in enumerate(images_to_encode):
                    if img:
                        image_vectors[i] = img_vecs[img_idx]
                        img_idx += 1
            except Exception as e:
                logger.warning("Image Embedding 失败: %s", e)

        # 插入 Milvus
        if self.milvus_client:
            return self._milvus_insert(documents, text_vectors, image_vectors)

        logger.info("MultimodalIndexer: %d docs prepared (Milvus offline)", len(documents))
        return len(documents)

    def _milvus_insert(
        self,
        documents: List[MultimodalDocument],
        text_vectors: List[List[float]],
        image_vectors: List[List[float]],
    ) -> int:
        """通过 Milvus Client 插入"""
        try:
            ids = [d.id for d in documents]
            payloads = [d.to_milvus_payload() for d in documents]

            # 合并到统一的插入结构
            import json as _json

            data = {
                "id": ids,
                "document_id": [p["document_id"] for p in payloads],
                "type": [p["type"] for p in payloads],
                "content": [p["content"] for p in payloads],
                "text_vector": text_vectors,
                "image_vector": image_vectors,
                "metadata": [_json.dumps(p["metadata"], ensure_ascii=False) for p in payloads],
                "created_at": [int(time.time())] * len(ids),
            }

            from pymilvus import Collection
            col = Collection(name=self.collection_name)
            col.insert(data)
            col.flush()

            logger.info("MultimodalIndexer: 插入 %d docs → %s", len(ids), self.collection_name)
            return len(ids)

        except ImportError:
            logger.debug("pymilvus 未安装")
            return len(documents)
        except Exception as e:
            logger.error("Multimodal 插入失败: %s", e)
            return 0

    def delete_document(self, document_id: str) -> int:
        """删除文档的所有 Chunk"""
        if not self.milvus_client:
            return 0
        return self.milvus_client.delete_by_filter(
            self.collection_name,
            f'document_id == "{document_id}"',
        )
