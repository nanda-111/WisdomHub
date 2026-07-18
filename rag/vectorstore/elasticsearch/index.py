"""
WisdomHub — Elasticsearch Index Manager

索引管理: 创建 / 删除 / Mapping 定义。

Mapping:
    id:           keyword
    document_id:  keyword
    content:      text (ik_max_word / standard)
    metadata:     object
    created_at:   date
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from utils.logger import get_logger

logger = get_logger(__name__)


class ESIndex:
    """
    Elasticsearch 索引管理器。

    用法:
        ESIndex.create(es_client, "knowledge_chunks")
        ESIndex.index_documents(es_client, "knowledge_chunks", docs)
        ESIndex.delete(es_client, "knowledge_chunks", ["id1", "id2"])
    """

    # 默认 Mapping (text 字段用于 BM25)
    DEFAULT_MAPPING = {
        "settings": {
            "number_of_shards": 3,
            "number_of_replicas": 1,
            "analysis": {
                "analyzer": {
                    "zh_analyzer": {
                        "type": "standard",  # 默认 (IK 需要插件)
                    }
                }
            },
        },
        "mappings": {
            "properties": {
                "id":            {"type": "keyword"},
                "document_id":   {"type": "keyword"},
                "chunk_index":   {"type": "integer"},
                "content": {
                    "type": "text",
                    "analyzer": "zh_analyzer",
                    "search_analyzer": "zh_analyzer",
                },
                "metadata":      {"type": "object", "enabled": True},
                "created_at":    {"type": "date"},
            }
        },
    }

    @classmethod
    def create(
        cls,
        client,
        index_name: str = "knowledge_chunks",
        mapping: Optional[Dict] = None,
        **kwargs,
    ) -> bool:
        """
        创建索引 (如已存在则跳过)。

        Args:
            client:     ESClient 实例
            index_name: 索引名称
            mapping:    自定义 Mapping

        Returns:
            True 如果成功
        """
        try:
            es = client.es
            if not es:
                return False

            if es.indices.exists(index=index_name):
                logger.info("ES 索引已存在: %s", index_name)
                return True

            m = mapping or cls.DEFAULT_MAPPING
            es.indices.create(index=index_name, body=m)
            logger.info("ES 索引已创建: %s", index_name)
            return True

        except Exception as e:
            logger.error("ES 索引创建失败: %s (%s)", index_name, e)
            return False

    @classmethod
    def index_documents(
        cls,
        client,
        index_name: str,
        documents: List[Dict[str, Any]],
        **kwargs,
    ) -> int:
        """
        批量索引文档。

        Args:
            client:     ESClient
            index_name: 索引名称
            documents:  [{"id":..., "content":..., ...}, ...]

        Returns:
            成功索引数量
        """
        if not documents:
            return 0

        try:
            es = client.es
            if not es:
                return 0

            from elasticsearch.helpers import bulk

            actions = [
                {
                    "_index": index_name,
                    "_id": doc.get("id", ""),
                    "_source": {
                        "id": doc.get("id", ""),
                        "document_id": doc.get("document_id", ""),
                        "chunk_index": doc.get("chunk_index", 0),
                        "content": doc.get("content", ""),
                        "metadata": doc.get("metadata", {}),
                        "created_at": doc.get("created_at", ""),
                    },
                }
                for doc in documents
            ]

            success, errors = bulk(es, actions, raise_on_error=False)
            if errors:
                logger.warning("ES 索引部分失败: %d errors", len(errors))

            logger.info("ES: 索引 %d docs → %s", success, index_name)
            return success

        except Exception as e:
            logger.error("ES 索引失败: %s", e)
            return 0

    @classmethod
    def delete_by_id(
        cls,
        client,
        index_name: str,
        doc_ids: List[str],
    ) -> int:
        """按 ID 删除文档"""
        if not doc_ids:
            return 0

        try:
            es = client.es
            if not es:
                return 0

            body = {"query": {"terms": {"id": doc_ids}}}
            result = es.delete_by_query(index=index_name, body=body)
            deleted = result.get("deleted", 0)
            logger.info("ES: 删除 %d docs → %s", deleted, index_name)
            return deleted

        except Exception as e:
            logger.error("ES 删除失败: %s", e)
            return 0

    @classmethod
    def delete_index(cls, client, index_name: str) -> bool:
        """删除整个索引"""
        try:
            es = client.es
            if es and es.indices.exists(index=index_name):
                es.indices.delete(index=index_name)
                logger.info("ES 索引已删除: %s", index_name)
            return True
        except Exception as e:
            logger.error("ES 删除索引失败: %s", e)
            return False
