"""
WisdomHub — Milvus Collection Manager

Collection Schema 定义和管理。

knowledge_chunks Schema:
    id           VARCHAR(128)  PK
    document_id  VARCHAR(128)
    content      VARCHAR(65535)
    vector       FLOAT_VECTOR[1024]
    metadata     JSON
    created_at   INT64

索引:
    IVF_FLAT on vector (metric=COSINE)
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


class MilvusCollection:
    """
    Milvus Collection 管理器。

    负责:
    - Schema 定义
    - Collection 创建/删除
    - 索引创建

    用法:
        MilvusCollection.create(
            name="knowledge_chunks",
            dimension=1024,
            index_type="IVF_FLAT",
            metric_type="COSINE",
        )
    """

    # 标准 Schema 字段
    SCHEMA_FIELDS = [
        ("id",           "VARCHAR",     128,    True),   # 主键
        ("document_id",  "VARCHAR",     128,    False),
        ("content",      "VARCHAR",     65535,  False),
        ("vector",       "FLOAT_VECTOR", None,   False),  # dim 动态指定
        ("metadata",     "JSON",        None,   False),
        ("created_at",   "INT64",       None,   False),
    ]

    @classmethod
    def create(
        cls,
        name: str = "knowledge_chunks",
        dimension: int = 1024,
        description: str = "",
        index_type: str = "IVF_FLAT",
        metric_type: str = "COSINE",
        nlist: int = 1024,
        **kwargs,
    ) -> bool:
        """
        创建 Collection + 索引。

        Args:
            name:        Collection 名称
            dimension:   向量维度
            description: 描述
            index_type:  索引类型 (IVF_FLAT | HNSW | IVF_SQ8)
            metric_type: 距离度量 (COSINE | L2 | IP)
            nlist:       IVF 聚类数

        Returns:
            True 如果创建成功
        """
        try:
            from pymilvus import (
                Collection, CollectionSchema, DataType, FieldSchema, utility,
            )

            # 已存在则跳过
            if utility.has_collection(name):
                logger.info("Collection 已存在: %s", name)

                # 确保索引存在
                col = Collection(name)
                if not col.has_index():
                    cls._create_index(col, index_type, metric_type, nlist)
                col.load()
                return True

            logger.info(
                "创建 Collection: %s (dim=%d, index=%s, metric=%s)",
                name, dimension, index_type, metric_type,
            )

            # 定义字段
            fields = [
                FieldSchema(name="id", dtype=DataType.VARCHAR, is_primary=True, max_length=128),
                FieldSchema(name="document_id", dtype=DataType.VARCHAR, max_length=128),
                FieldSchema(name="content", dtype=DataType.VARCHAR, max_length=65535),
                FieldSchema(name="vector", dtype=DataType.FLOAT_VECTOR, dim=dimension),
                FieldSchema(name="metadata", dtype=DataType.JSON),
                FieldSchema(name="created_at", dtype=DataType.INT64),
            ]

            schema = CollectionSchema(
                fields=fields,
                description=description or f"WisdomHub KB: {name}",
                enable_dynamic_field=True,
            )

            col = Collection(name=name, schema=schema)

            # 创建索引
            cls._create_index(col, index_type, metric_type, nlist)

            # 加载到内存
            col.load()

            logger.info("Collection 创建成功: %s (dim=%d)", name, dimension)
            return True

        except ImportError:
            logger.warning("pymilvus 未安装")
            return False
        except Exception as e:
            logger.error("创建 Collection 失败: %s (%s)", name, e)
            return False

    @classmethod
    def _create_index(
        cls,
        collection,
        index_type: str,
        metric_type: str,
        nlist: int,
    ) -> None:
        """在 vector 字段上创建索引"""
        index_params = {
            "index_type": index_type,
            "metric_type": metric_type,
            "params": {"nlist": nlist},
        }
        collection.create_index(
            field_name="vector",
            index_params=index_params,
            index_name=f"idx_vector_{index_type}",
        )
        logger.info("索引已创建: %s (metric=%s, nlist=%d)", index_type, metric_type, nlist)
