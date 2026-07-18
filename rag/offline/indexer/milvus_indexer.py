"""
WisdomHub — Milvus Indexer

Milvus 向量索引器。

Collection 设计:

    knowledge_chunks:
    ┌──────────────┬──────────┬────────────────┐
    │ Field        │ Type     │ Description    │
    ├──────────────┼──────────┼────────────────┤
    │ id           │ VARCHAR  │ Chunk ID (PK)  │
    │ document_id  │ VARCHAR  │ Document ID    │
    │ content      │ VARCHAR  │ Chunk 文本     │
    │ vector       │ FLOAT[]  │ Embedding 向量 │
    │ metadata     │ JSON     │ 扩展元数据     │
    │ created_at   │ INT64    │ 创建时间戳     │
    └──────────────┴──────────┴────────────────┘

注意:
- 本阶段完成接口设计和本地 Milvus Lite 兼容
- 线上 Milvus Standalone/Cluster 通过 Milvus SDK 连接
- Milvus 未安装时提供降级警告 (不影响其他模块)

用法:
    indexer = MilvusIndexer(host="localhost", port=19530)
    indexer.create_collection("knowledge_chunks", dimension=1024)
    count = indexer.insert_chunks(chunks)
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

from rag.offline.indexer.base import BaseIndexer
from rag.offline.models.document import Chunk
from utils.logger import get_logger

logger = get_logger(__name__)


class MilvusIndexer(BaseIndexer):
    """
    Milvus 向量索引器。

    连接方式:
    - Milvus Standalone: host="localhost", port=19530
    - Milvus Lite:       uri="./data/milvus.db"

    用法:
        # 本地开发 (Milvus Lite)
        indexer = MilvusIndexer(uri="./data/milvus.db")

        # 生产环境 (Milvus Standalone)
        indexer = MilvusIndexer(host="localhost", port=19530)

        indexer.create_collection("knowledge_chunks", dimension=1024)
        indexer.insert_chunks(chunks)
    """

    # Collection Schema 定义
    COLLECTION_SCHEMA = {
        "id": "VARCHAR",         # Chunk ID (主键)
        "document_id": "VARCHAR", # 文档 ID
        "content": "VARCHAR",     # 文本内容 (最大 65535)
        "vector": "FLOAT_VECTOR", # Embedding 向量
        "metadata": "JSON",       # 扩展元数据
        "created_at": "INT64",    # 创建时间 (Unix timestamp)
    }

    def __init__(
        self,
        host: str = "localhost",
        port: int = 19530,
        uri: Optional[str] = None,
        collection_name: str = "knowledge_chunks",
        config: Optional[Any] = None,
    ):
        """
        Args:
            host:            Milvus 服务地址
            port:            Milvus 服务端口
            uri:             Milvus Lite 本地路径 (覆盖 host:port)
            collection_name: 默认 Collection 名称
            config:          额外配置
        """
        super().__init__(config)
        self.host = host
        self.port = port
        self.uri = uri
        self.default_collection = collection_name
        self._client = None  # 惰性连接
        self._collections_cache: set = set()

    # ---- 核心接口 ----

    def create_collection(
        self,
        collection_name: str,
        dimension: int,
        description: str = "",
        **kwargs,
    ) -> bool:
        """
        创建 Collection。

        Schema:
            id (VARCHAR, PK) → document_id (VARCHAR) → content (VARCHAR) →
            vector (FLOAT_VECTOR[{dimension}]) → metadata (JSON) → created_at (INT64)

        Index: IVF_FLAT (默认) / HNSW

        Args:
            collection_name: Collection 名称
            dimension:       向量维度
            description:     Collection 描述
            **kwargs:
                index_type:    索引类型 (IVF_FLAT/HNSW)
                metric_type:   距离度量 (COSINE/L2/IP)
                nlist:         IVF 聚类数

        Returns:
            True 如果创建成功或已存在
        """
        if not self._check_milvus():
            logger.warning("Milvus 不可用，跳过创建 Collection: %s", collection_name)
            return False

        if self.collection_exists(collection_name):
            logger.info("Collection 已存在: %s", collection_name)
            self._collections_cache.add(collection_name)
            return True

        try:
            from pymilvus import Collection, CollectionSchema, FieldSchema, DataType

            index_type = kwargs.get("index_type", "IVF_FLAT")
            metric_type = kwargs.get("metric_type", "COSINE")
            nlist = kwargs.get("nlist", 1024)

            logger.info(
                "创建 Collection: %s (dim=%d, index=%s, metric=%s)",
                collection_name, dimension, index_type, metric_type,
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

            schema = CollectionSchema(fields=fields, description=description or f"WisdomHub KB: {collection_name}")
            collection = Collection(name=collection_name, schema=schema)

            # 创建索引 (在 vector 字段上)
            index_params = {
                "index_type": index_type,
                "metric_type": metric_type,
                "params": {"nlist": nlist},
            }
            collection.create_index(field_name="vector", index_params=index_params)
            collection.load()

            self._collections_cache.add(collection_name)
            logger.info("Collection 创建成功: %s", collection_name)
            return True

        except Exception as e:
            logger.error("创建 Collection 失败: %s (%s)", collection_name, e)
            return False

    def insert_chunks(
        self,
        chunks: List[Chunk],
        collection_name: str = "knowledge_chunks",
        **kwargs,
    ) -> int:
        """
        批量插入 Chunk。

        Args:
            chunks:          Chunk 列表 (必须已填充 embedding)
            collection_name: 目标 Collection
            **kwargs:
                batch_size: 插入批大小

        Returns:
            成功插入的数量
        """
        if not chunks:
            return 0

        # 过滤未嵌入的 Chunk
        valid_chunks = [c for c in chunks if c.is_embedded]
        skipped = len(chunks) - len(valid_chunks)
        if skipped > 0:
            logger.warning("跳过 %d 个未嵌入的 Chunk", skipped)

        if not valid_chunks:
            logger.error("无有效 Chunk (所有 Chunk 均未嵌入)")
            return 0

        if not self._check_milvus():
            logger.warning("Milvus 不可用，Chunk 未写入向量数据库 (%d chunks)", len(valid_chunks))
            return 0

        # 确保 Collection 存在
        if not self.collection_exists(collection_name):
            dim = valid_chunks[0].embedding_dim or 1024
            self.create_collection(collection_name, dimension=dim)

        batch_size = kwargs.get("batch_size", 100)
        now_ts = int(time.time())

        try:
            from pymilvus import Collection

            collection = Collection(name=collection_name)
            inserted = 0

            for i in range(0, len(valid_chunks), batch_size):
                batch = valid_chunks[i:i + batch_size]

                data = {
                    "id": [c.id for c in batch],
                    "document_id": [c.document_id for c in batch],
                    "content": [c.content[:65535] for c in batch],
                    "vector": [c.embedding for c in batch],
                    "metadata": [json.dumps(c.metadata, ensure_ascii=False) for c in batch],
                    "created_at": [now_ts] * len(batch),
                }

                collection.insert(data)
                inserted += len(batch)

            collection.flush()
            logger.info("MilvusIndexer: 插入 %d chunks → %s", inserted, collection_name)
            return inserted

        except ImportError:
            logger.warning("pymilvus 未安装，Chunk 未写入向量数据库 (%d chunks)", len(valid_chunks))
            return 0
        except Exception as e:
            logger.error("插入 Chunk 失败: %s", e)
            return 0

    def delete_document(
        self,
        document_id: str,
        collection_name: str = "knowledge_chunks",
        **kwargs,
    ) -> int:
        """
        删除文档的所有 Chunk。

        Args:
            document_id:     文档 ID
            collection_name: Collection 名称

        Returns:
            删除的数量
        """
        if not self._check_milvus():
            return 0

        if not self.collection_exists(collection_name):
            return 0

        try:
            from pymilvus import Collection

            collection = Collection(name=collection_name)
            expr = f'document_id == "{document_id}"'

            # 查询数量 (用于返回值)
            results = collection.query(expr=expr, output_fields=["id"])
            count = len(results)

            if count > 0:
                ids = [r["id"] for r in results]
                collection.delete(expr=expr)
                logger.info("MilvusIndexer: 删除文档 %s (%d chunks)", document_id, count)

            return count

        except ImportError:
            return 0
        except Exception as e:
            logger.error("删除文档失败: %s (%s)", document_id, e)
            return 0

    def collection_exists(self, collection_name: str) -> bool:
        """检查 Collection 是否存在"""
        if collection_name in self._collections_cache:
            return True

        if not self._check_milvus():
            return False

        try:
            from pymilvus import utility
            exists = utility.has_collection(collection_name)
            if exists:
                self._collections_cache.add(collection_name)
            return exists
        except ImportError:
            return False
        except Exception as e:
            logger.warning("检查 Collection 失败: %s", e)
            return False

    def drop_collection(self, collection_name: str) -> bool:
        """删除 Collection"""
        if not self._check_milvus():
            return False

        try:
            from pymilvus import Collection, utility

            if utility.has_collection(collection_name):
                collection = Collection(name=collection_name)
                collection.release()
                utility.drop_collection(collection_name)
                self._collections_cache.discard(collection_name)
                logger.info("Collection 已删除: %s", collection_name)
            return True
        except Exception as e:
            logger.error("删除 Collection 失败: %s", e)
            return False

    # ---- 连接管理 ----

    def _check_milvus(self) -> bool:
        """检查 Milvus 是否可用并建立连接"""
        try:
            import pymilvus
        except ImportError:
            logger.debug("pymilvus 未安装，使用降级模式。pip install pymilvus")
            return False

        if self._client is not None:
            return True

        try:
            from pymilvus import connections

            if self.uri:
                # Milvus Lite 模式
                connections.connect(alias="default", uri=self.uri)
                logger.info("Milvus 已连接 (Lite): %s", self.uri)
            else:
                # Milvus Standalone 模式
                connections.connect(
                    alias="default",
                    host=self.host,
                    port=str(self.port),
                )
                logger.info("Milvus 已连接: %s:%s", self.host, self.port)

            self._client = True
            return True

        except Exception as e:
            logger.warning("Milvus 连接失败: %s (将使用降级模式)", e)
            return False

    def cleanup(self) -> None:
        """断开 Milvus 连接"""
        if self._client is not None:
            try:
                from pymilvus import connections
                connections.disconnect("default")
            except Exception:
                pass
            self._client = None
            self._collections_cache.clear()
            logger.info("MilvusIndexer: 已断开连接")
