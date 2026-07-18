"""
WisdomHub — Vector Indexer

向量索引器层。负责将 Chunk embedding 写入向量数据库。

注意:
- 本阶段完成接口设计和离线索引逻辑
- Milvus 线上部署属于 Phase 2
"""
from rag.offline.indexer.base import BaseIndexer
from rag.offline.indexer.milvus_indexer import MilvusIndexer

__all__ = ["BaseIndexer", "MilvusIndexer"]
