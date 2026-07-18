"""
WisdomHub — Embedding Service

文本向量化服务层。

支持:
- BGE-M3 (BAAI/bge-m3) — 默认
- OpenAI Embedding (未来)
- 阿里 Embedding (未来)
- 智谱 Embedding (未来)

禁止业务代码直接调用模型。
"""
from rag.offline.embedding.base import BaseEmbedding
from rag.offline.embedding.bge_embedding import BGEEmbedding

__all__ = ["BaseEmbedding", "BGEEmbedding"]
