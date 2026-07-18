"""
WisdomHub — Reranker

检索结果重排序接口。

当前阶段: 接口定义 (Phase 3 加载实际模型)
"""
from rag.online.rerank.base import BaseReranker, NoOpReranker

__all__ = ["BaseReranker", "NoOpReranker"]
