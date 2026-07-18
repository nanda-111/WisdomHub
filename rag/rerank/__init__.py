"""
WisdomHub — Reranker Module

检索结果重排序。

模块:
    base.py          — BaseReranker 抽象
    bge_reranker.py  — BGE-Reranker (Cross-encoder)

用法:
    from rag.rerank import BGEReranker

    reranker = BGEReranker()
    results = reranker.rerank(query, documents, top_k=5)
"""
from rag.online.rerank.base import BaseReranker, NoOpReranker, BGEReranker

__all__ = ["BaseReranker", "NoOpReranker", "BGEReranker"]
