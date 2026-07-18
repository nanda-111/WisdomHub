"""
WisdomHub — Retrieval Data Models

在线检索的标准输入/输出数据结构。
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional


# ============================================================
# 查询类型
# ============================================================

class QueryType(str, Enum):
    """查询类型枚举"""
    KNOWLEDGE = "knowledge"       # 知识库问答
    DATABASE = "database"         # 结构化查询 (未来)
    VISION = "vision"             # 视觉查询 (未来)
    TOOL = "tool"                 # 工具调用 (未来)
    GENERAL = "general"           # 通用对话


# ============================================================
# 检索请求
# ============================================================

@dataclass
class RetrievalRequest:
    """
    标准检索请求。

    Attributes:
        query:             用户原始查询
        rewritten_queries: 改写后的查询列表 (Query Rewrite 输出)
        query_type:        查询类型
        top_k:             期望返回结果数
        filters:           元数据过滤条件
        user_id:           用户 ID
        knowledge_base_id: 知识库 ID (多知识库场景)
        metadata:          扩展参数
    """

    query: str
    """用户原始查询"""

    rewritten_queries: List[str] = field(default_factory=list)
    """改写后的查询列表 (由 QueryRewriteService 填充)"""

    query_type: QueryType = QueryType.KNOWLEDGE
    """查询类型"""

    top_k: int = 20
    """期望返回结果数"""

    filters: Dict[str, Any] = field(default_factory=dict)
    """元数据过滤条件，如 {"source_type": "pdf", "date_range": "2026-01-01:2026-07-01"}"""

    user_id: str = ""
    """用户 ID"""

    knowledge_base_id: str = ""
    """知识库 ID (多知识库场景)"""

    request_id: str = field(default_factory=lambda: f"ret_{uuid.uuid4().hex[:12]}")
    """请求 ID"""

    metadata: Dict[str, Any] = field(default_factory=dict)
    """扩展参数"""

    @property
    def effective_queries(self) -> List[str]:
        """获取所有有效查询 (改写后的 + 原始)"""
        queries = [self.query]
        if self.rewritten_queries:
            queries.extend(self.rewritten_queries)
        return queries


# ============================================================
# 检索结果
# ============================================================

@dataclass
class RetrievalResult:
    """
    单条检索结果。

    统一 Dense / Sparse / Hybrid 三种检索器的输出格式。

    Attributes:
        chunk_id:      Chunk ID
        document_id:   所属文档 ID
        content:       文本内容
        score:         相关性分数 (归一化到 0-1)
        source_type:   来源类型 (dense/sparse/hybrid)
        page_index:    页码
        metadata:      扩展元数据
        embedding:     向量 (可选，用于 Reranker)
    """

    chunk_id: str = ""
    """Chunk ID"""

    document_id: str = ""
    """所属文档 ID"""

    content: str = ""
    """文本内容"""

    score: float = 0.0
    """相关性分数 (0-1，归一化)"""

    source_type: str = "unknown"
    """来源类型: dense / sparse / hybrid"""

    page_index: int = 0
    """页码 (0-based)"""

    metadata: Dict[str, Any] = field(default_factory=dict)
    """扩展元数据:
        - title: 文档标题
        - source: 文件路径
        - page: 页码
        - section: 章节名
    """

    embedding: Optional[List[float]] = None
    """向量嵌入 (用于 Reranker cross-encoding)"""

    @property
    def preview(self) -> str:
        """内容预览 (前 100 字符)"""
        return self.content[:100] + "..." if len(self.content) > 100 else self.content

    def to_context_text(self) -> str:
        """转换为 LLM 上下文文本"""
        source = self.metadata.get("title", self.document_id)
        page = self.metadata.get("page", self.page_index)
        return f"[Source: {source}, Page: {page}] (score={self.score:.3f})\n{self.content}"

    def __repr__(self) -> str:
        return (
            f"RetrievalResult(chunk='{self.chunk_id}', doc='{self.document_id}', "
            f"score={self.score:.3f}, source={self.source_type})"
        )


@dataclass
class HybridSearchResult:
    """
    Hybrid 检索汇总结果。

    包含 Dense + Sparse 的原始结果和融合后结果。
    """

    query: str = ""
    """原始查询"""

    dense_results: List[RetrievalResult] = field(default_factory=list)
    """Dense (向量) 检索结果"""

    sparse_results: List[RetrievalResult] = field(default_factory=list)
    """Sparse (关键词) 检索结果"""

    fused_results: List[RetrievalResult] = field(default_factory=list)
    """RRF 融合后结果"""

    reranked_results: List[RetrievalResult] = field(default_factory=list)
    """Reranker 重排序后结果 (可选)"""

    total_latency_ms: float = 0.0
    """总延迟 (毫秒)"""

    @property
    def best(self) -> List[RetrievalResult]:
        """获取最佳结果 (reranked > fused)"""
        return self.reranked_results or self.fused_results


# ============================================================
# 检索响应
# ============================================================

@dataclass
class RetrievalResponse:
    """
    检索响应 (API 返回格式)。
    """

    request_id: str = ""
    """请求 ID"""

    query: str = ""
    """原始查询"""

    rewritten_queries: List[str] = field(default_factory=list)
    """改写后的查询"""

    results: List[RetrievalResult] = field(default_factory=list)
    """检索结果列表"""

    total_count: int = 0
    """总结果数"""

    latency_ms: float = 0.0
    """检索延迟 (毫秒)"""

    metadata: Dict[str, Any] = field(default_factory=dict)
    """扩展元数据"""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "request_id": self.request_id,
            "query": self.query,
            "rewritten_queries": self.rewritten_queries,
            "results": [
                {
                    "chunk_id": r.chunk_id,
                    "content": r.preview,
                    "score": round(r.score, 4),
                    "source_type": r.source_type,
                    "document_id": r.document_id,
                    "metadata": r.metadata,
                }
                for r in self.results[:20]
            ],
            "total_count": self.total_count,
            "latency_ms": round(self.latency_ms, 2),
        }
