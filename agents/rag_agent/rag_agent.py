"""
WisdomHub — RAG Agent (Phase 4)

知识检索 Agent。

流程:
    AgentState.query → QueryProcessor → HybridRetriever → Reranker → ContextBuilder → AgentState.retrieved_docs

注意:
- Agent 不直接访问 Milvus/ES (通过 Retriever Provider)
- Agent 不直接调用 Embedding (通过 EmbeddingService)

依赖注入:
- hybrid_retriever: HybridRetriever (Phase 2)
- reranker: BaseReranker (Phase 3, optional)
- query_processor: QueryProcessor (Phase 2)
- context_builder: ContextBuilder (Phase 2)
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, List, Optional

_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from agents.core.base import BaseAgent
from agents.core.state import AgentState, AgentRole, RetrievedDocument
from utils.logger import get_logger

logger = get_logger(__name__)


class RAGAgent(BaseAgent):
    """
    RAG (检索增强生成) Agent。

    封装 Phase 2 Online Retrieval Pipeline。

    输入:  AgentState.query + AgentState.metadata
    输出:  AgentState.retrieved_docs

    禁止:
    - 直接访问 Milvus/ES
    - 直接调用 Embedding 模型

    用法:
        from rag.online.retriever.hybrid import HybridRetriever
        from rag.online.query.processor import QueryProcessor
        from rag.online.context.builder import ContextBuilder

        rag = RAGAgent(
            hybrid_retriever=hybrid,
            query_processor=QueryProcessor(),
            context_builder=ContextBuilder(),
        )
        state = rag.execute(state)
    """

    role = AgentRole.RAG

    def __init__(
        self,
        hybrid_retriever: Optional[Any] = None,
        reranker: Optional[Any] = None,
        query_processor: Optional[Any] = None,
        context_builder: Optional[Any] = None,
        top_k: int = 20,
        name: str = "RAGAgent",
    ):
        super().__init__(name=name)
        self.hybrid_retriever = hybrid_retriever
        self.reranker = reranker
        self.query_processor = query_processor
        self.context_builder = context_builder
        self.top_k = top_k

    def execute(self, state: AgentState) -> AgentState:
        state = self.pre_execute(state)

        try:
            # Step 1: Query 处理
            query = state.query
            if self.query_processor:
                req = self.query_processor.process(
                    query,
                    user_id=state.user_id,
                    knowledge_base_id=state.metadata.get("knowledge_base_id", ""),
                )
                query = req.query

            # Step 2: Hybrid 检索
            if not self.hybrid_retriever:
                logger.warning("RAG Agent: 未配置 hybrid_retriever")
                return self.post_execute(state, success=True)

            results = self.hybrid_retriever.search(query, top_k=self.top_k)

            # Step 3: Rerank (可选)
            if self.reranker and results:
                results = self.reranker.rerank(query, results, top_k=5)

            # Step 4: 转换为 RetrievedDocument
            docs = []
            for r in results:
                docs.append(RetrievedDocument(
                    chunk_id=r.chunk_id,
                    document_id=r.document_id,
                    content=r.content,
                    score=r.score,
                    source_type=r.source_type,
                    page=r.page_index,
                    title=r.metadata.get("title", ""),
                    metadata=r.metadata,
                ))

            state.retrieved_docs = docs

            logger.info("RAG Agent: 检索 %d 文档", len(docs))
            return self.post_execute(state, success=True)

        except Exception as e:
            logger.error("RAG Agent 失败: %s", e)
            state.add_error(str(e))
            return self.post_execute(state, success=False)

    def get_context_text(self, state: AgentState) -> str:
        """获取格式化的上下文文本"""
        if self.context_builder and state.retrieved_docs:
            # 需要转换为 RetrievalResult (Phase 2 格式)
            from rag.online.schemas.retrieval import RetrievalResult
            results = [
                RetrievalResult(
                    chunk_id=d.chunk_id,
                    document_id=d.document_id,
                    content=d.content,
                    score=d.score,
                    source_type=d.source_type,
                    page_index=d.page,
                    metadata=d.metadata,
                )
                for d in state.retrieved_docs
            ]
            ctx = self.context_builder.build(results)
            return ctx.formatted_text

        # 简单拼接
        return "\n\n".join(
            f"[Doc {i+1}] {d.content[:500]}"
            for i, d in enumerate(state.retrieved_docs[:5])
        )
