"""
WisdomHub — Retrieval Agent

职责: 查询 → 调用 RAG Retriever → 返回上下文

依赖注入:
- retriever: BaseRetriever 实例 (必须)

禁止:
- 直接调用 retrieval/ 旧代码
- 直接操作 BaseDataset

用法:
    from rag.providers.colbert_provider import ColBERTProvider
    retriever = ColBERTProvider(config)
    agent = RetrievalAgent(retriever=retriever)
    result = agent.run(AgentInput(query="What is X?"))
"""

import sys
from pathlib import Path
from typing import Any, List, Optional

_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from agents.core.base_agent import BaseAgent, AgentInput, AgentOutput
from rag.interfaces.base_retriever import BaseRetriever
from rag.schemas.chunk import SearchResult
from utils.logger import get_logger

logger = get_logger(__name__)


class RetrievalAgent(BaseAgent):
    """
    检索 Agent — 通过 RAG Retriever 搜索相关上下文。

    依赖:
    - retriever (必须): BaseRetriever 实例
    """

    def __init__(
        self,
        retriever: BaseRetriever,
        name: str = "RetrievalAgent",
    ):
        super().__init__(name=name)
        self.retriever = retriever

    def run(
        self,
        input_data: AgentInput,
        top_k: int = 5,
        **kwargs,
    ) -> AgentOutput:
        """
        执行检索。

        Args:
            input_data: 查询输入
            top_k:      返回结果数
            **kwargs:   传递给 retriever.search() 的参数

        Returns:
            AgentOutput (content=拼接的上下文文本, metadata=原始 SearchResult 列表)
        """
        query = input_data.query

        if not query.strip():
            return AgentOutput(
                content="",
                agent_name=self.name,
                confidence=0.0,
                metadata={"error": "Query is empty"},
            )

        logger.info("检索: query='%s', top_k=%d", query[:60], top_k)

        try:
            results: List[SearchResult] = self.retriever.search(
                query=query,
                top_k=top_k,
                **kwargs,
            )
        except Exception as e:
            logger.error("检索失败: %s", e)
            return AgentOutput(
                content="",
                agent_name=self.name,
                confidence=0.0,
                metadata={"error": str(e)},
            )

        # 组装上下文
        contexts = []
        for i, r in enumerate(results):
            ctx = f"[Page {r.page_index}] (score={r.score:.3f}) {r.text}" if r.text else ""
            if r.image_path:
                ctx += f" [Image: {r.image_path}]"
            contexts.append(ctx)

        merged = "\n\n---\n\n".join(contexts) if contexts else ""

        logger.info("检索完成: %d 结果", len(results))

        return AgentOutput(
            content=merged,
            agent_name=self.name,
            confidence=0.8 if results else 0.0,
            metadata={
                "result_count": len(results),
                "top_k": top_k,
                "results": [r for r in results],  # SearchResult 列表
            },
        )

    def validate(self, input_data: AgentInput) -> bool:
        return bool(input_data.query.strip()) and self.retriever.is_ready()
