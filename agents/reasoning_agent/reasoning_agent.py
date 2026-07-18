"""
WisdomHub — Reasoning Agent (Phase 4)

多源融合推理 Agent。

职责:
- 融合 RAG 检索结果 + Vision 分析结果 + 用户问题
- 生成结构化推理结果

输入:  AgentState (query + retrieved_docs + vision_result + memory_context)
输出:  AgentState.reasoning_result

依赖注入:
- model_provider: BaseLLMProvider
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Optional

_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from agents.core.base import BaseAgent
from agents.core.state import AgentState, AgentRole, ReasoningResult, TaskType
from utils.logger import get_logger

logger = get_logger(__name__)

REASONING_PROMPT = """You are an advanced reasoning agent. Analyze the provided information and answer the user's question.

User Question: {question}

Retrieved Documents:
{documents}

Vision Analysis:
{vision}

Historical Context:
{memory}

Instructions:
1. Extract key information from the retrieved documents
2. Incorporate vision analysis if available
3. Cross-reference information from multiple sources
4. Provide evidence-based reasoning
5. If there are risks or concerns, highlight them
6. Provide actionable suggestions if applicable

Return your analysis in JSON format:
{{
    "answer": "<your detailed answer>",
    "confidence": <0.0-1.0>,
    "evidence": ["<quote or reference from source 1>", ...],
    "risk_level": "<none|low|medium|high>",
    "suggestions": ["<suggestion 1>", ...]
}}"""


class ReasoningAgent(BaseAgent):
    """
    推理 Agent。

    融合多源信息进行推理。

    用法:
        from models.providers.openai_provider import OpenAIProvider

        provider = OpenAIProvider(config)
        agent = ReasoningAgent(model_provider=provider)
        state = agent.execute(state)
        print(state.reasoning_result.answer)
    """

    role = AgentRole.REASONING

    def __init__(
        self,
        model_provider: Optional[Any] = None,
        name: str = "ReasoningAgent",
    ):
        super().__init__(name=name)
        self.model = model_provider

    def execute(self, state: AgentState) -> AgentState:
        state = self.pre_execute(state)

        if not self.model:
            # 无 LLM → 简单拼接
            state.reasoning_result = self._simple_reason(state)
            return self.post_execute(state, success=True)

        try:
            # 构建上下文
            documents_text = self._build_documents_text(state)
            vision_text = self._build_vision_text(state)
            memory_text = state.memory_context or "None"

            prompt = REASONING_PROMPT.format(
                question=state.query,
                documents=documents_text,
                vision=vision_text,
                memory=memory_text,
            )

            messages = [{"role": "user", "content": prompt}]
            response = self.model.generate(messages)

            # 解析
            from utils.json_utils import extract_json_content
            result_dict = extract_json_content(response.content, default={})

            state.reasoning_result = ReasoningResult(
                answer=result_dict.get("answer", response.content),
                confidence=float(result_dict.get("confidence", 0.7)),
                evidence=result_dict.get("evidence", []),
                risk_level=result_dict.get("risk_level", "none"),
                suggestions=result_dict.get("suggestions", []),
                metadata={
                    "model": getattr(response, "model_name", "unknown"),
                    "docs_count": len(state.retrieved_docs),
                    "has_vision": state.vision_result is not None,
                },
            )

            logger.info(
                "Reasoning Agent: answer=%d chars, confidence=%.2f, risk=%s",
                len(state.reasoning_result.answer),
                state.reasoning_result.confidence,
                state.reasoning_result.risk_level,
            )

        except Exception as e:
            logger.error("Reasoning Agent 失败: %s", e)
            state.reasoning_result = ReasoningResult(
                answer="",
                confidence=0.0,
                metadata={"error": str(e)},
            )
            state.add_error(str(e))

        return self.post_execute(state, success=True)

    # ── 辅助方法 ──

    def _build_documents_text(self, state: AgentState) -> str:
        """构建文档上下文文本"""
        if not state.retrieved_docs:
            return "No documents retrieved."

        parts = []
        for i, doc in enumerate(state.retrieved_docs[:10], 1):
            source = doc.title or doc.document_id
            parts.append(
                f"[Document {i}] (Source: {source}, Score: {doc.score:.3f})\n{doc.content}"
            )
        return "\n\n---\n\n".join(parts)

    def _build_vision_text(self, state: AgentState) -> str:
        """构建视觉分析文本"""
        if not state.vision_result:
            return "No vision analysis available."

        v = state.vision_result
        parts = [f"Description: {v.description}"]
        if v.text_in_image:
            parts.append(f"Extracted Text: {v.text_in_image}")
        if v.objects:
            parts.append(f"Objects: {', '.join(v.objects)}")
        if v.tables:
            parts.append(f"Tables: {'; '.join(v.tables)}")
        if v.layout:
            parts.append(f"Layout: {v.layout}")
        return "\n".join(parts)

    def _simple_reason(self, state: AgentState) -> ReasoningResult:
        """无 LLM 时的简单推理"""
        docs_text = self._build_documents_text(state)
        if docs_text == "No documents retrieved.":
            return ReasoningResult(
                answer="Insufficient information to answer.",
                confidence=0.0,
            )
        return ReasoningResult(
            answer=f"Based on retrieved documents:\n\n{docs_text[:1000]}",
            confidence=0.3,
        )
