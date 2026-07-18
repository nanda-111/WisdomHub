"""
WisdomHub — Report Agent (Phase 4)

报告生成 Agent。

职责:
- 汇总所有 Agent 输出
- 生成结构化最终答案
- 支持 Markdown / JSON / 自然语言

输入:  AgentState (完整 State)
输出:  AgentState.final_answer + AgentState.report

依赖注入:
- model_provider: BaseLLMProvider (optional, 用于格式化)
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Optional

_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from agents.core.base import BaseAgent
from agents.core.state import AgentState, AgentRole
from utils.logger import get_logger

logger = get_logger(__name__)

REPORT_PROMPT = """You are a report generation agent. Synthesize the available information into a comprehensive final answer.

User Question: {question}

Reasoning Result: {reasoning}

Retrieved Sources: {sources_count} documents

Instructions:
1. Provide a clear and direct answer to the question
2. Support your answer with evidence from the sources
3. If the reasoning identified risks, include them
4. Include actionable recommendations if applicable
5. Format your response clearly with sections if needed

Return ONLY the final answer text. Do not include the JSON wrapper."""


class ReportAgent(BaseAgent):
    """
    报告 Agent。

    输出最终答案 + 结构化报告。

    用法:
        agent = ReportAgent(model_provider=llm)
        state = agent.execute(state)
        print(state.final_answer)
    """

    role = AgentRole.REPORT

    def __init__(
        self,
        model_provider: Optional[Any] = None,
        name: str = "ReportAgent",
    ):
        super().__init__(name=name)
        self.model = model_provider

    def execute(self, state: AgentState) -> AgentState:
        state = self.pre_execute(state)

        try:
            # 收集所有可用信息
            reasoning_text = self._get_reasoning(state)
            sources_count = len(state.retrieved_docs)

            if self.model and reasoning_text:
                final = self._llm_report(state, reasoning_text, sources_count)
            else:
                final = self._simple_report(state, reasoning_text, sources_count)

            state.final_answer = final
            state.report = {
                "answer": final,
                "sources_count": sources_count,
                "has_vision": state.vision_result is not None,
                "confidence": state.reasoning_result.confidence if state.reasoning_result else 0.0,
                "risk_level": state.reasoning_result.risk_level if state.reasoning_result else "none",
                "suggestions": state.reasoning_result.suggestions if state.reasoning_result else [],
            }

            logger.info("Report Agent: 生成答案 (%d chars)", len(final))

        except Exception as e:
            logger.error("Report Agent 失败: %s", e)
            state.final_answer = f"Error generating report: {e}"
            state.add_error(str(e))

        return self.post_execute(state, success=True)

    # ── 内部方法 ──

    def _llm_report(self, state: AgentState, reasoning: str, sources_count: int) -> str:
        """使用 LLM 生成报告"""
        prompt = REPORT_PROMPT.format(
            question=state.query,
            reasoning=reasoning,
            sources_count=sources_count,
        )
        messages = [{"role": "user", "content": prompt}]
        response = self.model.generate(messages)
        return response.content

    def _simple_report(self, state: AgentState, reasoning: str, sources_count: int) -> str:
        """简单报告 (无 LLM)"""
        parts = []

        if reasoning:
            parts.append(reasoning)

        if state.retrieved_docs:
            parts.append(f"\n\n---\n*Sources: {sources_count} documents retrieved*")

            for i, doc in enumerate(state.retrieved_docs[:5], 1):
                src = doc.title or doc.document_id
                parts.append(f"\n[{i}] {src} (score={doc.score:.2f})")

        if not parts:
            parts.append("Unable to generate report: no data available.")

        return "\n".join(parts)

    def _get_reasoning(self, state: AgentState) -> str:
        """获取推理结果文本"""
        if state.reasoning_result and state.reasoning_result.answer:
            return state.reasoning_result.answer
        if state.vision_result and state.vision_result.description:
            return state.vision_result.description
        if state.retrieved_docs:
            return state.retrieved_docs[0].content[:500]
        return ""
