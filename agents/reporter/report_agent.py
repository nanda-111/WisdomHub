"""
WisdomHub — Report Agent

职责: 接收多个 Agent 的输出 → 汇总 → 生成最终答案

对应旧代码中的 sum_agent (MultiAgentSystem.sum())。

依赖注入:
- model_provider: BaseLLMProvider 实例 (必须)

用法:
    agent = ReportAgent(model_provider=summarizer)
    final = agent.run(AgentInput(
        query="...",
        metadata={"agent_results": {...}}
    ))
"""

import sys
from pathlib import Path
from typing import Any, Dict, Optional

_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from agents.core.base_agent import BaseAgent, AgentInput, AgentOutput
from models.interfaces.base_model import BaseLLMProvider
from utils.logger import get_logger
from utils.json_utils import extract_json_content

logger = get_logger(__name__)


class ReportAgent(BaseAgent):
    """
    报告 Agent — 汇总并生成最终答案。

    依赖:
    - model_provider (必须): BaseLLMProvider
    """

    DEFAULT_PROMPT = (
        "You are tasked with summarizing and evaluating the collective responses "
        "provided by multiple agents. You have access to the following information:\n\n"
        "Agent Results:\n{results}\n\n"
        "Original Question: {question}\n\n"
        "Using this information, perform the following tasks:\n"
        "1. Analyze: Evaluate the quality, consistency, and relevance of each answer.\n"
        "2. Synthesize: Summarize the most accurate and reliable information.\n"
        "3. Conclude: Provide a final, well-reasoned answer.\n\n"
        "You should only return the final answer in this dictionary format: "
        '{{"Answer": "<Your final answer here>"}}. '
        "Don't give other information."
    )

    def __init__(
        self,
        model_provider: BaseLLMProvider,
        name: str = "ReportAgent",
        system_prompt: Optional[str] = None,
    ):
        super().__init__(name=name)
        self.model = model_provider
        self.system_prompt = system_prompt or self.DEFAULT_PROMPT

    def run(self, input_data: AgentInput, **kwargs) -> AgentOutput:
        """
        汇总多 Agent 结果。

        Args:
            input_data: metadata 中应包含 'agent_results' dict
            **kwargs:   system_prompt 覆盖

        Returns:
            AgentOutput (content=最终答案)
        """
        agent_results: Dict[str, Any] = input_data.metadata.get("agent_results", {})

        if not agent_results:
            # 无多 Agent 结果，直接返回 query 的推理
            return self._direct_answer(input_data)

        prompt = kwargs.get("system_prompt", self.system_prompt)

        # 构建结果摘要
        results_text = ""
        for agent_name, result in agent_results.items():
            content = getattr(result, "content", str(result))
            results_text += f"[{agent_name}]: {content}\n\n"

        filled_prompt = prompt.format(
            results=results_text,
            question=input_data.query,
        )

        messages = [{"role": "user", "content": filled_prompt}]

        logger.info("汇总: %d agent results", len(agent_results))

        try:
            response = self.model.generate(messages)

            # 尝试提取 JSON 中的 Answer 字段
            answer_dict = extract_json_content(response.content)
            if answer_dict and isinstance(answer_dict, dict) and "Answer" in answer_dict:
                final_answer = answer_dict["Answer"]
            else:
                final_answer = response.content

            return AgentOutput(
                content=final_answer,
                agent_name=self.name,
                metadata={
                    "model": response.model_name,
                    "agent_count": len(agent_results),
                    "raw_response": response.content,
                },
            )
        except Exception as e:
            logger.error("汇总失败: %s", e)
            return AgentOutput(
                content="",
                agent_name=self.name,
                confidence=0.0,
                metadata={"error": str(e)},
            )

    def _direct_answer(self, input_data: AgentInput) -> AgentOutput:
        """无多 Agent 结果时的直接回答"""
        messages = [{"role": "user", "content": input_data.query}]
        try:
            response = self.model.generate(messages)
            return AgentOutput(content=response.content, agent_name=self.name)
        except Exception as e:
            return AgentOutput(content="", agent_name=self.name,
                              metadata={"error": str(e)}, confidence=0.0)
