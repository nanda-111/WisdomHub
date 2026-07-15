"""
WisdomHub — Reasoning Agent

职责: 融合文本上下文 + 图片上下文 + 用户问题 → 生成推理答案

依赖注入:
- model_provider: BaseLLMProvider 实例 (必须，支持 generate)

用法:
    from models.providers.openai_provider import OpenAIProvider
    provider = OpenAIProvider(config)
    agent = ReasoningAgent(model_provider=provider)
    result = agent.run(AgentInput(query="...", context=[...]))
"""

import sys
from pathlib import Path
from typing import Any, Optional

_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from agents.core.base_agent import BaseAgent, AgentInput, AgentOutput
from models.interfaces.base_model import BaseLLMProvider
from utils.logger import get_logger

logger = get_logger(__name__)


class ReasoningAgent(BaseAgent):
    """
    推理 Agent — 融合多源信息进行推理。

    对应旧代码中的 general_agent + text_agent 的部分职责。

    依赖:
    - model_provider (必须): BaseLLMProvider (generate)
    """

    DEFAULT_PROMPT = (
        "You are a reasoning agent. Your task is to answer the user's question "
        "based on the provided context.\n\n"
        "Context:\n{context}\n\n"
        "Question: {question}\n\n"
        "Provide a clear, evidence-based answer. "
        "If the context doesn't contain the answer, say so honestly."
    )

    def __init__(
        self,
        model_provider: BaseLLMProvider,
        name: str = "ReasoningAgent",
        system_prompt: Optional[str] = None,
    ):
        super().__init__(name=name)
        self.model = model_provider
        self.system_prompt = system_prompt or self.DEFAULT_PROMPT

    def run(self, input_data: AgentInput, **kwargs) -> AgentOutput:
        """
        执行推理。

        Args:
            input_data: 含 query + context 的输入
            **kwargs:   system_prompt 覆盖

        Returns:
            AgentOutput
        """
        prompt = kwargs.get("system_prompt", self.system_prompt)
        context = "\n\n".join(input_data.context) if input_data.context else "No context provided."

        filled_prompt = prompt.format(
            context=context,
            question=input_data.query,
        )

        messages = [{"role": "user", "content": filled_prompt}]

        logger.info("推理: query='%s', context_chars=%d", input_data.query[:50], len(context))

        try:
            response = self.model.generate(messages)
            return AgentOutput(
                content=response.content,
                agent_name=self.name,
                metadata={
                    "model": response.model_name,
                    "finish_reason": response.finish_reason,
                    "prompt_length": len(filled_prompt),
                },
            )
        except Exception as e:
            logger.error("推理失败: %s", e)
            return AgentOutput(
                content="",
                agent_name=self.name,
                confidence=0.0,
                metadata={"error": str(e)},
            )

    def validate(self, input_data: AgentInput) -> bool:
        return bool(input_data.query.strip())
