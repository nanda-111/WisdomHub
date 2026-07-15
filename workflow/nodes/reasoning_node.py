"""
Reasoning Node — 调用 ReasoningAgent 融合多源信息进行推理
"""

import sys
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from workflow.state import AgentState
from agents.core.base_agent import AgentInput
from agents.reasoning.reasoning_agent import ReasoningAgent
from utils.logger import get_logger

logger = get_logger(__name__)


def reasoning_node(state: AgentState, reasoning_agent: ReasoningAgent) -> AgentState:
    """
    推理节点: 融合 context + vision + query → 推理。

    Args:
        state:            工作流状态
        reasoning_agent:  ReasoningAgent 实例

    Returns:
        更新后的 AgentState (reasoning_result 已填充)
    """
    logger.info("[ReasoningNode] 执行推理...")

    # 组装上下文
    context_parts = []
    if state.retrieved_context:
        context_parts.append(f"[Retrieved Context]:\n{state.retrieved_context}")
    if state.vision_result:
        context_parts.append(f"[Vision Analysis]:\n{state.vision_result}")
    if state.context:
        context_parts.extend(state.context)

    inp = AgentInput(
        query=state.query,
        context=context_parts,
        images=state.images,
    )

    result = reasoning_agent.run(inp)

    if result.content:
        state.reasoning_result = result.content
        state.add_to_history("reasoning", f"Complete ({len(result.content)} chars)")
    else:
        if "error" in result.metadata:
            state.errors.append(f"Reasoning: {result.metadata['error']}")

    return state
