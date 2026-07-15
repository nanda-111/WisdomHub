"""
Retrieval Node — 调用 RetrievalAgent 搜索相关上下文
"""

import sys
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from workflow.state import AgentState
from agents.core.base_agent import AgentInput
from agents.retrieval.retrieval_agent import RetrievalAgent
from utils.logger import get_logger

logger = get_logger(__name__)


def retrieval_node(state: AgentState, retrieval_agent: RetrievalAgent, top_k: int = 5) -> AgentState:
    """
    检索节点: query → 搜索 → 填充 retrieved_context。

    Args:
        state:            工作流状态
        retrieval_agent:  RetrievalAgent 实例
        top_k:            检索结果数

    Returns:
        更新后的 AgentState (retrieved_context 已填充)
    """
    logger.info("[RetrievalNode] 执行检索: top_k=%d", top_k)

    inp = AgentInput(query=state.query, context=state.context, images=state.images)

    result = retrieval_agent.run(inp, top_k=top_k)

    if result.content:
        state.retrieved_context = result.content
        count = result.metadata.get("result_count", 0)
        state.add_to_history("retrieval", f"Found {count} results")
    else:
        if "error" in result.metadata:
            state.errors.append(f"Retrieval: {result.metadata['error']}")
        state.add_to_history("retrieval", "No results found")

    return state
