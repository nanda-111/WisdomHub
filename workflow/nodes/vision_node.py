"""
Vision Node — 调用 VisionAgent 分析图片
"""

import sys
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from workflow.state import AgentState
from agents.core.base_agent import AgentInput
from agents.vision.vision_agent import VisionAgent
from utils.logger import get_logger

logger = get_logger(__name__)


def vision_node(state: AgentState, vision_agent: VisionAgent) -> AgentState:
    """
    视觉分析节点: images → VisionAgent → vision_result。

    Args:
        state:        工作流状态
        vision_agent: VisionAgent 实例

    Returns:
        更新后的 AgentState (vision_result 已填充)
    """
    logger.info("[VisionNode] 视觉分析: %d images", len(state.images))

    if not state.has_images:
        state.add_to_history("vision", "No images to analyze")
        return state

    inp = AgentInput(
        query=state.query,
        images=state.images,
        metadata={"retrieved_context": state.retrieved_context},
    )

    result = vision_agent.run(inp)

    if result.content:
        state.vision_result = result.content
        state.add_to_history("vision", f"Analysis complete ({len(state.images)} images)")
    else:
        if "error" in result.metadata:
            state.errors.append(f"Vision: {result.metadata['error']}")

    return state
