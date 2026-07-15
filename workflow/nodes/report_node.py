"""
Report Node — 调用 ReportAgent 汇总生成最终答案
"""

import sys
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from workflow.state import AgentState
from agents.core.base_agent import AgentInput, AgentOutput
from agents.reporter.report_agent import ReportAgent
from utils.logger import get_logger

logger = get_logger(__name__)


def report_node(state: AgentState, report_agent: ReportAgent) -> AgentState:
    """
    报告节点: 汇总所有中间结果 → 生成最终答案。

    Args:
        state:        工作流状态
        report_agent: ReportAgent 实例

    Returns:
        更新后的 AgentState (final_answer 已填充)
    """
    logger.info("[ReportNode] 生成最终答案...")

    # 收集所有 Agent 结果
    agent_results = {}
    if state.reasoning_result:
        agent_results["reasoning"] = AgentOutput(content=state.reasoning_result, agent_name="ReasoningAgent")
    if state.vision_result:
        agent_results["vision"] = AgentOutput(content=state.vision_result, agent_name="VisionAgent")
    if state.retrieved_context:
        agent_results["retrieval"] = AgentOutput(content=state.retrieved_context, agent_name="RetrievalAgent")

    inp = AgentInput(
        query=state.query,
        metadata={"agent_results": agent_results},
    )

    result = report_agent.run(inp)

    if result.content:
        state.final_answer = result.content
        state.add_to_history("report", f"Final answer generated")
    else:
        state.errors.append("Report 未生成有效答案")

    return state
