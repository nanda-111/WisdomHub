"""
Task Router — 根据 TaskPlan 决定下一步执行哪个 Node。

对应 LangGraph 中的 add_conditional_edges。
"""

import sys
from pathlib import Path
from typing import List

_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from workflow.state import AgentState
from utils.logger import get_logger

logger = get_logger(__name__)


def route_next(state: AgentState, visited: List[str]) -> str:
    """
    根据当前 TaskPlan 和已访问节点决定下一步。

    Args:
        state:   工作流状态
        visited: 已执行过的节点名称列表

    Returns:
        下一个节点名称 ("retrieval"/"vision"/"reasoning"/"report"/"end")

    路由规则:
    - document_analysis: retrieval → vision → reasoning → report
    - image_analysis:    vision → reasoning → report
    - question_answering: retrieval → reasoning → report
    - general_qa:        reasoning → report
    - 如果已执行 reasoning，下一步总是 report
    - 如果已执行 report，下一步总是 end
    """
    if state.task_plan is None:
        # 无计划 → 直接 reasoning
        if "reasoning" not in visited:
            return "reasoning"
        return "report"

    task_type = state.task_plan.task_type

    # 从 TaskPlan 中提取 Agent 顺序
    step_names = [step.agent for step in state.task_plan.steps]

    # 找到第一个未访问的步骤
    for name in step_names:
        if name not in visited:
            logger.info("Router: %s → %s (task=%s)", "→".join(visited) or "start", name, task_type)
            return name

    # 所有步骤完成 → end
    logger.info("Router: %s → end", "→".join(visited))
    return "end"


def default_document_qa_route(state: AgentState, visited: List[str]) -> str:
    """
    默认文档 QA 路由 (对应旧 MDocAgent 流程):
    retrieval → vision+reasoning → report
    """
    if "retrieval" not in visited:
        return "retrieval"
    if state.has_images and "vision" not in visited:
        return "vision"
    if "reasoning" not in visited:
        return "reasoning"
    if "report" not in visited:
        return "report"
    return "end"
