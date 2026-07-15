"""
Planner Node — 调用 PlannerAgent 生成任务计划
"""

import sys
from pathlib import Path
from typing import Callable

_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from workflow.state import AgentState
from agents.core.base_agent import AgentInput
from agents.planner.planner_agent import PlannerAgent
from utils.logger import get_logger

logger = get_logger(__name__)


def planner_node(state: AgentState, planner_agent: PlannerAgent) -> AgentState:
    """
    规划节点: 分析 query → 生成 TaskPlan。

    Args:
        state:         工作流状态
        planner_agent: PlannerAgent 实例

    Returns:
        更新后的 AgentState (task_plan 已填充)
    """
    logger.info("[PlannerNode] 规划任务...")

    inp = AgentInput(
        query=state.query,
        context=state.context,
        images=state.images,
    )

    result = planner_agent.run(inp)

    # 提取 TaskPlan
    task_plan = result.metadata.get("task_plan")
    if task_plan is not None:
        state.task_plan = task_plan
        state.add_to_history("planner", f"Task: {task_plan.task_type}, {task_plan.step_count} steps")
    else:
        state.errors.append("Planner 未生成有效的 TaskPlan")

    return state
