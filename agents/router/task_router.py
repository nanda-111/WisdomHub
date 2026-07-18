"""
WisdomHub — Task Router (Phase 4)

根据 TaskPlan 决定下一个执行的 Agent。

路由规则:
- 按 Plan.steps 顺序执行
- 检查依赖关系 (depends_on 全部完成才执行)
- 跳过已完成的步骤
- 无 Plan 时使用默认路由

支持的路由:
    knowledge → RAG Agent
    vision → Vision Agent
    tool → Tool Agent
    database → Database Agent (未来)
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import List, Optional

_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from agents.core.state import AgentState, AgentRole, AgentStatus
from utils.logger import get_logger

logger = get_logger(__name__)

# Agent 角色 → 路由目标映射
ROLE_TO_NODE = {
    "planner":   "planner",
    "rag":       "rag_agent",
    "vision":    "vision_agent",
    "reasoning": "reasoning_agent",
    "report":    "report_agent",
    "tool":      "tool_agent",
}


class TaskRouter:
    """
    任务路由器。

    职责:
    - 读取 AgentState.plan
    - 决定下一个执行的 Agent
    - 检查步骤依赖

    用法:
        router = TaskRouter()
        next_agent = router.route(state, visited_nodes)
        # → "rag_agent" | "vision_agent" | "reasoning_agent" | "report_agent" | "end"
    """

    def __init__(self):
        pass

    def route(self, state: AgentState, visited_nodes: Optional[List[str]] = None) -> str:
        """
        路由决策: 返回下一个要执行的节点名称。

        Args:
            state:         当前 AgentState
            visited_nodes: 已访问的节点列表

        Returns:
            下一个节点名称 或 "end"
        """
        visited = visited_nodes or []

        # 有 TaskPlan → 按计划执行
        if state.plan and state.plan.steps:
            return self._route_by_plan(state, visited)

        # 无 Plan → 默认路由
        return self._route_default(state, visited)

    def _route_by_plan(self, state: AgentState, visited: List[str]) -> str:
        """按 TaskPlan 路由"""
        for step in state.plan.steps:
            if step.status in (AgentStatus.COMPLETED, AgentStatus.SKIPPED):
                continue

            node = ROLE_TO_NODE.get(step.agent, step.agent)
            if node in visited:
                continue  # 已访问 → 跳过 (已完成)

            # 检查依赖: 依赖步骤必须已 COMPLETED 或节点已 visited
            if not self._dependencies_met(step, state.plan.steps, visited):
                continue

            logger.info("Router: → %s (step=%s)", node, step.name)
            return node

        return "end"

    def _route_default(self, state: AgentState, visited: List[str]) -> str:
        """默认路由 (无 Plan 时)"""
        # 有图片 → Vision
        if state.images and "vision_agent" not in visited:
            return "vision_agent"

        # 知识问答 → RAG → Reasoning → Report
        if "rag_agent" not in visited:
            return "rag_agent"
        if "reasoning_agent" not in visited:
            return "reasoning_agent"
        if "report_agent" not in visited:
            return "report_agent"

        return "end"

    @staticmethod
    def _dependencies_met(step, all_steps: list, visited: list = None) -> bool:
        """检查步骤依赖是否满足"""
        if not step.depends_on:
            return True
        visited = visited or []
        for dep_name in step.depends_on:
            dep_step = next((s for s in all_steps if s.name == dep_name), None)
            if dep_step is None:
                return False
            dep_node = ROLE_TO_NODE.get(dep_step.agent, dep_step.agent)
            # 依赖满足: 步骤已完成 OR 节点已访问
            if dep_step.status != AgentStatus.COMPLETED and dep_node not in visited:
                return False
        return True

    def mark_completed(self, state: AgentState, agent_role: str) -> None:
        """标记当前步骤为完成"""
        if state.plan:
            current = next(
                (s for s in state.plan.steps
                 if ROLE_TO_NODE.get(s.agent) == agent_role and s.status == AgentStatus.PENDING),
                None,
            )
            if current:
                current.status = AgentStatus.COMPLETED
                logger.info("Router: 完成步骤 %s (%s)", current.name, agent_role)
