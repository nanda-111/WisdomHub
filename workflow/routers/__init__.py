"""
WisdomHub — Workflow Routers

条件路由: 根据 TaskPlan 决定下一个 Node。
"""

from workflow.routers.task_router import route_next

__all__ = ["route_next"]
