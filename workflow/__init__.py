"""
WisdomHub — Workflow Orchestration Layer

基于 LangGraph 风格的 Agent 编排:

    state.py     — AgentState 状态定义
    graph.py     — WorkflowGraph 构建器
    nodes/       — Agent Node 适配层
    routers/     — 条件路由
    legacy_adapter.py — 旧 MDocAgent 兼容层
"""

from workflow.state import AgentState
from workflow.graph import WorkflowGraph, create_default_workflow

__all__ = ["AgentState", "WorkflowGraph", "create_default_workflow"]
