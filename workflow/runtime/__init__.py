"""
WisdomHub — Workflow Runtime 抽象

支持:
- CustomRuntime:  基于 WorkflowGraph 的自定义运行时
- LangGraphRuntime: 原生 LangGraph 运行时（需要 langgraph 安装）
"""

from workflow.runtime.base_runtime import WorkflowRuntime
from workflow.runtime.langgraph_runtime import LangGraphRuntime, is_langgraph_available

__all__ = ["WorkflowRuntime", "LangGraphRuntime", "is_langgraph_available"]
