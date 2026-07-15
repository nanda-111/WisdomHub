"""
WisdomHub — Workflow Runtime 抽象基类

定义所有 Workflow Runtime 必须实现的接口。
"""

import sys
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from workflow.state import AgentState
from utils.logger import get_logger

logger = get_logger(__name__)


class WorkflowRuntime(ABC):
    """
    Workflow Runtime 抽象基类。

    所有运行时实现必须提供 invoke 方法。

    实现:
    - CustomRuntime (基于 workflow/graph.py 的 WorkflowGraph)
    - LangGraphRuntime (原生 langgraph StateGraph)
    """

    def __init__(self, name: str = "WorkflowRuntime"):
        self._name = name

    @property
    def name(self) -> str:
        return self._name

    @abstractmethod
    def invoke(self, state: AgentState) -> AgentState:
        """
        执行 Workflow。

        Args:
            state: 初始 AgentState

        Returns:
            最终 AgentState
        """
        ...

    def validate(self, state: AgentState) -> bool:
        """验证 State 是否有效"""
        return bool(state.query.strip())

    def cleanup(self) -> None:
        """清理运行时资源"""
        pass

    def __repr__(self) -> str:
        return f"<{self.name}>"


class CustomRuntime(WorkflowRuntime):
    """
    基于 WorkflowGraph 的自定义运行时。

    用法:
        graph = WorkflowGraph()
        graph.add_node(...)
        runtime = CustomRuntime(graph)
        result = runtime.invoke(state)
    """

    def __init__(self, workflow_graph):
        super().__init__(name="CustomRuntime")
        self.graph = workflow_graph

    def invoke(self, state: AgentState) -> AgentState:
        logger.info("CustomRuntime.invoke()")
        return self.graph.invoke(state)
