"""
WisdomHub — LangGraph Runtime

原生 LangGraph 接入层。

策略:
- 如果 langgraph 已安装: 使用 langgraph.StateGraph
- 如果未安装: 回退到 CustomRuntime (WorkflowGraph)

用法:
    runtime = LangGraphRuntime(graph)
    result = runtime.invoke(state)
"""

import sys
from pathlib import Path
from typing import Any, Optional

_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from workflow.runtime.base_runtime import WorkflowRuntime, CustomRuntime
from workflow.state import AgentState
from utils.logger import get_logger

logger = get_logger(__name__)


def is_langgraph_available() -> bool:
    """检查 langgraph 是否已安装"""
    try:
        import langgraph
        return True
    except ImportError:
        return False


class LangGraphRuntime(WorkflowRuntime):
    """
    LangGraph 兼容运行时。

    如果 langgraph 可用，使用原生 StateGraph；
    否则回退到 CustomRuntime (WorkflowGraph)。

    当前状态:
    - langgraph 未安装时: 回退到 CustomRuntime
    - langgraph 已安装时: 桥接 AgentState → StateGraph

    未来: 直接使用 langgraph.StateGraph 构建 Graph。
    """

    def __init__(self, workflow_graph=None):
        super().__init__(name="LangGraphRuntime")
        self._use_native = is_langgraph_available()
        self._fallback_runtime = None

        if self._use_native:
            logger.info("LangGraphRuntime: 使用原生 langgraph.StateGraph")
            self._native_graph = None  # 未来接入
        else:
            logger.info("LangGraphRuntime: langgraph 未安装，回退到 CustomRuntime")
            if workflow_graph:
                self._fallback_runtime = CustomRuntime(workflow_graph)

    def invoke(self, state: AgentState) -> AgentState:
        if self._use_native and self._native_graph:
            # TODO: 未来接入原生 langgraph.StateGraph.invoke()
            logger.warning("LangGraphRuntime: 原生模式未完全实现，回退")
            if self._fallback_runtime:
                return self._fallback_runtime.invoke(state)
        elif self._fallback_runtime:
            return self._fallback_runtime.invoke(state)

        logger.error("LangGraphRuntime: 无可用运行时")
        state.errors.append("No runtime available")
        return state

    @classmethod
    def create_with_graph(cls, workflow_graph) -> "LangGraphRuntime":
        """工厂方法: 使用 WorkflowGraph 创建"""
        runtime = cls(workflow_graph=workflow_graph)
        return runtime
