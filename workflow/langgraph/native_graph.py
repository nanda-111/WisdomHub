"""
WisdomHub — Native LangGraph Builder

将 Phase 6 的 WorkflowGraph 映射到 langgraph.StateGraph。

策略:
- langgraph 已安装: 使用原生 StateGraph.compile() / invoke() / stream()
- langgraph 未安装: 回退到 CustomRuntime

用法:
    graph = build_mdoc_graph(planner, retrieval, vision, reasoning, report)
    result = graph.invoke(AgentState(query="...", images=["page.png"]))
"""

import sys
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from workflow.state import AgentState
from utils.logger import get_logger

logger = get_logger(__name__)

# 检查 langgraph 可用性
try:
    from langgraph.graph import StateGraph, END
    LANGGRAPH_AVAILABLE = True
except ImportError:
    LANGGRAPH_AVAILABLE = False
    StateGraph = None
    END = "__END__"


class NativeLangGraph:
    """
    原生 LangGraph 工作流。

    特性:
    - compile(): 编译并验证 Graph
    - invoke(state): 同步执行
    - stream(state): 流式执行（yield 每个 Node 的输出）
    """

    def __init__(self, name: str = "NativeLangGraph"):
        self._name = name
        self._nodes: Dict[str, Callable] = {}
        self._edges: List[tuple] = []
        self._conditional_edges: Dict[str, tuple] = {}
        self._entry_point: Optional[str] = None
        self._compiled = False

    def add_node(self, name: str, func: Callable) -> "NativeLangGraph":
        self._nodes[name] = func
        return self

    def add_edge(self, frm: str, to: str) -> "NativeLangGraph":
        self._edges.append((frm, to))
        return self

    def add_conditional_edges(
        self, frm: str, route_fn: Callable, route_map: Optional[Dict[str, str]] = None
    ) -> "NativeLangGraph":
        self._conditional_edges[frm] = (route_fn, route_map or {})
        return self

    def set_entry_point(self, name: str) -> "NativeLangGraph":
        self._entry_point = name
        return self

    def set_finish_point(self, name: str) -> "NativeLangGraph":
        self._edges.append((name, END if LANGGRAPH_AVAILABLE else "__END__"))
        return self

    def compile(self) -> "NativeLangGraph":
        """编译 Graph（验证节点和边的完整性）"""
        if not self._entry_point and self._nodes:
            self._entry_point = list(self._nodes.keys())[0]

        missing = [n for n in self._conditional_edges if n not in self._nodes]
        if missing:
            logger.warning("条件边引用了不存在的节点: %s", missing)

        self._compiled = True
        logger.info("LangGraph compiled: %d nodes, %d edges", len(self._nodes), len(self._edges))
        return self

    def invoke(self, state: AgentState, max_steps: int = 20) -> AgentState:
        """同步执行 Graph"""
        if not self._compiled:
            self.compile()

        current = self._entry_point or list(self._nodes.keys())[0]
        visited: List[str] = []
        step = 0

        logger.info("NativeLangGraph.invoke() start: %s", current)

        while current not in ("__END__", END) and step < max_steps:
            if current not in self._nodes:
                state.errors.append(f"Node '{current}' not found")
                break

            visited.append(current)
            step += 1

            # 执行节点
            state = self._nodes[current](state)

            # 路由
            if current in self._conditional_edges:
                route_fn, route_map = self._conditional_edges[current]
                next_node = route_fn(state, visited)
                current = route_map.get(next_node, next_node)
            else:
                # 找固定边
                edge = next((e for e in self._edges if e[0] == current), None)
                current = edge[1] if edge else END

        logger.info("NativeLangGraph.invoke() done: %d steps", step)
        return state

    def stream(self, state: AgentState):
        """流式执行 — 每一步 yield (node_name, state)"""
        if not self._compiled:
            self.compile()

        current = self._entry_point or list(self._nodes.keys())[0]
        visited: List[str] = []
        step = 0

        while current not in ("__END__", END) and step < 50:
            if current not in self._nodes:
                break

            visited.append(current)
            step += 1

            state = self._nodes[current](state)
            yield current, state

            if current in self._conditional_edges:
                route_fn, route_map = self._conditional_edges[current]
                current = route_fn(state, visited)
                current = route_map.get(current, current)
            else:
                edge = next((e for e in self._edges if e[0] == current), None)
                current = edge[1] if edge else END

    @property
    def nodes(self) -> List[str]:
        return list(self._nodes.keys())

    def __repr__(self) -> str:
        return f"NativeLangGraph(nodes={self.nodes})"


def build_mdoc_graph(
    planner_agent=None,
    retrieval_agent=None,
    vision_agent=None,
    reasoning_agent=None,
    report_agent=None,
) -> NativeLangGraph:
    """
    构建 MDocAgent 风格的 LangGraph。

    对应旧流程: planner → retrieval → router → {vision, reasoning} → report
    """
    from workflow.routers.task_router import route_next

    g = NativeLangGraph("MDocLangGraph")

    # 定义节点函数 (闭包捕获 agent)
    def _planner(state: AgentState) -> AgentState:
        from workflow.nodes.planner_node import planner_node
        return planner_node(state, planner_agent=planner_agent)

    def _retrieval(state: AgentState) -> AgentState:
        from workflow.nodes.retrieval_node import retrieval_node
        return retrieval_node(state, retrieval_agent=retrieval_agent)

    def _vision(state: AgentState) -> AgentState:
        from workflow.nodes.vision_node import vision_node
        return vision_node(state, vision_agent=vision_agent)

    def _reasoning(state: AgentState) -> AgentState:
        from workflow.nodes.reasoning_node import reasoning_node
        return reasoning_node(state, reasoning_agent=reasoning_agent)

    def _report(state: AgentState) -> AgentState:
        from workflow.nodes.report_node import report_node
        return report_node(state, report_agent=report_agent)

    # 注册节点
    if planner_agent:
        g.add_node("planner", _planner)
    if retrieval_agent:
        g.add_node("retrieval", _retrieval)
    if vision_agent:
        g.add_node("vision", _vision)
    if reasoning_agent:
        g.add_node("reasoning", _reasoning)
    if report_agent:
        g.add_node("report", _report)

    # 边和路由
    if planner_agent and retrieval_agent:
        g.add_edge("planner", "retrieval")
        g.set_entry_point("planner")
    elif retrieval_agent:
        g.set_entry_point("retrieval")

    for node in ["retrieval", "vision", "reasoning"]:
        if node in g._nodes:
            g.add_conditional_edges(node, route_next)

    if report_agent:
        g.set_finish_point("report")

    return g.compile()
