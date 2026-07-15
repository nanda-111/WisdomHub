"""
WisdomHub — Workflow Graph

LangGraph 风格的 Agent 编排引擎。

支持:
- 节点注册 (add_node)
- 边连接 (add_edge)
- 条件路由 (add_conditional_edges)
- 状态流转 (invoke)

用法:
    graph = WorkflowGraph()
    graph.add_node("planner", planner_node, agent=planner_agent)
    graph.add_node("retrieval", retrieval_node, agent=retrieval_agent)
    ...
    graph.add_edge("planner", "retrieval")
    graph.add_conditional_edges("retrieval", route_fn, {...})

    state = AgentState(query="What is X?", images=["page.png"])
    result = graph.invoke(state)
    print(result.final_answer)
"""

import sys
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from workflow.state import AgentState
from workflow.routers.task_router import route_next
from utils.logger import get_logger

logger = get_logger(__name__)

# 节点函数签名: (state: AgentState, **agents) -> AgentState
NodeFunc = Callable[..., AgentState]
# 路由函数签名: (state: AgentState, visited: List[str]) -> str
RouteFunc = Callable[[AgentState, List[str]], str]


class WorkflowGraph:
    """
    Workflow 编排引擎。

    与 LangGraph 的 StateGraph 接口兼容，但不需要安装 langgraph。
    未来可无缝迁移到 langgraph.StateGraph。

    核心方法:
    - add_node(name, func, **kwargs)    注册节点
    - add_edge(from_node, to_node)      固定边
    - add_conditional_edges(from_node, route_fn, route_map)  条件边
    - set_entry_point(name)             设置入口
    - invoke(state)                     运行整个图
    """

    def __init__(self, name: str = "WorkflowGraph"):
        self._name = name
        self._nodes: Dict[str, Dict[str, Any]] = {}  # {name: {func, kwargs}}
        self._edges: Dict[str, str] = {}              # {from: to}
        self._conditional_edges: Dict[str, tuple] = {} # {from: (route_fn, route_map)}
        self._entry_point: Optional[str] = None

    # ---- 构建 ----

    def add_node(self, name: str, func: NodeFunc, **kwargs: Any) -> "WorkflowGraph":
        """
        注册节点。

        Args:
            name:     节点名称
            func:     节点函数 (state, **agents) → state
            **kwargs: 传递给函数的额外参数 (如 agent 实例)
        """
        self._nodes[name] = {"func": func, "kwargs": kwargs}
        logger.debug("注册节点: %s", name)
        return self

    def add_edge(self, from_node: str, to_node: str) -> "WorkflowGraph":
        """添加固定边"""
        self._edges[from_node] = to_node
        logger.debug("添加边: %s → %s", from_node, to_node)
        return self

    def add_conditional_edges(
        self,
        from_node: str,
        route_fn: RouteFunc,
        route_map: Optional[Dict[str, str]] = None,
    ) -> "WorkflowGraph":
        """
        添加条件边。

        Args:
            from_node: 源节点
            route_fn:  路由函数 (state, visited) → next_node_name
            route_map: 映射 {route_result → node_name} (可选)
        """
        self._conditional_edges[from_node] = (route_fn, route_map or {})
        logger.debug("添加条件边: %s → [conditional]", from_node)
        return self

    def set_entry_point(self, name: str) -> "WorkflowGraph":
        """设置入口节点"""
        self._entry_point = name
        return self

    def set_finish_point(self, name: str) -> "WorkflowGraph":
        """设置结束节点（标记为 terminate）"""
        self._edges[name] = "__END__"
        return self

    # ---- 执行 ----

    def invoke(self, state: AgentState, max_steps: int = 20) -> AgentState:
        """
        执行整个 Graph。

        Args:
            state:     初始状态
            max_steps: 最大步数（防止死循环）

        Returns:
            最终状态
        """
        start_node = self._entry_point or list(self._nodes.keys())[0]
        current = start_node
        visited: List[str] = []
        step_count = 0

        logger.info("Graph.invoke() 开始: entry=%s, query='%s'", current, state.query[:50])

        while current != "__END__" and step_count < max_steps:
            if current not in self._nodes:
                logger.error("节点 '%s' 不存在", current)
                state.errors.append(f"Node '{current}' not found")
                break

            step_count += 1
            visited.append(current)

            # 执行节点
            node_info = self._nodes[current]
            func = node_info["func"]
            kwargs = node_info["kwargs"]
            state = func(state, **kwargs)

            logger.debug("节点完成: %s (step %d)", current, step_count)

            # 决定下一个节点
            if current in self._conditional_edges:
                route_fn, route_map = self._conditional_edges[current]
                next_node = route_fn(state, visited)
                if route_map and next_node in route_map:
                    next_node = route_map[next_node]
                current = next_node
            elif current in self._edges:
                current = self._edges[current]
            else:
                # 无出口 → 结束
                break

        logger.info(
            "Graph.invoke() 完成: %d steps, final_answer=%d chars, errors=%d",
            step_count,
            len(state.final_answer),
            len(state.errors),
        )

        return state

    def compile(self) -> "WorkflowGraph":
        """
        编译图（等效于 LangGraph 的 compile()）。
        当前为 no-op，未来可添加验证逻辑。
        """
        return self

    @property
    def nodes(self) -> List[str]:
        return list(self._nodes.keys())

    def __repr__(self) -> str:
        nodes_str = " → ".join(self._nodes.keys())
        return f"WorkflowGraph({nodes_str})"


# ============================================================
# 预构建的默认 Workflow
# ============================================================

def create_default_workflow(
    planner_agent=None,
    retrieval_agent=None,
    vision_agent=None,
    reasoning_agent=None,
    report_agent=None,
) -> WorkflowGraph:
    """
    创建默认的文档分析 Workflow。

    对应旧 MDocAgent 的流程:
    planner → retrieval → vision → reasoning → report

    Args:
        planner_agent:    PlannerAgent 实例
        retrieval_agent:  RetrievalAgent 实例
        vision_agent:     VisionAgent 实例
        reasoning_agent:  ReasoningAgent 实例
        report_agent:     ReportAgent 实例

    Returns:
        配置好的 WorkflowGraph
    """
    from workflow.nodes.planner_node import planner_node
    from workflow.nodes.retrieval_node import retrieval_node
    from workflow.nodes.vision_node import vision_node
    from workflow.nodes.reasoning_node import reasoning_node
    from workflow.nodes.report_node import report_node
    from workflow.routers.task_router import route_next

    graph = WorkflowGraph("MDocWorkflow")

    # 注册节点（注入对应 Agent）
    if planner_agent:
        graph.add_node("planner", planner_node, planner_agent=planner_agent)
    if retrieval_agent:
        graph.add_node("retrieval", retrieval_node, retrieval_agent=retrieval_agent)
    if vision_agent:
        graph.add_node("vision", vision_node, vision_agent=vision_agent)
    if reasoning_agent:
        graph.add_node("reasoning", reasoning_node, reasoning_agent=reasoning_agent)
    if report_agent:
        graph.add_node("report", report_node, report_agent=report_agent)

    # 设置入口
    if planner_agent:
        graph.set_entry_point("planner")
    elif retrieval_agent:
        graph.set_entry_point("retrieval")

    # 固定边
    if planner_agent and retrieval_agent:
        graph.add_edge("planner", "retrieval")

    # 条件路由（根据 TaskPlan 决定后续流程）
    if retrieval_agent:
        graph.add_conditional_edges("retrieval", route_next)
    if vision_agent:
        graph.add_conditional_edges("vision", route_next)
    if reasoning_agent:
        graph.add_conditional_edges("reasoning", route_next)
    if report_agent:
        graph.set_finish_point("report")

    return graph
