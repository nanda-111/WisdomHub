"""
测试 workflow/graph.py + nodes — WorkflowGraph 端到端

禁止: 调用真实 LLM
策略: Mock Agent 的 Node + Mock Router
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent.parent))

from workflow.state import AgentState
from workflow.graph import WorkflowGraph, create_default_workflow
from agents.core.base_agent import BaseAgent, AgentInput, AgentOutput
from agents.planner.planner_agent import PlannerAgent
from agents.retrieval.retrieval_agent import RetrievalAgent
from agents.vision.vision_agent import VisionAgent
from agents.reasoning.reasoning_agent import ReasoningAgent
from agents.reporter.report_agent import ReportAgent


# ============================================================
# Mock Agents
# ============================================================

class MockPlannerAgent(PlannerAgent):
    def run(self, input_data, **kwargs):
        from agents.planner.planner_agent import TaskPlan, TaskStep
        plan = TaskPlan(task_type="document_analysis", steps=[
            TaskStep(name="retrieve", agent="retrieval"),
            TaskStep(name="reasoning", agent="reasoning"),
            TaskStep(name="report", agent="report"),
        ])
        return AgentOutput(content="Plan created", agent_name=self.name, metadata={"task_plan": plan})


class MockRetrievalAgent(BaseAgent):
    def run(self, input_data, **kwargs):
        return AgentOutput(content="Retrieved: relevant content", agent_name="MockRetrieval",
                          metadata={"result_count": 2})


class MockVisionAgent(BaseAgent):
    def run(self, input_data, **kwargs):
        return AgentOutput(content="Vision: image analysis done", agent_name="MockVision")


class MockReasoningAgent(BaseAgent):
    def run(self, input_data, **kwargs):
        return AgentOutput(content="Reasoning: The answer is X", agent_name="MockReasoning")


class MockReportAgent(BaseAgent):
    def run(self, input_data, **kwargs):
        return AgentOutput(content="Final answer: X is Y", agent_name="MockReport")


# ============================================================
# Mock Nodes (调用 Mock Agent)
# ============================================================

def mock_planner_node(state, planner_agent=None):
    from workflow.nodes.planner_node import planner_node as _node
    return _node(state, planner_agent or MockPlannerAgent())


def mock_retrieval_node(state, retrieval_agent=None):
    from workflow.nodes.retrieval_node import retrieval_node as _node
    return _node(state, retrieval_agent or MockRetrievalAgent())


def mock_reasoning_node(state, reasoning_agent=None):
    from workflow.nodes.reasoning_node import reasoning_node as _node
    return _node(state, reasoning_agent or MockReasoningAgent())


def mock_report_node(state, report_agent=None):
    from workflow.nodes.report_node import report_node as _node
    return _node(state, report_agent or MockReportAgent())


# ============================================================
# Simple router
# ============================================================

def simple_router(state, visited):
    """简化路由: retrieval → reasoning → report → end"""
    order = ["retrieval", "reasoning", "report"]
    for name in order:
        if name not in visited:
            return name
    return "end"


# ============================================================
# Tests
# ============================================================

class TestWorkflowGraph:
    def test_add_node(self):
        g = WorkflowGraph()
        g.add_node("step1", mock_planner_node, agent="p")
        assert "step1" in g.nodes

    def test_add_edge(self):
        g = WorkflowGraph()
        g.add_node("a", mock_retrieval_node)
        g.add_node("b", mock_reasoning_node)
        g.add_edge("a", "b")
        # 边连接正常即通过

    def test_simple_graph_invoke(self):
        """简单线性流程: retrieval → reasoning → report"""
        g = WorkflowGraph("test")
        g.add_node("retrieval", mock_retrieval_node, retrieval_agent=MockRetrievalAgent())
        g.add_node("reasoning", mock_reasoning_node, reasoning_agent=MockReasoningAgent())
        g.add_node("report", mock_report_node, report_agent=MockReportAgent())
        g.add_edge("retrieval", "reasoning")
        g.add_edge("reasoning", "report")
        g.set_entry_point("retrieval")
        g.set_finish_point("report")

        state = AgentState(query="What is X?")
        result = g.invoke(state)
        assert result.is_complete is True
        assert "X is Y" in result.final_answer

    def test_conditional_graph_invoke(self):
        """条件路由流程: retrieval → conditional → reasoning → report"""
        g = WorkflowGraph("conditional_test")
        g.add_node("retrieval", mock_retrieval_node, retrieval_agent=MockRetrievalAgent())
        g.add_node("reasoning", mock_reasoning_node, reasoning_agent=MockReasoningAgent())
        g.add_node("report", mock_report_node, report_agent=MockReportAgent())
        g.add_conditional_edges("retrieval", simple_router)
        g.add_conditional_edges("reasoning", simple_router)
        g.set_entry_point("retrieval")
        g.set_finish_point("report")

        state = AgentState(query="Conditional test")
        result = g.invoke(state)
        assert result.is_complete is True

    def test_full_plan_graph_invoke(self):
        """含 Planner 的完整流程"""
        g = WorkflowGraph("full")
        g.add_node("planner", mock_planner_node, planner_agent=MockPlannerAgent())
        g.add_node("retrieval", mock_retrieval_node, retrieval_agent=MockRetrievalAgent())
        g.add_node("reasoning", mock_reasoning_node, reasoning_agent=MockReasoningAgent())
        g.add_node("report", mock_report_node, report_agent=MockReportAgent())
        g.add_edge("planner", "retrieval")
        g.add_conditional_edges("retrieval", simple_router)
        g.add_conditional_edges("reasoning", simple_router)
        g.set_entry_point("planner")
        g.set_finish_point("report")

        state = AgentState(query="Full plan test", images=["page.png"])
        result = g.invoke(state)
        assert result.task_plan is not None
        assert result.is_complete is True
        assert len(result.history) >= 3  # planner + retrieval + reasoning + report

    def test_create_default_workflow(self):
        g = create_default_workflow(
            planner_agent=MockPlannerAgent(),
            retrieval_agent=MockRetrievalAgent(),
            reasoning_agent=MockReasoningAgent(),
            report_agent=MockReportAgent(),
        )
        assert len(g.nodes) >= 4
        state = AgentState(query="Default test", images=["a.png"])
        result = g.invoke(state)
        assert result.is_complete is True


class TestLegacyAdapter:
    def test_predict(self):
        """LegacyAdapter 兼容旧 predict() 接口"""
        from workflow.legacy_adapter import LegacyAdapter

        g = WorkflowGraph("legacy")
        g.add_node("retrieval", mock_retrieval_node, retrieval_agent=MockRetrievalAgent())
        g.add_node("reasoning", mock_reasoning_node, reasoning_agent=MockReasoningAgent())
        g.add_node("report", mock_report_node, report_agent=MockReportAgent())
        g.add_conditional_edges("retrieval", simple_router)
        g.add_conditional_edges("reasoning", simple_router)
        g.set_entry_point("retrieval")
        g.set_finish_point("report")

        adapter = LegacyAdapter(g)
        answer, messages = adapter.predict("What is X?", texts=["context"], images=["a.png"])

        assert "X is Y" in answer
        assert len(messages) == 2
        assert messages[0]["role"] == "user"
        assert messages[1]["role"] == "assistant"


def run_tests():
    from test_state import TestAgentState
    from test_routers import TestRouter

    all_groups = [
        TestAgentState(),
        TestRouter(),
        TestWorkflowGraph(),
        TestLegacyAdapter(),
    ]
    all_tests = []
    for obj in all_groups:
        for name in dir(obj):
            if name.startswith("test_"):
                all_tests.append((f"{obj.__class__.__name__}.{name}", getattr(obj, name)))

    passed = 0
    for name, func in all_tests:
        try:
            func()
            print(f"  [OK] {name}")
            passed += 1
        except Exception as e:
            print(f"  [FAIL] {name}: {e}")
            import traceback
            traceback.print_exc()

    print(f"\n  Total: {passed}/{len(all_tests)}")
    return passed == len(all_tests)


if __name__ == "__main__":
    ok = run_tests()
    exit(0 if ok else 1)
