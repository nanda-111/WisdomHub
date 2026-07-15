"""
Integration: Workflow Graph → Nodes → Agents (Mock)
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from workflow.state import AgentState
from workflow.graph import WorkflowGraph, create_default_workflow
from agents.core.base_agent import BaseAgent, AgentInput, AgentOutput
from agents.planner.planner_agent import PlannerAgent, TaskPlan, TaskStep


class MockAgent(BaseAgent):
    def run(self, input_data, **kwargs):
        return AgentOutput(content=f"Result for: {input_data.query[:20]}", agent_name=self.name)


class MockPlanner(PlannerAgent):
    def run(self, input_data, **kwargs):
        plan = TaskPlan(task_type="document_analysis", steps=[
            TaskStep(name="retrieve", agent="retrieval"),
            TaskStep(name="reasoning", agent="reasoning"),
            TaskStep(name="report", agent="report"),
        ])
        return AgentOutput(content="plan", agent_name=self.name, metadata={"task_plan": plan})


class TestWorkflowIntegration:
    def test_full_pipeline(self):
        g = create_default_workflow(
            planner_agent=MockPlanner(),
            retrieval_agent=MockAgent(name="RetrievalAgent"),
            reasoning_agent=MockAgent(name="ReasoningAgent"),
            report_agent=MockAgent(name="ReportAgent"),
        )
        state = AgentState(query="Integration test query", images=["page.png"])
        result = g.invoke(state)
        assert result.is_complete
        assert "Result for" in result.final_answer

    def test_legacy_adapter(self):
        from workflow.legacy_adapter import LegacyAdapter
        g = WorkflowGraph("legacy_int")
        ma = MockAgent(name="A")
        def node(state, **kw): state.final_answer = ma.run(AgentInput(query=state.query)).content; return state
        g.add_node("n", node); g.set_entry_point("n"); g.set_finish_point("n")
        adapter = LegacyAdapter(g)
        ans, msgs = adapter.predict("Hello")
        assert "Result for" in ans
        assert len(msgs) == 2

    def test_native_langgraph(self):
        from workflow.langgraph.native_graph import NativeLangGraph
        g = NativeLangGraph("int_test")
        ma = MockAgent(name="A")
        def node(state): state.final_answer = ma.run(AgentInput(query=state.query)).content; return state
        g.add_node("s", node); g.set_entry_point("s"); g.set_finish_point("s")
        result = g.compile().invoke(AgentState(query="LG test"))
        assert "Result for" in result.final_answer


def run():
    t = TestWorkflowIntegration()
    tests = [("full_pipeline", t.test_full_pipeline), ("legacy_adapter", t.test_legacy_adapter), ("native_langgraph", t.test_native_langgraph)]
    passed = 0
    for name, fn in tests:
        try:
            fn()
            print(f"  [OK] {name}")
            passed += 1
        except Exception as e:
            print(f"  [FAIL] {name}: {e}")
            import traceback; traceback.print_exc()
    print(f"  Total: {passed}/{len(tests)}")
    return passed == len(tests)


if __name__ == "__main__":
    exit(0 if run() else 1)
