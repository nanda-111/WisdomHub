"""
测试 workflow/state.py — AgentState
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent.parent))

from workflow.state import AgentState
from agents.planner.planner_agent import TaskPlan, TaskStep


class TestAgentState:
    def test_create_default(self):
        state = AgentState()
        assert state.query == ""
        assert state.has_context is False
        assert state.has_images is False
        assert state.is_complete is False

    def test_create_with_query(self):
        state = AgentState(query="What is X?", images=["a.png"])
        assert state.query == "What is X?"
        assert state.has_images is True

    def test_task_plan(self):
        plan = TaskPlan(task_type="document_analysis", steps=[
            TaskStep(name="retrieve", agent="retrieval"),
            TaskStep(name="reasoning", agent="reasoning"),
        ])
        state = AgentState(query="Q", task_plan=plan)
        assert state.task_plan.task_type == "document_analysis"

    def test_add_to_history(self):
        state = AgentState(query="Q")
        state.add_to_history("planner", "Created plan")
        state.add_to_history("reasoning", "Answered")
        assert len(state.history) == 2
        assert state.current_step == "reasoning"

    def test_is_complete(self):
        state = AgentState(query="Q")
        assert state.is_complete is False
        state.final_answer = "Answer"
        assert state.is_complete is True

    def test_errors(self):
        state = AgentState(query="Q")
        state.errors.append("Test error")
        assert len(state.errors) == 1

    def test_has_vision_and_reasoning(self):
        state = AgentState(query="Q")
        assert state.has_vision_result is False
        assert state.has_reasoning_result is False
        state.vision_result = "Vision ok"
        state.reasoning_result = "Reasoning ok"
        assert state.has_vision_result is True
        assert state.has_reasoning_result is True

    def test_to_dict(self):
        state = AgentState(query="Q", images=["a.png"])
        d = state.to_dict()
        assert d["query"] == "Q"
        assert d["image_count"] == 1


def run_tests():
    tester = TestAgentState()
    tests = [(n, getattr(tester, n)) for n in dir(tester) if n.startswith("test_")]
    passed = 0
    for name, func in tests:
        try:
            func()
            print(f"  [OK] {name}")
            passed += 1
        except Exception as e:
            print(f"  [FAIL] {name}: {e}")
    print(f"\n  Total: {passed}/{len(tests)}")
    return passed == len(tests)


if __name__ == "__main__":
    ok = run_tests()
    exit(0 if ok else 1)
