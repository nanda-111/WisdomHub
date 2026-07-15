"""
测试 workflow/routers/task_router.py — 路由逻辑
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent.parent))

from workflow.state import AgentState
from workflow.routers.task_router import route_next, default_document_qa_route
from agents.planner.planner_agent import TaskPlan, TaskStep


class TestRouter:
    def test_route_document_analysis(self):
        plan = TaskPlan(task_type="document_analysis", steps=[
            TaskStep(name="retrieve", agent="retrieval"),
            TaskStep(name="vision", agent="vision"),
            TaskStep(name="reasoning", agent="reasoning"),
            TaskStep(name="report", agent="report"),
        ])
        state = AgentState(query="Q", task_plan=plan)

        # Step 0: retrieval
        assert route_next(state, []) == "retrieval"
        # Step 1: vision
        assert route_next(state, ["retrieval"]) == "vision"
        # Step 2: reasoning
        assert route_next(state, ["retrieval", "vision"]) == "reasoning"
        # Step 3: report
        assert route_next(state, ["retrieval", "vision", "reasoning"]) == "report"
        # Step 4: end
        assert route_next(state, ["retrieval", "vision", "reasoning", "report"]) == "end"

    def test_route_simple_question(self):
        plan = TaskPlan(task_type="general_qa", steps=[
            TaskStep(name="reasoning", agent="reasoning"),
            TaskStep(name="report", agent="report"),
        ])
        state = AgentState(query="hi", task_plan=plan)
        assert route_next(state, []) == "reasoning"
        assert route_next(state, ["reasoning"]) == "report"
        assert route_next(state, ["reasoning", "report"]) == "end"

    def test_route_no_plan(self):
        state = AgentState(query="Q")
        assert route_next(state, []) == "reasoning"
        assert route_next(state, ["reasoning"]) == "report"

    def test_default_route(self):
        state = AgentState(query="Q", images=["a.png"])
        assert default_document_qa_route(state, []) == "retrieval"
        assert default_document_qa_route(state, ["retrieval"]) == "vision"
        assert default_document_qa_route(state, ["retrieval", "vision"]) == "reasoning"
        assert default_document_qa_route(state, ["retrieval", "vision", "reasoning"]) == "report"
        assert default_document_qa_route(state, ["retrieval", "vision", "reasoning", "report"]) == "end"

    def test_default_route_no_images(self):
        state = AgentState(query="Q")  # no images
        assert default_document_qa_route(state, ["retrieval"]) == "reasoning"


def run_tests():
    tester = TestRouter()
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
