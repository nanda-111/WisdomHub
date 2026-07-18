"""
测试: AgentState
"""

import sys
from pathlib import Path
_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_PROJECT_ROOT) not in sys.path: sys.path.insert(0, str(_PROJECT_ROOT))


class TestAgentState:
    def test_create(self):
        from agents.core.state import AgentState, TaskType, AgentStatus
        state = AgentState(query="测试查询", user_id="user1")
        assert state.query == "测试查询"
        assert state.user_id == "user1"
        assert state.task_type == TaskType.GENERAL_CHAT
        assert state.status == AgentStatus.PENDING
        assert state.request_id.startswith("req_")
        assert state.conversation_id.startswith("conv_")

    def test_add_history(self):
        from agents.core.state import AgentState
        state = AgentState(query="test")
        state.add_to_history("rag", "found 5 docs")
        assert len(state.history) == 1
        assert state.history[0]["agent"] == "rag"

    def test_is_ready(self):
        from agents.core.state import AgentState
        assert AgentState(query="test").is_ready()
        assert not AgentState(query="").is_ready()

    def test_plan_management(self):
        from agents.core.state import TaskPlan, TaskStep, TaskType
        plan = TaskPlan(
            task_type=TaskType.KNOWLEDGE_QA,
            steps=[
                TaskStep(name="retrieve", agent="rag"),
                TaskStep(name="reason", agent="reasoning", depends_on=["retrieve"]),
            ],
        )
        assert not plan.is_complete
        assert plan.completed_steps == 0

    def test_vision_result(self):
        from agents.core.state import VisionResult
        v = VisionResult(description="A chart showing sales", objects=["chart", "axis"], confidence=0.9)
        assert v.description == "A chart showing sales"
        assert len(v.objects) == 2
        assert v.confidence == 0.9

    def test_reasoning_result(self):
        from agents.core.state import ReasoningResult
        r = ReasoningResult(answer="Approved", risk_level="low", suggestions=["Proceed"])
        assert r.answer == "Approved"
        assert r.risk_level == "low"
