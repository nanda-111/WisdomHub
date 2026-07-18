"""
测试: Planner / Router / RAG / Reasoning / Report Agents
"""

import sys
from pathlib import Path
_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_PROJECT_ROOT) not in sys.path: sys.path.insert(0, str(_PROJECT_ROOT))


class TestPlannerAgent:
    def test_rule_qa(self):
        from agents.core.state import AgentState
        from agents.planner.planner_agent import PlannerAgent

        p = PlannerAgent()  # 无 LLM → rule mode
        state = AgentState(query="员工请假怎么办？")
        state = p.execute(state)

        assert state.plan is not None
        assert len(state.plan.steps) >= 2
        assert any(s.agent == "rag" for s in state.plan.steps)

    def test_rule_image(self):
        from agents.core.state import AgentState
        from agents.planner.planner_agent import PlannerAgent

        p = PlannerAgent()
        state = AgentState(query="分析这张图片", images=["img.png"])
        state = p.execute(state)

        assert state.plan is not None
        assert any(s.agent == "vision" for s in state.plan.steps)

    def test_rule_analysis(self):
        from agents.core.state import AgentState
        from agents.planner.planner_agent import PlannerAgent

        p = PlannerAgent()
        state = AgentState(query="分析合同风险")
        state = p.execute(state)

        assert state.plan is not None
        assert state.plan.task_type.value in ("document_analysis", "knowledge_qa")

    def test_dict_to_plan(self):
        from agents.planner.planner_agent import PlannerAgent
        from agents.core.state import TaskType

        d = {
            "task_type": "knowledge_qa",
            "description": "test",
            "steps": [
                {"name": "search", "agent": "rag", "description": "search docs"},
                {"name": "answer", "agent": "report", "description": "answer", "depends_on": ["search"]},
            ],
        }
        plan = PlannerAgent._dict_to_plan(d)
        assert plan.task_type == TaskType.KNOWLEDGE_QA
        assert len(plan.steps) == 2


class TestTaskRouter:
    def test_route_by_plan(self):
        from agents.core.state import AgentState, TaskPlan, TaskStep, TaskType
        from agents.router.task_router import TaskRouter

        plan = TaskPlan(
            task_type=TaskType.KNOWLEDGE_QA,
            steps=[
                TaskStep(name="retrieve", agent="rag"),
                TaskStep(name="reason", agent="reasoning", depends_on=["retrieve"]),
                TaskStep(name="report", agent="report", depends_on=["reason"]),
            ],
        )
        state = AgentState(query="test")
        state.plan = plan

        router = TaskRouter()
        assert router.route(state, []) == "rag_agent"
        assert router.route(state, ["rag_agent"]) == "reasoning_agent"
        # mark rag completed
        router.mark_completed(state, "rag_agent")
        assert router.route(state, ["rag_agent"]) == "reasoning_agent"

    def test_route_no_plan(self):
        from agents.core.state import AgentState
        from agents.router.task_router import TaskRouter

        state = AgentState(query="test")
        router = TaskRouter()
        assert router.route(state, []) == "rag_agent"

    def test_route_with_images(self):
        from agents.core.state import AgentState
        from agents.router.task_router import TaskRouter

        state = AgentState(query="分析图片", images=["img.png"])
        router = TaskRouter()
        assert router.route(state, []) == "vision_agent"

    def test_route_end(self):
        from agents.core.state import AgentState
        from agents.router.task_router import TaskRouter

        state = AgentState(query="test")
        router = TaskRouter()
        visited = ["rag_agent", "reasoning_agent", "report_agent"]
        assert router.route(state, visited) == "end"


class TestRAGAgent:
    def test_no_retriever(self):
        from agents.core.state import AgentState
        from agents.rag_agent.rag_agent import RAGAgent

        agent = RAGAgent()  # 无 retriever
        state = AgentState(query="test")
        state = agent.execute(state)
        assert state.retrieved_docs == []

    def test_get_context_empty(self):
        from agents.core.state import AgentState
        from agents.rag_agent.rag_agent import RAGAgent

        agent = RAGAgent()
        state = AgentState(query="test")
        ctx = agent.get_context_text(state)
        assert ctx == ""


class TestReasoningAgent:
    def test_no_model(self):
        from agents.core.state import AgentState, RetrievedDocument
        from agents.reasoning_agent.reasoning_agent import ReasoningAgent

        state = AgentState(query="请假怎么申请？")
        state.retrieved_docs = [
            RetrievedDocument(chunk_id="c1", document_id="d1", content="员工请假需提前三天申请。", score=0.9),
        ]

        agent = ReasoningAgent()  # 无 LLM → simple reason
        state = agent.execute(state)

        assert state.reasoning_result is not None
        assert "提前三天" in state.reasoning_result.answer


class TestReportAgent:
    def test_simple_report(self):
        from agents.core.state import AgentState, ReasoningResult, RetrievedDocument
        from agents.report_agent.report_agent import ReportAgent

        state = AgentState(query="请假流程")
        state.reasoning_result = ReasoningResult(answer="需提前三天申请", confidence=0.9)
        state.retrieved_docs = [
            RetrievedDocument(chunk_id="c1", document_id="d1", content="请假须知", score=0.9),
        ]

        agent = ReportAgent()  # 无 LLM
        state = agent.execute(state)

        assert len(state.final_answer) > 0
        assert "提前三天" in state.final_answer
        assert state.report["sources_count"] == 1


class TestMemory:
    def test_add_and_get(self):
        from agents.memory.conversation_memory import ConversationMemory

        mem = ConversationMemory(max_turns=3)
        mem.add("user", "请假怎么办？")
        mem.add("assistant", "需提前三天申请。")
        ctx = mem.get_context()
        assert "请假怎么办" in ctx
        assert "提前三天" in ctx

    def test_clear(self):
        from agents.memory.conversation_memory import ConversationMemory

        mem = ConversationMemory()
        mem.add("user", "test")
        assert mem.message_count == 1
        mem.clear()
        assert mem.message_count == 0

    def test_simple_summarize(self):
        from agents.memory.conversation_memory import ConversationMemory

        mem = ConversationMemory()
        mem.add("user", "Topic A")
        mem.add("user", "Topic B")
        summary = mem._simple_summarize()
        assert "Topic A" in summary


class TestTools:
    def test_tool_registry(self):
        from agents.tools.base import ToolRegistry, BaseTool, ToolResult

        class TestTool(BaseTool):
            name = "test_tool"
            description = "Test"
            def execute(self, **params):
                return ToolResult(success=True, data=params)

        reg = ToolRegistry()
        reg.register(TestTool())
        assert reg.get("test_tool") is not None
        result = reg.execute("test_tool", x=1)
        assert result.success

    def test_tool_not_found(self):
        from agents.tools.base import ToolRegistry
        reg = ToolRegistry()
        result = reg.execute("nonexistent")
        assert not result.success
