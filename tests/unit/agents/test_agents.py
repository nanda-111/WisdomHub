"""
测试 new agents — Planner / Retrieval / Vision / Reasoning / Report

禁止: 调用真实 LLM / 加载模型
策略: Mock Provider + Mock Retriever + Mock Processor
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent.parent))

from agents.core.base_agent import BaseAgent, AgentInput, AgentOutput
from agents.planner.planner_agent import PlannerAgent, TaskPlan, TaskStep
from agents.retrieval.retrieval_agent import RetrievalAgent
from agents.vision.vision_agent import VisionAgent
from agents.reasoning.reasoning_agent import ReasoningAgent
from agents.reporter.report_agent import ReportAgent
from multimodal.vision.vision_processor import VisionProcessor, VisionResult


# ============================================================
# Mock Objects
# ============================================================

class MockModelProvider:
    """Mock LLM Provider"""
    def __init__(self):
        self.model_name = "MockLLM"

    def generate(self, messages, **kwargs):
        from models.interfaces.model_response import ModelResponse
        q = messages[-1].get("content", "")[:30]
        return ModelResponse(content=f"Mock answer to: {q}", model_name="MockLLM")

    def generate_with_image(self, messages, images, **kwargs):
        from models.interfaces.model_response import ModelResponse
        return ModelResponse(content=f"Vision: {len(images)} images", model_name="MockLLM")


class MockRetriever:
    """Mock Retriever"""
    def __init__(self):
        self._name = "MockRetriever"

    def search(self, query, top_k=5, **kwargs):
        from rag.schemas.chunk import SearchResult
        return [
            SearchResult(document_id="doc1", text=f"Result for: {query}", score=0.9, page_index=0),
            SearchResult(document_id="doc1", text="Another match", score=0.7, page_index=1),
        ]

    def add_documents(self, docs, **kw):
        return len(docs)

    def is_ready(self):
        return True


class MockVisionProcessor:
    """Mock Vision Processor"""
    def __init__(self):
        pass

    def process(self, input_data, question="", **kwargs):
        return VisionResult(
            description=f"Vision analysis: {len(input_data) if isinstance(input_data, list) else 1} image(s)",
            objects=["chart", "text"],
            confidence=0.9,
        )

    def validate(self, input_data):
        return True


# ============================================================
# Tests: Planner
# ============================================================

class TestPlannerAgent:
    def test_is_base_agent(self):
        assert issubclass(PlannerAgent, BaseAgent)

    def test_run_document_analysis(self):
        p = PlannerAgent()
        inp = AgentInput(query="What is in the document?", context=["text"], images=["a.png"])
        result = p.run(inp)
        assert isinstance(result, AgentOutput)
        plan = result.metadata["task_plan"]
        assert isinstance(plan, TaskPlan)
        assert plan.task_type == "document_analysis"
        assert plan.step_count >= 3

    def test_run_image_only(self):
        p = PlannerAgent()
        inp = AgentInput(query="Describe", images=["a.png"])
        result = p.run(inp)
        plan = result.metadata["task_plan"]
        assert plan.task_type == "image_analysis"

    def test_run_text_only(self):
        p = PlannerAgent()
        inp = AgentInput(query="Q", context=["text"])
        result = p.run(inp)
        plan = result.metadata["task_plan"]
        assert plan.task_type == "question_answering"

    def test_TaskPlan_default(self):
        plan = TaskPlan.default_document_qa()
        assert plan.task_type == "document_analysis"
        assert plan.step_count == 4


# ============================================================
# Tests: Retrieval
# ============================================================

class TestRetrievalAgent:
    def test_is_base_agent(self):
        assert issubclass(RetrievalAgent, BaseAgent)

    def test_run(self):
        retriever = MockRetriever()
        agent = RetrievalAgent(retriever=retriever)
        result = agent.run(AgentInput(query="test query"), top_k=3)
        assert result.metadata["result_count"] == 2
        assert "Result for" in result.content

    def test_empty_query(self):
        agent = RetrievalAgent(retriever=MockRetriever())
        result = agent.run(AgentInput(query=""))
        assert result.metadata.get("error") is not None


# ============================================================
# Tests: Vision
# ============================================================

class TestVisionAgent:
    def test_is_base_agent(self):
        assert issubclass(VisionAgent, BaseAgent)

    def test_run(self):
        agent = VisionAgent(vision_processor=MockVisionProcessor())
        inp = AgentInput(query="Describe", images=["a.png", "b.png"])
        result = agent.run(inp)
        assert "2 image" in result.content

    def test_no_images(self):
        agent = VisionAgent(vision_processor=MockVisionProcessor())
        result = agent.run(AgentInput(query="Q"))
        assert "No images" in result.metadata.get("note", "")


# ============================================================
# Tests: Reasoning
# ============================================================

class TestReasoningAgent:
    def test_is_base_agent(self):
        assert issubclass(ReasoningAgent, BaseAgent)

    def test_run(self):
        agent = ReasoningAgent(model_provider=MockModelProvider())
        inp = AgentInput(query="What is X?", context=["X is Y."])
        result = agent.run(inp)
        assert "Mock answer" in result.content


# ============================================================
# Tests: Report
# ============================================================

class TestReportAgent:
    def test_is_base_agent(self):
        assert issubclass(ReportAgent, BaseAgent)

    def test_run_with_agent_results(self):
        agent = ReportAgent(model_provider=MockModelProvider())
        agent_results = {
            "reasoning": AgentOutput(content="X is Y.", agent_name="reasoning"),
            "vision": AgentOutput(content="Image shows X.", agent_name="vision"),
        }
        inp = AgentInput(query="What is X?", metadata={"agent_results": agent_results})
        result = agent.run(inp)
        assert result.content != ""

    def test_run_direct(self):
        agent = ReportAgent(model_provider=MockModelProvider())
        result = agent.run(AgentInput(query="Hello"))
        assert "Mock answer" in result.content


def run_tests():
    groups = [
        TestPlannerAgent(),
        TestRetrievalAgent(),
        TestVisionAgent(),
        TestReasoningAgent(),
        TestReportAgent(),
    ]
    all_tests = []
    for obj in groups:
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
