"""
测试 agents/core/ — BaseAgent, AgentInput, AgentOutput

禁止: 调用 LLM
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent.parent))

from agents.core.base_agent import BaseAgent, AgentInput, AgentOutput


class MockAgent(BaseAgent):
    def run(self, input_data, **kwargs):
        return AgentOutput(
            content=f"Processed: {input_data.query}",
            agent_name=self.name,
            metadata={"context_count": len(input_data.context)},
        )


class TestAgentInput:
    def test_create_basic(self):
        inp = AgentInput(query="What is X?")
        assert inp.query == "What is X?"
        assert inp.has_context is False
        assert inp.has_images is False

    def test_with_context(self):
        inp = AgentInput(query="Q", context=["A", "B", "C"])
        assert inp.has_context is True
        assert len(inp.context) == 3

    def test_with_images(self):
        inp = AgentInput(query="Q", images=["a.png", "b.png"])
        assert inp.has_images is True

    def test_from_legacy(self):
        inp = AgentInput.from_legacy("question?", texts=["t1"], images=["i1"], doc_id="x")
        assert inp.query == "question?"
        assert inp.context == ["t1"]
        assert inp.images == ["i1"]
        assert inp.metadata["doc_id"] == "x"


class TestAgentOutput:
    def test_create(self):
        out = AgentOutput(content="answer", agent_name="test_agent", confidence=0.9)
        assert out.content == "answer"
        assert out.confidence == 0.9

    def test_to_dict(self):
        out = AgentOutput(content="x" * 300, agent_name="a1")
        d = out.to_dict()
        assert len(d["content"]) <= 203  # 200 + "..."

    def test_repr(self):
        out = AgentOutput(content="short answer")
        assert "short answer" in repr(out)


class TestBaseAgent:
    def test_abstract_cannot_instantiate(self):
        try:
            BaseAgent()
            assert False
        except TypeError:
            pass

    def test_concrete_works(self):
        agent = MockAgent(name="test")
        assert agent.name == "test"

    def test_run(self):
        agent = MockAgent()
        inp = AgentInput(query="hello", context=["c1"])
        result = agent.run(inp)
        assert isinstance(result, AgentOutput)
        assert "hello" in result.content
        assert result.metadata["context_count"] == 1

    def test_validate_default(self):
        agent = MockAgent()
        assert agent.validate(AgentInput(query="valid")) is True
        assert agent.validate(AgentInput(query="")) is False
        assert agent.validate(AgentInput(query="   ")) is False


def run_tests():
    groups = [TestAgentInput(), TestAgentOutput(), TestBaseAgent()]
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

    print(f"\n  Total: {passed}/{len(all_tests)}")
    return passed == len(all_tests)


if __name__ == "__main__":
    ok = run_tests()
    exit(0 if ok else 1)
