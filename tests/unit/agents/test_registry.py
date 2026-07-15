"""
测试 agents/registry.py — AgentRegistry

禁止: 调用 LLM
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent.parent))

from agents.core.base_agent import BaseAgent, AgentInput, AgentOutput
from agents.registry import AgentRegistry, AgentRegistryError


class AgentA(BaseAgent):
    def run(self, input_data, **kwargs):
        return AgentOutput(content="A", agent_name="AgentA")


class AgentB(BaseAgent):
    def run(self, input_data, **kwargs):
        return AgentOutput(content="B", agent_name="AgentB")


class TestAgentRegistry:
    def test_register_and_get(self):
        reg = AgentRegistry()
        reg.register("a", AgentA())
        assert reg.has("a")
        assert reg.count == 1
        agent = reg.get("a")
        assert isinstance(agent, AgentA)

    def test_register_multiple(self):
        reg = AgentRegistry()
        reg.register("a", AgentA())
        reg.register("b", AgentB())
        assert reg.count == 2
        assert set(reg.get_names()) == {"a", "b"}

    def test_get_not_found(self):
        reg = AgentRegistry()
        try:
            reg.get("nonexistent")
            assert False
        except AgentRegistryError as e:
            assert "nonexistent" in str(e)

    def test_register_overwrite(self):
        reg = AgentRegistry()
        reg.register("x", AgentA())
        reg.register("x", AgentB())  # 覆盖
        assert isinstance(reg.get("x"), AgentB)

    def test_unregister(self):
        reg = AgentRegistry()
        reg.register("a", AgentA())
        removed = reg.unregister("a")
        assert isinstance(removed, AgentA)
        assert reg.count == 0
        assert reg.unregister("missing") is None

    def test_contains(self):
        reg = AgentRegistry()
        reg.register("a", AgentA())
        assert "a" in reg
        assert "b" not in reg

    def test_get_all(self):
        reg = AgentRegistry()
        reg.register("a", AgentA())
        reg.register("b", AgentB())
        agents = reg.get_all()
        assert len(agents) == 2

    def test_run_all(self):
        reg = AgentRegistry()
        reg.register("a", AgentA())
        reg.register("b", AgentB())
        inp = AgentInput(query="test")
        results = reg.run_all(inp)
        assert results["a"].content == "A"
        assert results["b"].content == "B"

    def test_run_all_selective(self):
        reg = AgentRegistry()
        reg.register("a", AgentA())
        reg.register("b", AgentB())
        results = reg.run_all(AgentInput(query="t"), agent_names=["a"])
        assert "a" in results
        assert "b" not in results

    def test_len_and_iter(self):
        reg = AgentRegistry()
        reg.register("a", AgentA())
        reg.register("b", AgentB())
        assert len(reg) == 2
        assert sorted(list(reg)) == ["a", "b"]


def run_tests():
    tester = TestAgentRegistry()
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
