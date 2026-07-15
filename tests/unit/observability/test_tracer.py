"""
测试 observability/ — Tracer
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent.parent))

from observability.tracer import Tracer, RequestTracer, WorkflowTracer, TraceSpan


class TestTraceSpan:
    def test_create(self):
        s = TraceSpan(name="test", span_type="workflow")
        assert s.name == "test"
        assert s.duration_ms == 0

    def test_duration(self):
        import time
        s = TraceSpan(name="t", span_type="agent", start_time=time.perf_counter())
        s.end_time = s.start_time + 0.1
        assert s.duration_ms > 0


class TestTracer:
    def test_span_context(self):
        t = Tracer("test")
        with t.span("node1", "workflow"):
            pass
        report = t.report()
        assert report["span_count"] == 1
        assert report["spans"][0]["name"] == "node1"

    def test_nested_spans(self):
        t = Tracer("test")
        with t.span("outer", "workflow"):
            with t.span("inner", "agent"):
                pass
        assert t.report()["span_count"] == 2

    def test_metadata(self):
        t = Tracer("test")
        with t.span("s1", "workflow", model="gpt-4o", tokens=150):
            pass
        span = t.report()["spans"][0]
        assert span["metadata"]["model"] == "gpt-4o"


class TestRequestTracer:
    def test_trace_request(self):
        rt = RequestTracer(request_id="req_123")
        with rt.trace_request(query="hello"):
            with rt.trace_workflow("planner"):
                pass
            with rt.trace_agent("reasoning"):
                pass
        report = rt.report()
        assert report["span_count"] == 3

    def test_trace_agent(self):
        rt = RequestTracer("r1")
        with rt.trace_agent("retrieval"):
            pass
        report = rt.report()
        assert report["spans"][0]["type"] == "agent"


class TestWorkflowTracer:
    def test_workflow_tracer(self):
        wt = WorkflowTracer(session_id="sess_abc")
        with wt.span("retrieval", "workflow"):
            pass
        assert wt.report()["span_count"] == 1


def run_tests():
    groups = [TestTraceSpan(), TestTracer(), TestRequestTracer(), TestWorkflowTracer()]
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
