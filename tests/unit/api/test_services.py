"""
测试 services/ — ChatService / DocumentService / TaskService / EvalService

禁止: 调用真实 LLM / API
策略: Mock Workflow + Mock Provider
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent.parent))

import asyncio

from services.chat_service import ChatService
from services.document_service import DocumentService
from services.task_service import TaskService, TaskStatus
from services.eval_service import EvalService


# ============================================================
# Mock Workflow
# ============================================================

class MockWorkflowGraph:
    """Mock WorkflowGraph"""
    def invoke(self, state):
        state.final_answer = f"Answer to: {state.query}"
        state.add_to_history("mock", "done")
        return state


# ============================================================
# Mock Model Provider
# ============================================================

class MockModelProvider:
    def generate(self, messages, **kwargs):
        from models.interfaces.model_response import ModelResponse
        return ModelResponse(content='{"binary_correctness": 1}', model_name="MockEval")

    def is_available(self):
        return True


# ============================================================
# Tests
# ============================================================

class TestChatService:
    def test_chat(self):
        async def run():
            svc = ChatService(MockWorkflowGraph())
            result = await svc.chat(query="Hello", context=["c1"], images=["a.png"], session_id="s1")
            assert "Answer to" in result["answer"]
            assert result["session_id"] == "s1"
            assert len(result["errors"]) == 0

        asyncio.run(run())

    def test_chat_error_handling(self):
        class FailingGraph:
            def invoke(self, state):
                raise RuntimeError("Boom")

        async def run():
            svc = ChatService(FailingGraph())
            result = await svc.chat(query="Q")
            assert len(result["errors"]) == 1
            assert "Boom" in result["errors"][0]

        asyncio.run(run())


class TestDocumentService:
    def test_list_documents_empty(self):
        svc = DocumentService()
        assert svc.list_documents() == []

    def test_upload_nonexistent_file(self):
        async def run():
            svc = DocumentService()
            result = await svc.upload_document("/nonexistent/file_12345.pdf")
            assert result["status"] == "error"

        asyncio.run(run())


class TestTaskService:
    def test_create_task(self):
        svc = TaskService()
        task = svc.create_task("document_analysis", {"query": "test"})
        assert task["status"] == "pending"
        assert task["type"] == "document_analysis"
        assert task["task_id"].startswith("task_")

    def test_update_task(self):
        svc = TaskService()
        task = svc.create_task("test")
        tid = task["task_id"]

        svc.update_task(tid, status=TaskStatus.RUNNING, progress=0.5)
        t = svc.get_task(tid)
        assert t["status"] == "running"
        assert t["progress"] == 0.5

        svc.update_task(tid, status=TaskStatus.SUCCESS, result={"answer": "X"})
        t = svc.get_task(tid)
        assert t["status"] == "success"
        assert t["result"]["answer"] == "X"

    def test_task_error(self):
        svc = TaskService()
        task = svc.create_task("test")
        svc.update_task(task["task_id"], error="Something went wrong")
        t = svc.get_task(task["task_id"])
        assert t["status"] == "failed"
        assert t["error"] == "Something went wrong"

    def test_get_nonexistent(self):
        svc = TaskService()
        assert svc.get_task("nonexistent") is None

    def test_list_tasks(self):
        svc = TaskService()
        svc.create_task("type_a")
        svc.create_task("type_b")
        assert len(svc.list_tasks()) == 2

    def test_cancel_task(self):
        svc = TaskService()
        task = svc.create_task("test")
        assert svc.cancel_task(task["task_id"]) is True
        assert svc.get_task(task["task_id"])["status"] == "cancelled"


class TestEvalService:
    def test_evaluate(self):
        async def run():
            svc = EvalService(model_provider=MockModelProvider())
            result = await svc.evaluate("What is 1+1?", "2", "2")
            assert result["binary_correctness"] == 1

        asyncio.run(run())

    def test_evaluate_no_provider(self):
        async def run():
            svc = EvalService()
            result = await svc.evaluate("Q", "A", "GT")
            assert "error" in result

        asyncio.run(run())

    def test_evaluate_batch(self):
        async def run():
            svc = EvalService(model_provider=MockModelProvider())
            samples = [
                {"question": "Q1", "answer": "A1", "gt": "A1"},
                {"question": "Q2", "answer": "A2", "gt": "A2"},
            ]
            result = await svc.evaluate_batch(samples)
            assert result["total"] == 2
            assert result["average_correctness"] == 1.0

        asyncio.run(run())


def run_tests():
    groups = [
        TestChatService(),
        TestDocumentService(),
        TestTaskService(),
        TestEvalService(),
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
