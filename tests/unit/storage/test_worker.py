"""
测试 worker/ — TaskWorker + process_document_task
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent.parent))

from worker.task_worker import TaskWorker, process_document_task


class TestProcessDocumentTask:
    def test_no_file_path(self):
        result = process_document_task({"params": {}})
        assert "error" in result

    def test_nonexistent_file(self):
        result = process_document_task({"params": {"file_path": "/nonexistent/doc_999.pdf"}})
        assert result["status"] == "error"


class TestTaskWorker:
    def test_init(self):
        w = TaskWorker()
        assert w.poll_interval == 2.0
        assert "document_index" in w.handlers

    def test_stop_before_start(self):
        w = TaskWorker()
        w.stop()  # Should not raise


def run_tests():
    groups = [TestProcessDocumentTask(), TestTaskWorker()]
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
