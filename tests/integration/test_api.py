"""
Integration: API Endpoints (via TestClient)
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))


def test_imports():
    """Verify all API modules import correctly"""
    from api.deps import get_chat_service, get_document_service, get_task_service
    assert get_task_service() is not None
    print("  [OK] api.deps imports")

    from services.chat_service import ChatService
    from services.document_service import DocumentService
    from services.task_service import TaskService, TaskStatus
    from services.eval_service import EvalService
    print("  [OK] services imports")

    from schemas.api_response import APIResponse, ChatData
    r = APIResponse.ok({"test": True})
    assert r.success
    c = ChatData(answer="Hello", confidence=0.9, sources=[{"doc_id": "d1", "page": 1, "score": 0.95}])
    d = c.to_dict()
    assert d["answer"] == "Hello"
    assert len(d["sources"]) == 1
    print("  [OK] schemas imports")

    from database.repositories.task_repo import TaskRepository
    from database.repositories.document_repo import DocumentRepository
    print("  [OK] repository imports")

    from task_queue.task_queue import ThreadQueue, RedisQueue
    print("  [OK] task_queue imports")

    from worker.main import main as worker_main
    print("  [OK] worker imports")


def run():
    passed = 0
    try: test_imports(); passed += 1
    except Exception as e: print(f"  [FAIL] imports: {e}"); import traceback; traceback.print_exc()
    print(f"\n  Total: {passed}/1")
    return passed == 1


if __name__ == "__main__":
    exit(0 if run() else 1)
