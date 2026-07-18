"""
测试: Cache / Task / Trace / Prompt
"""

import sys
from pathlib import Path
_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_PROJECT_ROOT) not in sys.path: sys.path.insert(0, str(_PROJECT_ROOT))


class TestCacheService:
    def test_memory_cache(self):
        from enterprise.cache.redis_cache import MemoryCache
        cache = MemoryCache()
        cache.set("k1", "v1", ttl=60)
        assert cache.get("k1") == "v1"
        assert cache.exists("k1")
        cache.delete("k1")
        assert not cache.exists("k1")

    def test_cache_service_query(self):
        from enterprise.cache.redis_cache import CacheService
        svc = CacheService()
        svc.set_query("test query", {"answer": "yes"})
        result = svc.get_query("test query")
        assert result == {"answer": "yes"}

    def test_cache_embedding(self):
        from enterprise.cache.redis_cache import CacheService
        svc = CacheService()
        vec = [0.1, 0.2, 0.3]
        svc.set_embedding("hello", vec)
        assert svc.get_embedding("hello") == vec

    def test_cache_session(self):
        from enterprise.cache.redis_cache import CacheService
        svc = CacheService()
        svc.set_session("sess1", {"state": "active"})
        sess = svc.get_session("sess1")
        assert sess == {"state": "active"}

    def test_cache_miss(self):
        from enterprise.cache.redis_cache import CacheService
        svc = CacheService()
        assert svc.get_query("never_cached") is None


class TestTaskManager:
    def test_create_and_get(self):
        from enterprise.task.task_manager import TaskManager, TaskType, TaskStatus
        mgr = TaskManager()
        task = mgr.create_task(TaskType.DOCUMENT_PARSE, {"file": "/tmp/test.pdf"})
        assert task.status == TaskStatus.PENDING
        fetched = mgr.get_task(task.id)
        assert fetched is not None

    def test_list_tasks(self):
        from enterprise.task.task_manager import TaskManager, TaskType
        mgr = TaskManager()
        mgr.create_task(TaskType.DOCUMENT_PARSE, {})
        mgr.create_task(TaskType.EMBEDDING_GENERATE, {})
        assert len(mgr.list_tasks()) == 2

    def test_handler_execution(self):
        from enterprise.task.task_manager import TaskManager, TaskType, TaskStatus
        mgr = TaskManager()

        def handler(params):
            return {"status": "done", "file": params["file"]}

        mgr.register_handler(TaskType.DOCUMENT_PARSE, handler)
        task = mgr.create_task(TaskType.DOCUMENT_PARSE, {"file": "/tmp/doc.pdf"})
        mgr.start_worker()
        import time; time.sleep(0.3)
        mgr.stop_worker()

        updated = mgr.get_task(task.id)
        assert updated.status in (TaskStatus.SUCCESS, TaskStatus.RUNNING)

    def test_retry_on_failure(self):
        from enterprise.task.task_manager import TaskManager, TaskType, TaskStatus

        mgr = TaskManager()
        call_count = [0]

        def flaky_handler(params):
            call_count[0] += 1
            if call_count[0] < 3:
                raise RuntimeError("fail")
            return {"ok": True}

        mgr.register_handler(TaskType.DOCUMENT_PARSE, flaky_handler)
        task = mgr.create_task(TaskType.DOCUMENT_PARSE, {})
        mgr.start_worker()
        import time; time.sleep(0.5)
        mgr.stop_worker()

        updated = mgr.get_task(task.id)
        assert call_count[0] >= 2  # 至少重试了


class TestAgentTracer:
    def test_trace_basic(self):
        from enterprise.observability.tracing import AgentTracer
        tracer = AgentTracer()
        with tracer.trace("rag_agent", step_name="retrieval", user_id="u1") as ctx:
            ctx["output"] = "found 5 docs"
        report = tracer.report()
        assert report["total_traces"] == 1
        assert report["recent_traces"] == 1

    def test_trace_failure(self):
        from enterprise.observability.tracing import AgentTracer
        tracer = AgentTracer()
        try:
            with tracer.trace("planner", step_name="plan") as ctx:
                raise ValueError("test error")
        except ValueError:
            pass
        report = tracer.report()
        assert report["failed_count"] == 1

    def test_report_aggregation(self):
        from enterprise.observability.tracing import AgentTracer
        tracer = AgentTracer()
        for i in range(3):
            with tracer.trace("rag", step_name=f"step{i}") as ctx:
                ctx["output"] = f"result{i}"
        report = tracer.report()
        assert report["by_agent"]["rag"]["count"] == 3


class TestPromptManager:
    def test_load_prompts(self):
        from enterprise.prompt.manager import PromptManager
        mgr = PromptManager(prompts_dir="prompts")
        names = mgr.list_names()
        assert len(names) >= 4  # planner / reasoning / vision / report

    def test_get_prompt(self):
        from enterprise.prompt.manager import PromptManager
        mgr = PromptManager(prompts_dir="prompts")
        prompt = mgr.get("planner")
        assert len(prompt) > 0
        assert "planning" in prompt.lower() or "task" in prompt.lower()

    def test_fill_variables(self):
        from enterprise.prompt.manager import PromptManager
        mgr = PromptManager(prompts_dir="prompts")
        filled = mgr.fill("reasoning", question="test Q", context="test C")
        assert "test Q" in filled
        assert "test C" in filled

    def test_missing_prompt(self):
        from enterprise.prompt.manager import PromptManager
        mgr = PromptManager(prompts_dir="prompts")
        assert mgr.get("nonexistent") == ""

    def test_reload(self):
        from enterprise.prompt.manager import PromptManager
        mgr = PromptManager(prompts_dir="prompts")
        count_before = len(mgr.list_names())
        mgr.reload()
        assert len(mgr.list_names()) == count_before
