"""
WisdomHub — Task Queue (Redis + Fallback)

架构:
    API → Redis Queue → Worker Process → Task Update
    如果 Redis 不可用 → 回退到 Thread-based TaskWorker

用法:
    from task_queue import get_queue
    q = get_queue()
    q.enqueue("document_index", {"file_path": "..."})
"""
from task_queue.task_queue import TaskQueue, RedisQueue, ThreadQueue, get_queue
__all__ = ["TaskQueue", "RedisQueue", "ThreadQueue", "get_queue"]
