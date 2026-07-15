"""
WisdomHub — Task Queue (Redis + Thread Fallback)

RedisQueue:   生产模式 — 需要 redis-py
ThreadQueue:  开发模式 — 内建线程池 (fallback)
"""

import json
import os
import sys
import threading
import time
import uuid
from abc import ABC, abstractmethod
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from utils.logger import get_logger

logger = get_logger(__name__)

REDIS_URL = os.environ.get("REDIS_URL", "redis://localhost:6379/0")


class TaskQueue(ABC):
    """任务队列抽象"""

    @abstractmethod
    def enqueue(self, task_type: str, params: dict, **kwargs) -> str:
        """入队 → 返回 task_id"""
        ...

    @abstractmethod
    def dequeue(self, timeout: float = 5.0) -> Optional[dict]:
        """出队 → task dict 或 None"""
        ...

    @abstractmethod
    def length(self) -> int:
        """队列长度"""
        ...


class RedisQueue(TaskQueue):
    """Redis 任务队列"""

    def __init__(self, redis_url: str = REDIS_URL, queue_name: str = "wisdomhub:tasks"):
        self.queue_name = queue_name
        self._redis = None
        try:
            import redis
            self._redis = redis.from_url(redis_url)
            self._redis.ping()
            logger.info("RedisQueue connected: %s", redis_url)
        except Exception as e:
            logger.warning("Redis unavailable, will use fallback: %s", e)
            self._redis = None

    def enqueue(self, task_type: str, params: dict, **kwargs) -> str:
        task_id = kwargs.get("task_id") or f"task_{uuid.uuid4().hex[:16]}"
        task = json.dumps({"task_id": task_id, "type": task_type, "params": params})
        if self._redis:
            self._redis.rpush(self.queue_name, task)
            logger.debug("Redis enqueue: %s", task_id)
        return task_id

    def dequeue(self, timeout: float = 5.0) -> Optional[dict]:
        if not self._redis:
            return None
        result = self._redis.blpop(self.queue_name, timeout=int(timeout))
        if result:
            return json.loads(result[1])
        return None

    def length(self) -> int:
        if self._redis:
            return self._redis.llen(self.queue_name)
        return 0


class ThreadQueue(TaskQueue):
    """线程池队列 (Redis 不可用时的 fallback)"""

    def __init__(self, max_workers: int = 4):
        self._executor = ThreadPoolExecutor(max_workers=max_workers)
        self._handlers: Dict[str, Callable] = {}
        self._task_count = 0
        self._lock = threading.Lock()

    def enqueue(self, task_type: str, params: dict, **kwargs) -> str:
        task_id = kwargs.get("task_id") or f"task_{uuid.uuid4().hex[:16]}"
        handler = self._handlers.get(task_type)

        if handler:
            def _run():
                try:
                    handler({"task_id": task_id, "type": task_type, "params": params})
                except Exception as e:
                    logger.error("ThreadQueue task %s failed: %s", task_id, e)
            self._executor.submit(_run)

        with self._lock:
            self._task_count += 1

        logger.debug("ThreadQueue enqueue: %s", task_id)
        return task_id

    def dequeue(self, timeout: float = 5.0) -> Optional[dict]:
        return None  # ThreadQueue 自动执行

    def length(self) -> int:
        with self._lock:
            return self._task_count

    def register_handler(self, task_type: str, handler: Callable):
        self._handlers[task_type] = handler

    def shutdown(self):
        self._executor.shutdown(wait=False)


# ---- 全局单例 ----

_queue: Optional[TaskQueue] = None


def get_queue() -> TaskQueue:
    """
    获取任务队列实例。

    优先级: RedisQueue (如果 Redis 可用) → ThreadQueue (fallback)
    """
    global _queue
    if _queue is None:
        redis_q = RedisQueue()
        if redis_q._redis:
            _queue = redis_q
        else:
            _queue = ThreadQueue()
    return _queue
