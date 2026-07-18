"""
WisdomHub — Async Task Manager

异步任务系统: 解决文件上传阻塞问题。

任务类型:
- document_parse:    文档解析
- embedding_generate: Embedding 生成
- milvus_insert:     Milvus 插入
- ocr_process:       OCR 处理

架构:
    API → TaskManager.create_task() → Queue → Worker → Execute → Update Status

技术: Redis Queue (Celery-compatible) + Thread fallback
"""

from __future__ import annotations

import sys
import threading
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from utils.logger import get_logger

logger = get_logger(__name__)


class TaskStatus(str, Enum):
    PENDING = "pending"
    RUNNING = "running"
    SUCCESS = "success"
    FAILED = "failed"
    RETRYING = "retrying"


class TaskType(str, Enum):
    DOCUMENT_PARSE = "document_parse"
    EMBEDDING_GENERATE = "embedding_generate"
    MILVUS_INSERT = "milvus_insert"
    OCR_PROCESS = "ocr_process"
    CHUNK_INDEX = "chunk_index"


@dataclass
class Task:
    """异步任务"""
    id: str = field(default_factory=lambda: f"task_{uuid.uuid4().hex[:16]}")
    type: TaskType = TaskType.DOCUMENT_PARSE
    status: TaskStatus = TaskStatus.PENDING
    params: Dict[str, Any] = field(default_factory=dict)
    result: Any = None
    error: Optional[str] = None
    progress: float = 0.0
    tenant_id: str = ""
    user_id: str = ""
    retry_count: int = 0
    max_retries: int = 3
    created_at: str = field(default_factory=lambda: datetime.now().isoformat())
    updated_at: str = ""

    def to_dict(self) -> dict:
        return {
            "id": self.id, "type": self.type.value, "status": self.status.value,
            "progress": self.progress, "error": self.error,
            "created_at": self.created_at,
        }


class TaskManager:
    """
    异步任务管理器。

    用法:
        mgr = TaskManager()
        task = mgr.create_task(TaskType.DOCUMENT_PARSE, {"file_path": "/tmp/doc.pdf"})
        mgr.register_handler(TaskType.DOCUMENT_PARSE, handler_fn)
        mgr.start_worker()
        status = mgr.get_task(task.id)
    """

    def __init__(self):
        self._tasks: Dict[str, Task] = {}
        self._handlers: Dict[TaskType, Callable] = {}
        self._queue: List[str] = []
        self._lock = threading.Lock()
        self._running = False
        self._worker_thread: Optional[threading.Thread] = None

    def create_task(self, task_type: TaskType, params: dict, **kwargs) -> Task:
        task = Task(type=task_type, params=params, **kwargs)
        with self._lock:
            self._tasks[task.id] = task
            self._queue.append(task.id)
        logger.info("Task 已创建: %s (%s)", task.id, task_type.value)
        return task

    def get_task(self, task_id: str) -> Optional[Task]:
        return self._tasks.get(task_id)

    def list_tasks(self, status: Optional[TaskStatus] = None) -> List[Task]:
        tasks = list(self._tasks.values())
        if status:
            tasks = [t for t in tasks if t.status == status]
        return sorted(tasks, key=lambda t: t.created_at, reverse=True)

    def update_task(self, task_id: str, **fields) -> Optional[Task]:
        task = self._tasks.get(task_id)
        if not task: return None
        for k, v in fields.items():
            if hasattr(task, k):
                setattr(task, k, v)
        task.updated_at = datetime.now().isoformat()
        return task

    def register_handler(self, task_type: TaskType, handler: Callable) -> None:
        self._handlers[task_type] = handler

    def start_worker(self) -> None:
        if self._running: return
        self._running = True
        self._worker_thread = threading.Thread(target=self._worker_loop, daemon=True, name="TaskWorker")
        self._worker_thread.start()
        logger.info("TaskWorker 已启动")

    def stop_worker(self) -> None:
        self._running = False
        if self._worker_thread:
            self._worker_thread.join(timeout=5)

    def _worker_loop(self) -> None:
        while self._running:
            task_id = None
            with self._lock:
                if self._queue:
                    task_id = self._queue.pop(0)

            if task_id:
                self._execute(task_id)
            else:
                time.sleep(1)

    def _execute(self, task_id: str) -> None:
        task = self._tasks.get(task_id)
        if not task: return

        handler = self._handlers.get(task.type)
        if not handler:
            self.update_task(task_id, status=TaskStatus.FAILED, error=f"No handler for {task.type.value}")
            return

        try:
            self.update_task(task_id, status=TaskStatus.RUNNING, progress=0.1)
            result = handler(task.params)
            self.update_task(task_id, status=TaskStatus.SUCCESS, result=result, progress=1.0)
            logger.info("Task 完成: %s", task_id)
        except Exception as e:
            logger.error("Task 失败: %s (%s)", task_id, e)
            if task.retry_count < task.max_retries:
                task.retry_count += 1
                with self._lock:
                    self._queue.append(task_id)
                self.update_task(task_id, status=TaskStatus.RETRYING)
            else:
                self.update_task(task_id, status=TaskStatus.FAILED, error=str(e))
