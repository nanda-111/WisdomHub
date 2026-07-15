"""
WisdomHub — Async Task Worker

文档处理异步流程:
    Upload → Create Task → Worker picks up → Parser → Embedding → Retriever → Update Task
"""

import sys
import threading
import time
from pathlib import Path
from typing import Any, Callable, Dict, Optional

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from utils.logger import get_logger

logger = get_logger(__name__)


def process_document_task(task: dict, document_service=None) -> dict:
    """
    处理文档任务的完整流程。

    Args:
        task:             任务对象 (含 params.file_path)
        document_service: DocumentService 实例

    Returns:
        更新后的 task
    """
    file_path = task.get("params", {}).get("file_path", "")
    if not file_path:
        return {"error": "No file_path in task params"}

    logger.info("Worker: processing document %s", file_path)

    try:
        if document_service is None:
            from services.document_service import DocumentService
            document_service = DocumentService()

        import asyncio
        result = asyncio.run(document_service.index_document(file_path))
        return {"status": "success", "result": result}

    except Exception as e:
        logger.error("Worker: document processing failed: %s", e)
        return {"status": "error", "error": str(e)}


class TaskWorker:
    """
    后台任务 Worker。

    轮询 pending 任务 → 执行 → 更新状态。

    用法:
        worker = TaskWorker(task_repo, handlers={"document_analysis": process_document_task})
        worker.start()
        # ... 应用运行中 ...
        worker.stop()
    """

    def __init__(
        self,
        task_repo=None,
        handlers: Optional[Dict[str, Callable]] = None,
        poll_interval: float = 2.0,
    ):
        if task_repo is None:
            from database.repositories.task_repo import TaskRepository
            task_repo = TaskRepository()
        self.task_repo = task_repo
        self.handlers = handlers or {"document_index": process_document_task}
        self.poll_interval = poll_interval
        self._running = False
        self._thread: Optional[threading.Thread] = None

    def start(self):
        """启动 Worker 线程"""
        if self._running:
            return
        self._running = True
        self._thread = threading.Thread(target=self._loop, daemon=True, name="TaskWorker")
        self._thread.start()
        logger.info("TaskWorker started (interval=%.1fs)", self.poll_interval)

    def stop(self):
        """停止 Worker"""
        self._running = False
        if self._thread:
            self._thread.join(timeout=5.0)
        logger.info("TaskWorker stopped")

    def _loop(self):
        while self._running:
            try:
                pending = self.task_repo.list_by_status("pending", limit=10)
                for task_record in pending:
                    self._process(task_record)
            except Exception as e:
                logger.error("Worker loop error: %s", e)
            time.sleep(self.poll_interval)

    def _process(self, task_record):
        tid = task_record.task_id
        task_type = task_record.type

        # 标记 running
        self.task_repo.update(tid, status="running", progress=0.0)

        handler = self.handlers.get(task_type)
        if not handler:
            self.task_repo.update(tid, status="failed", error=f"No handler for type: {task_type}")
            return

        try:
            task_dict = task_record.to_dict()
            result = handler(task_dict)
            self.task_repo.update(tid, status="success", result=result, progress=1.0)
            logger.info("Task %s completed", tid)
        except Exception as e:
            self.task_repo.update(tid, status="failed", error=str(e))
            logger.error("Task %s failed: %s", tid, e)
