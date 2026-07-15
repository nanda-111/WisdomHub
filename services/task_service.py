"""
WisdomHub — Task Service

管理异步任务生命周期。

任务状态:
    PENDING  → 已创建，等待执行
    RUNNING  → 正在执行
    SUCCESS  → 执行成功
    FAILED   → 执行失败
"""

import sys
import uuid
from datetime import datetime
from enum import Enum
from pathlib import Path
from typing import Any, Dict, List, Optional

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from utils.logger import get_logger

logger = get_logger(__name__)


class TaskStatus(str, Enum):
    """任务状态枚举"""
    PENDING = "pending"
    RUNNING = "running"
    SUCCESS = "success"
    FAILED = "failed"
    CANCELLED = "cancelled"


class TaskService:
    """
    任务服务 — 管理异步任务的生命周期。

    用法:
        service = TaskService()
        task = service.create_task("document_analysis", {"query": "..."})
        service.update_task(task["task_id"], status=TaskStatus.RUNNING)
        ...
        service.update_task(task["task_id"], status=TaskStatus.SUCCESS, result={"answer": "..."})
    """

    def __init__(self):
        self._tasks: Dict[str, dict] = {}

    def create_task(
        self,
        task_type: str,
        params: Optional[Dict[str, Any]] = None,
        session_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        创建新任务。

        Args:
            task_type:  任务类型 (document_analysis / retrieval / evaluation)
            params:     任务参数
            session_id: 会话 ID

        Returns:
            任务对象
        """
        task_id = f"task_{uuid.uuid4().hex[:16]}"
        now = datetime.now().isoformat()

        task = {
            "task_id": task_id,
            "type": task_type,
            "status": TaskStatus.PENDING.value,
            "params": params or {},
            "result": None,
            "error": None,
            "session_id": session_id or "",
            "created_at": now,
            "updated_at": now,
            "progress": 0.0,  # 0.0 - 1.0
        }

        self._tasks[task_id] = task
        logger.info("TaskService: created %s (%s)", task_id, task_type)
        return task

    def update_task(
        self,
        task_id: str,
        status: Optional[TaskStatus] = None,
        result: Optional[Any] = None,
        error: Optional[str] = None,
        progress: Optional[float] = None,
    ) -> Optional[Dict[str, Any]]:
        """
        更新任务状态。

        Args:
            task_id:  任务 ID
            status:   新状态
            result:   结果数据
            error:    错误信息
            progress: 进度 (0.0-1.0)

        Returns:
            更新后的任务对象或 None
        """
        task = self._tasks.get(task_id)
        if task is None:
            logger.warning("TaskService: task '%s' not found", task_id)
            return None

        if status is not None:
            task["status"] = status.value if isinstance(status, TaskStatus) else status
        if result is not None:
            task["result"] = result
        if error is not None:
            task["error"] = error
            task["status"] = TaskStatus.FAILED.value
        if progress is not None:
            task["progress"] = progress

        task["updated_at"] = datetime.now().isoformat()
        return task

    def get_task(self, task_id: str) -> Optional[Dict[str, Any]]:
        """获取任务详情"""
        return self._tasks.get(task_id)

    def list_tasks(
        self,
        status: Optional[TaskStatus] = None,
    ) -> List[Dict[str, Any]]:
        """列出任务（可按状态过滤）"""
        tasks = list(self._tasks.values())
        if status:
            tasks = [t for t in tasks if t["status"] == status.value]
        return sorted(tasks, key=lambda t: t["created_at"], reverse=True)

    def cancel_task(self, task_id: str) -> bool:
        """取消任务"""
        task = self._tasks.get(task_id)
        if task and task["status"] in (TaskStatus.PENDING.value, TaskStatus.RUNNING.value):
            task["status"] = TaskStatus.CANCELLED.value
            task["updated_at"] = datetime.now().isoformat()
            return True
        return False

    @property
    def task_count(self) -> int:
        return len(self._tasks)
