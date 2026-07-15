"""
GET /api/v1/task/{id} — 任务状态查询
POST /api/v1/task — 创建任务
"""

import sys
from pathlib import Path
from typing import Optional

_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

try:
    from fastapi import APIRouter, Depends, HTTPException, Query
    from pydantic import BaseModel, Field
    FASTAPI_AVAILABLE = True
except ImportError:
    FASTAPI_AVAILABLE = False

from utils.logger import get_logger

logger = get_logger(__name__)

if FASTAPI_AVAILABLE:
    class TaskRequest(BaseModel):
        type: str = Field(default="document_analysis", description="任务类型")
        params: dict = Field(default_factory=dict)
        session_id: Optional[str] = None

    class TaskResponse(BaseModel):
        task_id: str
        type: str
        status: str
        result: Optional[dict] = None
        error: Optional[str] = None
        created_at: str = ""
        progress: float = 0.0

    router = APIRouter(prefix="/api/v1/task", tags=["task"])

    @router.post("", response_model=TaskResponse)
    async def create_task(
        request: TaskRequest,
        service=Depends(lambda: _get_service()),
    ):
        """创建新任务"""
        task = service.create_task(
            task_type=request.type,
            params=request.params,
            session_id=request.session_id,
        )
        return TaskResponse(
            task_id=task["task_id"],
            type=task["type"],
            status=task["status"],
            created_at=task["created_at"],
            progress=task["progress"],
        )

    @router.get("/{task_id}", response_model=TaskResponse)
    async def get_task(
        task_id: str,
        service=Depends(lambda: _get_service()),
    ):
        """查询任务状态"""
        task = service.get_task(task_id)
        if task is None:
            raise HTTPException(status_code=404, detail=f"Task '{task_id}' not found")
        return TaskResponse(
            task_id=task["task_id"],
            type=task["type"],
            status=task["status"],
            result=task.get("result"),
            error=task.get("error"),
            created_at=task.get("created_at", ""),
            progress=task.get("progress", 0.0),
        )

    @router.get("/")
    async def list_tasks(
        status: Optional[str] = Query(default=None),
        service=Depends(lambda: _get_service()),
    ):
        """列出任务"""
        from services.task_service import TaskStatus
        filter_status = TaskStatus(status) if status else None
        tasks = service.list_tasks(status=filter_status)
        return {"tasks": tasks, "count": len(tasks)}

    @router.get("/health")
    async def task_health():
        return {"status": "ok", "service": "task"}

else:
    router = None


def _get_service():
    from api.deps import get_task_service
    return get_task_service()
