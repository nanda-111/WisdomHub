"""
WisdomHub — Application Service Layer

业务服务层 — 组合 Agent + RAG + Model Provider 完成业务流程。

模块:
    chat_service.py      对话服务 (Workflow 调度)
    document_service.py  文档服务 (上传→解析→检索)
    task_service.py      任务生命周期管理
    eval_service.py      评估服务
"""

from services.chat_service import ChatService
from services.document_service import DocumentService
from services.task_service import TaskService, TaskStatus
from services.eval_service import EvalService

__all__ = [
    "ChatService",
    "DocumentService",
    "TaskService",
    "TaskStatus",
    "EvalService",
]
