"""
WisdomHub — Unified Repositories (SQLAlchemy)
"""
from database.repositories.task_repo import TaskRepository
from database.repositories.document_repo import DocumentRepository
__all__ = ["TaskRepository", "DocumentRepository"]
