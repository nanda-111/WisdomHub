"""
WisdomHub — Storage Layer (fallback for non-SQLAlchemy environments)
"""
from storage.database import Database, get_db
from storage.models import TaskRecord, DocumentRecord
__all__ = ["Database", "get_db", "TaskRecord", "DocumentRecord"]
