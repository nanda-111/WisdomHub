"""
TaskRepository — SQLAlchemy-based CRUD (保持旧接口兼容)
"""

import json, sys
from datetime import datetime
from pathlib import Path
from typing import List, Optional

_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from utils.logger import get_logger
logger = get_logger(__name__)

try:
    from database.models import SessionLocal, TaskModel
    SQLA_OK = True
except ImportError:
    SQLA_OK = False


class TaskRepository:
    """任务持久化 (SQLAlchemy, fallback to raw SQLite)"""

    def __init__(self):
        self._use_sqla = SQLA_OK and SessionLocal is not None
        if not self._use_sqla:
            from storage.database import get_db
            self._db = get_db()

    def create(self, record) -> object:
        if self._use_sqla:
            db = SessionLocal()
            try:
                m = TaskModel(
                    task_id=record.task_id, type=record.type, status=record.status,
                    params=json.dumps(record.params) if record.params else None,
                    result=json.dumps(record.result) if record.result else None,
                    error=record.error, session_id=getattr(record, "session_id", ""),
                    progress=getattr(record, "progress", 0.0),
                    created_at=record.created_at, updated_at=record.updated_at,
                )
                db.add(m); db.commit()
                return record
            finally:
                db.close()
        else:
            self._db.execute(
                """INSERT INTO tasks VALUES (?,?,?,?,?,?,?,?,?,?)""",
                (record.task_id, record.type, record.status,
                 json.dumps(record.params) if record.params else None,
                 json.dumps(record.result) if record.result else None,
                 record.error, getattr(record, "session_id", ""),
                 getattr(record, "progress", 0.0),
                 record.created_at, record.updated_at),
            )
            self._db.commit()
            return record

    def get(self, task_id: str) -> Optional[object]:
        from storage.models import TaskRecord
        if self._use_sqla:
            db = SessionLocal()
            try:
                row = db.query(TaskModel).filter(TaskModel.task_id == task_id).first()
                if row:
                    return TaskRecord(
                        task_id=row.task_id, type=row.type, status=row.status,
                        params=json.loads(row.params) if row.params else None,
                        result=json.loads(row.result) if row.result else None,
                        error=row.error, session_id=row.session_id or "",
                        progress=row.progress or 0.0,
                        created_at=row.created_at or "", updated_at=row.updated_at or "",
                    )
            finally:
                db.close()
        else:
            row = self._db.execute("SELECT * FROM tasks WHERE task_id=?", (task_id,)).fetchone()
            if row: return TaskRecord.from_row(row)
        return None

    def update(self, task_id: str, **fields) -> Optional[object]:
        record = self.get(task_id)
        if not record: return None
        for k, v in fields.items():
            if hasattr(record, k): setattr(record, k, v)
        record.updated_at = datetime.now().isoformat()
        if self._use_sqla:
            db = SessionLocal()
            try:
                m = db.query(TaskModel).filter(TaskModel.task_id == task_id).first()
                if m:
                    m.status = record.status
                    m.result = json.dumps(record.result) if record.result else None
                    m.error = record.error
                    m.progress = getattr(record, "progress", 0.0)
                    m.updated_at = record.updated_at
                    db.commit()
            finally:
                db.close()
        else:
            self._db.execute(
                "UPDATE tasks SET status=?,result=?,error=?,progress=?,updated_at=? WHERE task_id=?",
                (record.status, json.dumps(record.result) if record.result else None,
                 record.error, getattr(record, "progress", 0.0), record.updated_at, task_id),
            ); self._db.commit()
        return record

    def list_by_status(self, status: str, limit: int = 50) -> list:
        from storage.models import TaskRecord
        if self._use_sqla:
            db = SessionLocal()
            try:
                rows = db.query(TaskModel).filter(TaskModel.status == status).limit(limit).all()
                return [TaskRecord.from_row(r.__dict__) for r in rows]
            finally: db.close()
        rows = self._db.execute(
            "SELECT * FROM tasks WHERE status=? ORDER BY created_at ASC LIMIT ?", (status, limit)
        ).fetchall()
        return [TaskRecord.from_row(r) for r in rows]

    def list_all(self, limit: int = 100) -> list:
        from storage.models import TaskRecord
        if self._use_sqla:
            db = SessionLocal()
            try:
                rows = db.query(TaskModel).order_by(TaskModel.created_at.desc()).limit(limit).all()
                return [TaskRecord.from_row(r.__dict__) for r in rows]
            finally: db.close()
        rows = self._db.execute(
            "SELECT * FROM tasks ORDER BY created_at DESC LIMIT ?", (limit,)
        ).fetchall()
        return [TaskRecord.from_row(r) for r in rows]
