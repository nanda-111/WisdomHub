"""
WisdomHub — Storage Models (DTO)
"""

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Dict, Optional


@dataclass
class TaskRecord:
    task_id: str
    type: str
    status: str = "pending"
    params: Optional[Dict] = None
    result: Optional[Dict] = None
    error: Optional[str] = None
    session_id: str = ""
    progress: float = 0.0
    created_at: str = field(default_factory=lambda: datetime.now().isoformat())
    updated_at: str = field(default_factory=lambda: datetime.now().isoformat())

    def to_dict(self) -> dict:
        return {
            "task_id": self.task_id,
            "type": self.type,
            "status": self.status,
            "params": self.params,
            "result": self.result,
            "error": self.error,
            "session_id": self.session_id,
            "progress": self.progress,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
        }

    @classmethod
    def from_row(cls, row) -> "TaskRecord":
        import json
        def _get(key, default=None):
            try: return row[key]
            except (KeyError, IndexError): return default
        return cls(
            task_id=row["task_id"],
            type=row["type"],
            status=row["status"],
            params=json.loads(row["params"]) if row["params"] else None,
            result=json.loads(row["result"]) if row["result"] else None,
            error=row["error"],
            session_id=_get("session_id", ""),
            progress=_get("progress", 0.0),
            created_at=_get("created_at", ""),
            updated_at=_get("updated_at", ""),
        )


@dataclass
class DocumentRecord:
    doc_id: str
    source: str = ""
    page_count: int = 0
    status: str = "uploaded"
    metadata: Optional[Dict] = None
    created_at: str = field(default_factory=lambda: datetime.now().isoformat())

    @classmethod
    def from_row(cls, row) -> "DocumentRecord":
        import json
        def _get(key, default=None):
            try: return row[key]
            except (KeyError, IndexError): return default
        return cls(
            doc_id=row["doc_id"],
            source=_get("source", ""),
            page_count=_get("page_count", 0),
            status=_get("status", "uploaded"),
            metadata=json.loads(row["metadata"]) if row["metadata"] else None,
            created_at=_get("created_at", ""),
        )
