"""
DocumentRepository — SQLAlchemy-based CRUD
"""

import json, sys
from pathlib import Path
from typing import List, Optional

_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from utils.logger import get_logger
logger = get_logger(__name__)

try:
    from database.models import SessionLocal, DocumentModel
    SQLA_OK = True
except ImportError:
    SQLA_OK = False


class DocumentRepository:
    def __init__(self):
        self._use_sqla = SQLA_OK and SessionLocal is not None
        if not self._use_sqla:
            from storage.database import get_db
            self._db = get_db()

    def create(self, record) -> object:
        if self._use_sqla:
            db = SessionLocal()
            try:
                m = DocumentModel(
                    doc_id=record.doc_id, source=record.source,
                    page_count=record.page_count, status=record.status,
                    metadata_json=json.dumps(record.metadata) if record.metadata else None,
                    created_at=record.created_at,
                )
                db.add(m); db.commit()
                return record
            finally: db.close()
        else:
            self._db.execute(
                "INSERT INTO documents VALUES (?,?,?,?,?,?)",
                (record.doc_id, record.source, record.page_count, record.status,
                 json.dumps(record.metadata) if record.metadata else None, record.created_at),
            ); self._db.commit()
        return record

    def get(self, doc_id: str) -> Optional[object]:
        from storage.models import DocumentRecord
        if self._use_sqla:
            db = SessionLocal()
            try:
                row = db.query(DocumentModel).filter(DocumentModel.doc_id == doc_id).first()
                if row:
                    return DocumentRecord(
                        doc_id=row.doc_id, source=row.source or "",
                        page_count=row.page_count or 0, status=row.status or "uploaded",
                        metadata=json.loads(row.metadata_json) if row.metadata_json else None,
                        created_at=row.created_at or "",
                    )
            finally: db.close()
        else:
            row = self._db.execute("SELECT * FROM documents WHERE doc_id=?", (doc_id,)).fetchone()
            if row: return DocumentRecord.from_row(row)
        return None

    def list_all(self, limit: int = 100) -> list:
        from storage.models import DocumentRecord
        if self._use_sqla:
            db = SessionLocal()
            try:
                rows = db.query(DocumentModel).limit(limit).all()
                return [DocumentRecord.from_row(r.__dict__) for r in rows]
            finally: db.close()
        rows = self._db.execute(
            "SELECT * FROM documents ORDER BY created_at DESC LIMIT ?", (limit,)
        ).fetchall()
        return [DocumentRecord.from_row(r) for r in rows]

    def delete(self, doc_id: str) -> bool:
        if self._use_sqla:
            db = SessionLocal()
            try:
                db.query(DocumentModel).filter(DocumentModel.doc_id == doc_id).delete()
                db.commit()
            finally: db.close()
        else:
            self._db.execute("DELETE FROM documents WHERE doc_id=?", (doc_id,)); self._db.commit()
        return True
