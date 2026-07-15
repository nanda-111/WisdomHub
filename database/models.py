"""
WisdomHub — Unified SQLAlchemy Models

合并 storage/models.py 到 SQLAlchemy ORM。
"""

import sys, os
from datetime import datetime
from pathlib import Path
from typing import Optional

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from utils.logger import get_logger

logger = get_logger(__name__)

try:
    from sqlalchemy import Column, String, Integer, Float, Text, create_engine, event
    from sqlalchemy.orm import declarative_base, sessionmaker
    SQLALCHEMY_AVAILABLE = True
except ImportError:
    SQLALCHEMY_AVAILABLE = False
    declarative_base = lambda: None
    logger.warning("SQLAlchemy not installed. Using fallback.")

Base = declarative_base() if SQLALCHEMY_AVAILABLE else None

DATABASE_URL = os.environ.get(
    "DATABASE_URL", f"sqlite:///{_PROJECT_ROOT}/data/wisdomhub.db"
)


# ---- SQLAlchemy Models ----

if SQLALCHEMY_AVAILABLE:
    class TaskModel(Base):
        __tablename__ = "tasks"
        task_id = Column(String, primary_key=True)
        type = Column(String, nullable=False)
        status = Column(String, default="pending")
        params = Column(Text)
        result = Column(Text)
        error = Column(Text)
        session_id = Column(String, default="")
        progress = Column(Float, default=0.0)
        created_at = Column(String, default=lambda: datetime.now().isoformat())
        updated_at = Column(String, default=lambda: datetime.now().isoformat())

    class DocumentModel(Base):
        __tablename__ = "documents"
        doc_id = Column(String, primary_key=True)
        source = Column(String, default="")
        page_count = Column(Integer, default=0)
        status = Column(String, default="uploaded")
        metadata_json = Column("metadata", Text)
        created_at = Column(String, default=lambda: datetime.now().isoformat())

    class SessionModel(Base):
        __tablename__ = "sessions"
        session_id = Column(String, primary_key=True)
        user_id = Column(String, default="")
        title = Column(String, default="")
        created_at = Column(String, default=lambda: datetime.now().isoformat())
        updated_at = Column(String, default=lambda: datetime.now().isoformat())

    class UserModel(Base):
        __tablename__ = "users"
        user_id = Column(String, primary_key=True)
        username = Column(String, unique=True, nullable=False)
        password_hash = Column(String, nullable=False)
        role = Column(String, default="user")
        is_active = Column(Integer, default=1)
        created_at = Column(String, default=lambda: datetime.now().isoformat())


# ---- Engine + Session ----

engine = None
SessionLocal = None

if SQLALCHEMY_AVAILABLE:
    connect_args = {"check_same_thread": False} if "sqlite" in DATABASE_URL else {}
    engine = create_engine(
        DATABASE_URL,
        connect_args=connect_args,
        pool_pre_ping=True,
        echo=os.environ.get("SQL_ECHO", "").lower() == "true",
    )

    @event.listens_for(engine, "connect")
    def _set_sqlite_pragma(dbapi_conn, record):
        if "sqlite" in DATABASE_URL:
            dbapi_conn.execute("PRAGMA journal_mode=WAL")
            dbapi_conn.execute("PRAGMA foreign_keys=ON")

    SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)


def init_db():
    """Create all tables"""
    if SQLALCHEMY_AVAILABLE and engine:
        Base.metadata.create_all(bind=engine)
        logger.info("Database tables created (SQLAlchemy)")


def get_session():
    """FastAPI dependency: yield DB session"""
    if not SessionLocal:
        from storage.database import get_db as _fallback
        yield _fallback()
        return
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
