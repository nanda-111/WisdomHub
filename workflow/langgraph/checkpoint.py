"""
WisdomHub — LangGraph Checkpoint

支持 Workflow 暂停/恢复/失败重试。

存储后端:
- MemoryCheckpoint:  内存 (开发)
- SQLiteCheckpoint:  SQLite (生产)
- RedisCheckpoint:   Redis (分布式)
"""

import json
import os
import sqlite3
import sys
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from utils.logger import get_logger

logger = get_logger(__name__)


@dataclass
class Checkpoint:
    """检查点 — 保存 Workflow 执行的中间状态"""
    checkpoint_id: str
    request_id: str = ""
    session_id: str = ""
    current_node: str = ""
    visited_nodes: List[str] = field(default_factory=list)
    state_snapshot: Dict[str, Any] = field(default_factory=dict)
    status: str = "running"  # running / completed / failed
    error: Optional[str] = None
    retry_count: int = 0
    max_retries: int = 3
    created_at: float = field(default_factory=time.time)
    updated_at: float = field(default_factory=time.time)

    def can_retry(self) -> bool:
        return self.retry_count < self.max_retries and self.status == "failed"

    def to_dict(self) -> dict:
        return {
            "checkpoint_id": self.checkpoint_id,
            "request_id": self.request_id,
            "current_node": self.current_node,
            "visited": self.visited_nodes,
            "status": self.status,
            "retry_count": self.retry_count,
        }


class BaseCheckpointStore(ABC):
    """检查点存储抽象"""

    @abstractmethod
    def save(self, checkpoint: Checkpoint) -> None: ...
    @abstractmethod
    def load(self, checkpoint_id: str) -> Optional[Checkpoint]: ...
    @abstractmethod
    def delete(self, checkpoint_id: str) -> None: ...
    @abstractmethod
    def list_by_session(self, session_id: str) -> List[Checkpoint]: ...


class MemoryCheckpointStore(BaseCheckpointStore):
    """内存检查点存储 (开发)"""

    def __init__(self):
        self._store: Dict[str, Checkpoint] = {}

    def save(self, cp: Checkpoint):
        cp.updated_at = time.time()
        self._store[cp.checkpoint_id] = cp

    def load(self, checkpoint_id: str) -> Optional[Checkpoint]:
        return self._store.get(checkpoint_id)

    def delete(self, checkpoint_id: str):
        self._store.pop(checkpoint_id, None)

    def list_by_session(self, session_id: str) -> List[Checkpoint]:
        return [c for c in self._store.values() if c.session_id == session_id]


class SQLiteCheckpointStore(BaseCheckpointStore):
    """SQLite 检查点存储 (生产单机)"""

    def __init__(self, db_path: str = "./data/checkpoints.db"):
        Path(db_path).parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(db_path, check_same_thread=False)
        self._conn.execute("""CREATE TABLE IF NOT EXISTS checkpoints (
            checkpoint_id TEXT PRIMARY KEY,
            request_id TEXT, session_id TEXT, current_node TEXT,
            visited_nodes TEXT, state_snapshot TEXT,
            status TEXT, error TEXT, retry_count INTEGER,
            max_retries INTEGER, created_at REAL, updated_at REAL
        )""")
        self._conn.commit()

    def save(self, cp: Checkpoint):
        cp.updated_at = time.time()
        self._conn.execute(
            """INSERT OR REPLACE INTO checkpoints VALUES (?,?,?,?,?,?,?,?,?,?,?,?)""",
            (cp.checkpoint_id, cp.request_id, cp.session_id, cp.current_node,
             json.dumps(cp.visited_nodes), json.dumps(cp.state_snapshot),
             cp.status, cp.error, cp.retry_count, cp.max_retries, cp.created_at, cp.updated_at),
        )
        self._conn.commit()

    def load(self, checkpoint_id: str) -> Optional[Checkpoint]:
        row = self._conn.execute(
            "SELECT * FROM checkpoints WHERE checkpoint_id = ?", (checkpoint_id,)
        ).fetchone()
        if not row:
            return None
        return Checkpoint(
            checkpoint_id=row[0], request_id=row[1], session_id=row[2],
            current_node=row[3], visited_nodes=json.loads(row[4]),
            state_snapshot=json.loads(row[5]), status=row[6], error=row[7],
            retry_count=row[8], max_retries=row[9], created_at=row[10], updated_at=row[11],
        )

    def delete(self, checkpoint_id: str):
        self._conn.execute("DELETE FROM checkpoints WHERE checkpoint_id = ?", (checkpoint_id,))
        self._conn.commit()

    def list_by_session(self, session_id: str) -> List[Checkpoint]:
        rows = self._conn.execute(
            "SELECT * FROM checkpoints WHERE session_id = ?", (session_id,)
        ).fetchall()
        return [self.load(r[0]) for r in rows if self.load(r[0])]


# 全局单例
_checkpoint_store: Optional[BaseCheckpointStore] = None


def get_checkpoint_store() -> BaseCheckpointStore:
    global _checkpoint_store
    if _checkpoint_store is None:
        redis_url = os.environ.get("REDIS_URL", "")
        if redis_url:
            _checkpoint_store = SQLiteCheckpointStore()  # 未来: RedisCheckpointStore
        else:
            _checkpoint_store = SQLiteCheckpointStore()
    return _checkpoint_store
