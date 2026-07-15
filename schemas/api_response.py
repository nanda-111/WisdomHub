"""
WisdomHub — Unified API Response

所有 API 返回的标准格式。

格式:
    {
        "success": true,
        "data": {...},
        "error": null,
        "request_id": "req_xxx",
        "timestamp": "2026-07-15T..."
    }
"""

import uuid
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Dict, List, Optional


@dataclass
class APIResponse:
    """统一 API 响应"""

    success: bool = True
    data: Any = None
    error: Optional[str] = None
    error_code: Optional[str] = None
    request_id: str = field(default_factory=lambda: f"req_{uuid.uuid4().hex[:12]}")
    timestamp: str = field(default_factory=lambda: datetime.now().isoformat())
    meta: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "success": self.success,
            "data": self.data,
            "error": self.error,
            "error_code": self.error_code,
            "request_id": self.request_id,
            "timestamp": self.timestamp,
            "meta": self.meta,
        }

    @classmethod
    def ok(cls, data: Any = None, **meta) -> "APIResponse":
        return cls(success=True, data=data, meta=meta)

    @classmethod
    def fail(cls, error: str, error_code: str = "INTERNAL_ERROR", data: Any = None) -> "APIResponse":
        return cls(success=False, data=data, error=error, error_code=error_code)

    @classmethod
    def not_found(cls, resource: str) -> "APIResponse":
        return cls(success=False, error=f"{resource} not found", error_code="NOT_FOUND")


@dataclass
class ChatData:
    """增强型 Chat 响应数据 — 企业知识库引用"""

    answer: str = ""
    sources: List[Dict[str, Any]] = field(default_factory=list)
    """来源引用: [{"doc_id": "...", "page": 3, "text": "...", "score": 0.95}]"""

    pages: List[int] = field(default_factory=list)
    """引用的页面索引"""

    images: List[str] = field(default_factory=list)
    """关联的图片路径"""

    confidence: float = 0.0
    """答案置信度"""

    session_id: str = ""
    request_id: str = ""
    history: List[Dict] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "answer": self.answer,
            "sources": self.sources[:10],
            "pages": self.pages[:20],
            "images": self.images[:10],
            "confidence": self.confidence,
            "session_id": self.session_id,
            "request_id": self.request_id,
            "history": self.history[-5:],
        }

    @classmethod
    def from_workflow_result(cls, result: dict) -> "ChatData":
        """从 Workflow 结果构建增强型响应"""
        return cls(
            answer=result.get("answer", ""),
            session_id=result.get("session_id", ""),
            request_id=result.get("request_id", ""),
            history=result.get("history", []),
            confidence=0.85 if result.get("answer") else 0.0,
        )
