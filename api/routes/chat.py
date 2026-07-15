"""
POST /api/v1/chat — 对话接口

输入: {"query": "...", "context": [...], "images": [...]}
输出: {"answer": "...", "session_id": "...", "history": [...]}
"""

import sys
from pathlib import Path
from typing import List, Optional

_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

try:
    from fastapi import APIRouter, Depends, HTTPException
    from pydantic import BaseModel, Field
    FASTAPI_AVAILABLE = True
except ImportError:
    FASTAPI_AVAILABLE = False

from utils.logger import get_logger

logger = get_logger(__name__)

# ---- 请求/响应模型 ----

if FASTAPI_AVAILABLE:
    class ChatRequest(BaseModel):
        query: str = Field(..., description="用户问题", min_length=1)
        context: List[str] = Field(default_factory=list, description="文本上下文")
        images: List[str] = Field(default_factory=list, description="图片文件路径")
        session_id: Optional[str] = Field(default=None, description="会话 ID")

    class ChatResponse(BaseModel):
        answer: str = Field(default="", description="模型回答")
        session_id: str = Field(default="", description="会话 ID")
        request_id: str = Field(default="", description="请求 ID")
        history: list = Field(default_factory=list)
        errors: list = Field(default_factory=list)

    router = APIRouter(prefix="/api/v1", tags=["chat"])

    @router.post("/chat", response_model=ChatResponse)
    async def chat(
        request: ChatRequest,
        service=Depends(lambda: _get_service()),
    ):
        """对话接口"""
        try:
            result = await service.chat(
                query=request.query,
                context=request.context,
                images=request.images,
                session_id=request.session_id,
            )
            return ChatResponse(
                answer=result["answer"],
                session_id=result["session_id"],
                request_id=result.get("request_id", ""),
                history=result.get("history", []),
                errors=result.get("errors", []),
            )
        except Exception as e:
            logger.error("/chat 失败: %s", e)
            raise HTTPException(status_code=500, detail=str(e))

    @router.get("/chat/health")
    async def chat_health():
        return {"status": "ok", "service": "chat"}

else:
    router = None


def _get_service():
    """延迟获取 ChatService（避免循环导入）"""
    from api.deps import get_chat_service
    return get_chat_service()
