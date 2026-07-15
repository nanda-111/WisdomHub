"""
POST /api/v1/document/upload — 文档上传接口

支持: PDF, PNG, JPEG
"""

import sys
import tempfile
from pathlib import Path
from typing import Optional

_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

try:
    from fastapi import APIRouter, Depends, HTTPException, UploadFile, File, Form
    from pydantic import BaseModel, Field
    FASTAPI_AVAILABLE = True
except ImportError:
    FASTAPI_AVAILABLE = False

from utils.logger import get_logger

logger = get_logger(__name__)

if FASTAPI_AVAILABLE:
    class DocumentResponse(BaseModel):
        doc_id: str
        page_count: int = 0
        status: str = "unknown"
        error: Optional[str] = None
        metadata: dict = Field(default_factory=dict)

    router = APIRouter(prefix="/api/v1/document", tags=["document"])

    @router.post("/upload", response_model=DocumentResponse)
    async def upload_document(
        file: UploadFile = File(..., description="文档文件 (PDF/PNG/JPEG)"),
        doc_id: Optional[str] = Form(default=None),
        service=Depends(lambda: _get_service()),
    ):
        """上传文档"""
        # 保存上传文件到临时目录
        suffix = Path(file.filename).suffix if file.filename else ".pdf"
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            content = await file.read()
            tmp.write(content)
            tmp_path = tmp.name

        try:
            result = await service.upload_document(tmp_path, doc_id=doc_id)
            return DocumentResponse(
                doc_id=result["doc_id"],
                page_count=result.get("page_count", 0),
                status=result["status"],
                error=result.get("error"),
                metadata=result.get("metadata", {}),
            )
        except Exception as e:
            logger.error("文档上传失败: %s", e)
            raise HTTPException(status_code=500, detail=str(e))
        finally:
            # 清理临时文件
            try:
                Path(tmp_path).unlink(missing_ok=True)
            except Exception:
                pass

    @router.post("/index", response_model=DocumentResponse)
    async def index_document(
        file: UploadFile = File(...),
        doc_id: Optional[str] = Form(default=None),
        service=Depends(lambda: _get_service()),
    ):
        """上传并索引文档"""
        suffix = Path(file.filename).suffix if file.filename else ".pdf"
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            content = await file.read()
            tmp.write(content)
            tmp_path = tmp.name

        try:
            result = await service.index_document(tmp_path, doc_id=doc_id)
            return DocumentResponse(
                doc_id=result["doc_id"],
                page_count=result.get("page_count", 0),
                status=result["status"],
                error=result.get("error"),
            )
        except Exception as e:
            logger.error("文档索引失败: %s", e)
            raise HTTPException(status_code=500, detail=str(e))
        finally:
            try:
                Path(tmp_path).unlink(missing_ok=True)
            except Exception:
                pass

    @router.get("/list")
    async def list_documents(
        service=Depends(lambda: _get_service()),
    ):
        """列出已上传文档"""
        docs = service.list_documents()
        return {"documents": docs, "count": len(docs)}

    @router.get("/health")
    async def doc_health():
        return {"status": "ok", "service": "document"}

else:
    router = None


def _get_service():
    from api.deps import get_document_service
    return get_document_service()
