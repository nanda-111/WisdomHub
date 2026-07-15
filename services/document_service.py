"""
WisdomHub — Document Service

职责: 文档上传 → 解析 → 分块 → 索引 → 可检索

流程:
    File → Parser → Document → Splitter → Chunk → Retriever.add_documents()
"""

import sys
import os
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from utils.logger import get_logger

logger = get_logger(__name__)


class DocumentService:
    """
    文档服务 — 管理文档生命周期。

    功能:
    - upload_document(): 上传 → 解析 → 存储元数据
    - index_document():  解析 → 分块 → 向量化 → 索引
    - list_documents():  列出已上传文档
    """

    def __init__(
        self,
        upload_dir: str = "./uploads",
        parse_dir: str = "./tmp/parsed",
        retriever=None,
    ):
        """
        Args:
            upload_dir: 上传文件存储目录
            parse_dir:  解析结果目录
            retriever:  BaseRetriever 实例 (用于索引)
        """
        self.upload_dir = Path(upload_dir)
        self.parse_dir = Path(parse_dir)
        self.retriever = retriever
        self.upload_dir.mkdir(parents=True, exist_ok=True)
        self.parse_dir.mkdir(parents=True, exist_ok=True)
        self._documents: Dict[str, dict] = {}  # 内存中的文档元数据

    async def upload_document(
        self,
        file_path: str,
        doc_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        上传并解析文档。

        Args:
            file_path: 文件路径
            doc_id:    文档 ID (默认自动生成)

        Returns:
            {
                "doc_id": str,
                "page_count": int,
                "metadata": dict,
                "status": "parsed",
            }
        """
        doc_id = doc_id or f"doc_{uuid.uuid4().hex[:12]}"
        path = Path(file_path)

        if not path.exists():
            return {"doc_id": doc_id, "status": "error", "error": f"File not found: {file_path}"}

        logger.info("DocumentService: uploading %s → %s", file_path, doc_id)

        # 解析文档
        from multimodal.processors.document_processor import DocumentProcessor

        processor = DocumentProcessor()
        processor.output_dir = str(self.parse_dir)

        try:
            media_doc = processor.process(file_path, doc_id=doc_id)

            # 存储元数据
            self._documents[doc_id] = {
                "doc_id": doc_id,
                "source": file_path,
                "page_count": media_doc.page_count,
                "metadata": media_doc.metadata,
                "status": "parsed",
            }

            return {
                "doc_id": doc_id,
                "page_count": media_doc.page_count,
                "metadata": media_doc.metadata,
                "status": "parsed",
            }

        except Exception as e:
            logger.error("DocumentService.upload 失败: %s", e)
            return {"doc_id": doc_id, "status": "error", "error": str(e)}

    async def index_document(
        self,
        file_path: str,
        doc_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        索引文档（解析 → 分块 → 添加到 Retriever）。

        Args:
            file_path: 文件路径
            doc_id:    文档 ID

        Returns:
            {"doc_id": str, "chunk_count": int, "status": "indexed"}
        """
        doc_id = doc_id or f"doc_{uuid.uuid4().hex[:12]}"

        logger.info("DocumentService: indexing %s", file_path)

        # Step 1: 解析
        from rag.parser.pdf_parser import PDFParser
        from rag.splitter.document_splitter import DocumentSplitter

        path = Path(file_path)
        if path.suffix.lower() == ".pdf":
            parser = PDFParser(output_dir=str(self.parse_dir))
            document = parser.parse(file_path, doc_id=doc_id)
        else:
            return {"doc_id": doc_id, "status": "error", "error": "Unsupported format"}

        # Step 2: 分块
        splitter = DocumentSplitter(strategy="page")
        chunks = splitter.split(document)

        # Step 3: 索引（如果有 Retriever）
        if self.retriever:
            from rag.schemas.document import Document
            doc_for_retriever = Document(
                id=doc_id,
                content=document.full_text,
                source=file_path,
            )
            self.retriever.add_documents([doc_for_retriever])

        return {
            "doc_id": doc_id,
            "page_count": document.page_count,
            "chunk_count": len(chunks),
            "status": "indexed",
        }

    def list_documents(self) -> List[Dict[str, Any]]:
        """列出已上传的文档"""
        return list(self._documents.values())

    def get_document(self, doc_id: str) -> Optional[Dict[str, Any]]:
        """获取文档元数据"""
        return self._documents.get(doc_id)
