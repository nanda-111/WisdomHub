"""
WisdomHub — Document Processor

负责: 文档文件 (PDF/图片目录) → MediaDocument

基于 rag/parser/pdf_parser.py + image_parser.py 构建，
输出统一的多模态文档结构。

从 mydatasets/base_dataset.py 的 extract_content / load_processed_content
提取而来，但使用新的 MediaDocument 数据结构。
"""

import sys
from pathlib import Path
from typing import Any, List, Optional

_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from multimodal.interfaces.base_processor import BaseProcessor
from multimodal.schemas.media import ImageContent, MediaDocument
from utils.logger import get_logger

logger = get_logger(__name__)


class DocumentProcessor(BaseProcessor):
    """
    文档处理器 — 统一处理 PDF/图片/文本文件。

    委托给 rag/parser/ 中的解析器:
    - PDF → PDFParser → MediaDocument
    - Image → ImageParser → MediaDocument

    用法:
        processor = DocumentProcessor(output_dir="./tmp/docs")
        doc = processor.process("/path/to/document.pdf")
        print(f"Processed {doc.page_count} pages")
    """

    def __init__(self, config: Optional[Any] = None):
        super().__init__(config)
        self.output_dir = "./tmp/processed"

    def process(
        self,
        input_data: Any,
        doc_id: Optional[str] = None,
        **kwargs,
    ) -> MediaDocument:
        """
        处理文档文件。

        Args:
            input_data: 文件路径 (PDF/图片/目录)
            doc_id:     文档 ID
            **kwargs:   传递给底层 parser 的参数

        Returns:
            MediaDocument
        """
        path = Path(input_data)
        if not path.exists():
            raise FileNotFoundError(f"文件不存在: {input_data}")

        ext = path.suffix.lower()

        if ext == ".pdf":
            return self._process_pdf(str(path), doc_id, **kwargs)
        elif ext in (".png", ".jpg", ".jpeg", ".gif", ".webp", ".bmp"):
            return self._process_image(str(path), doc_id, **kwargs)
        elif path.is_dir():
            return self._process_directory(str(path), doc_id, **kwargs)
        else:
            raise ValueError(f"不支持的文档格式: {ext}")

    def _process_pdf(
        self,
        pdf_path: str,
        doc_id: Optional[str],
        **kwargs,
    ) -> MediaDocument:
        """PDF → MediaDocument（委托 PDFParser）"""
        from rag.parser.pdf_parser import PDFParser

        pdf_parser = PDFParser(
            output_dir=kwargs.get("output_dir", self.output_dir),
            image_dpi=kwargs.get("image_dpi", 144),
            max_pages=kwargs.get("max_pages", 1000),
            max_chars_per_page=kwargs.get("max_chars_per_page", 100000),
        )

        document = pdf_parser.parse(pdf_path, doc_id=doc_id)

        # 转换为 MediaDocument
        images = []
        texts = []
        for page in document.pages:
            if page.image_path:
                images.append(
                    ImageContent(
                        id=f"{document.id}_p{page.page_index}",
                        path=page.image_path,
                        format="png",
                        metadata={"page_index": page.page_index},
                    )
                )
            texts.append(page.text)

        return MediaDocument(
            id=document.id,
            images=images,
            texts=texts,
            metadata={
                **document.metadata,
                "source": document.source,
            },
        )

    def _process_image(
        self,
        image_path: str,
        doc_id: Optional[str],
        **kwargs,
    ) -> MediaDocument:
        """单张图片 → MediaDocument"""
        from rag.parser.image_parser import ImageParser

        img_parser = ImageParser()
        document = img_parser.parse(image_path, doc_id=doc_id)

        images = [
            ImageContent(
                id=f"{document.id}_0",
                path=image_path,
                format=document.metadata.get("format", ""),
                width=document.metadata.get("width", 0),
                height=document.metadata.get("height", 0),
                size_bytes=document.metadata.get("file_size", 0),
            )
        ]

        return MediaDocument(
            id=document.id,
            images=images,
            texts=[],
            metadata=document.metadata,
        )

    def _process_directory(
        self,
        dir_path: str,
        doc_id: Optional[str],
        **kwargs,
    ) -> MediaDocument:
        """图片目录 → MediaDocument"""
        from rag.parser.image_parser import ImageParser

        img_parser = ImageParser()
        document = img_parser.parse_directory(dir_path, doc_id=doc_id)

        images = []
        for page in document.pages:
            if page.image_path:
                images.append(
                    ImageContent(
                        id=f"{document.id}_p{page.page_index}",
                        path=page.image_path,
                        metadata={"page_index": page.page_index},
                    )
                )

        return MediaDocument(
            id=document.id,
            images=images,
            texts=[],
            metadata=document.metadata,
        )

    def validate(self, input_data: Any) -> bool:
        """验证文件格式是否支持"""
        if not isinstance(input_data, (str, Path)):
            return False
        path = Path(input_data)
        if not path.exists():
            return False
        ext = path.suffix.lower()
        return ext in (".pdf", ".png", ".jpg", ".jpeg", ".gif", ".webp", ".bmp") or path.is_dir()
