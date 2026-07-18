"""
WisdomHub — PDF Loader

基于 PyMuPDF (pymupdf) 实现。

加载流程:
    PDF 文件 → 逐页提取文本 + 渲染图像 → 提取元数据 → Document

与旧 rag/parser/pdf_parser.py 的区别:
- 旧: PDFParser.parse() → rag.schemas.Document (旧模型)
- 新: PDFLoader.load() → rag.offline.models.Document (统一模型)
- 新: 不在 Loader 中做内容清洗 (交给 Cleaner)
- 新: 不在 Loader 中做分块 (交给 Splitter)
- 新: 不在 Loader 中做 OCR (交给 Parser 或 ImageLoader)

迁移自: rag/parser/pdf_parser.py
"""

from __future__ import annotations

import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, List, Optional

_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from rag.offline.loaders.base import BaseLoader
from rag.offline.models.document import Document, DocumentMetadata, Section, SourceType
from utils.logger import get_logger

logger = get_logger(__name__)


class PDFLoader(BaseLoader):
    """
    PDF 文档加载器。

    使用 PyMuPDF 提取:
    - 逐页文本
    - 页面渲染图像 (PNG)
    - 文档元数据 (标题/作者/页数/文件大小)

    用法:
        loader = PDFLoader(image_dpi=144, max_pages=1000)
        doc = loader.load("/path/to/document.pdf")
        print(f"Loaded {doc.page_count} pages, {doc.content_length} chars")
    """

    # 支持的格式
    _SUPPORTED_FORMATS = {".pdf", ".PDF"}

    def __init__(
        self,
        image_dpi: int = 144,
        max_pages: int = 1000,
        max_chars_per_page: int = 100000,
        keep_images: bool = True,
        extract_images_dir: Optional[str] = None,
        config: Optional[Any] = None,
    ):
        """
        Args:
            image_dpi:          页面渲染 DPI (默认 144)
            max_pages:          最大解析页数 (默认 1000)
            max_chars_per_page: 每页最大字符数 (截断)
            keep_images:        是否渲染并保留页面图像
            extract_images_dir: 图像输出目录 (None=不保存)
            config:             额外配置
        """
        super().__init__(config)
        self.image_dpi = image_dpi
        self.max_pages = max_pages
        self.max_chars_per_page = max_chars_per_page
        self.keep_images = keep_images
        self.extract_images_dir = extract_images_dir

    def supported_formats(self) -> set:
        return self._SUPPORTED_FORMATS

    # ---- 核心接口 ----

    def load(self, source: str, **kwargs) -> Document:
        """
        加载 PDF 文档。

        Args:
            source: PDF 文件路径
            **kwargs:
                doc_id:   自定义文档 ID
                password: PDF 密码 (加密文档)

        Returns:
            Document 实例 (含全部页面文本 + 元数据)

        Raises:
            FileNotFoundError: PDF 文件不存在
            ImportError: PyMuPDF 未安装
        """
        pdf_path = Path(source)
        if not pdf_path.exists():
            raise FileNotFoundError(f"PDF 文件不存在: {source}")

        doc_id = kwargs.get("doc_id", pdf_path.stem)
        password = kwargs.get("password", None)

        logger.info("PDFLoader: 加载 %s", source)

        # 检查 PyMuPDF
        try:
            import pymupdf
        except ImportError:
            raise ImportError("PyMuPDF 未安装。请运行: pip install pymupdf")

        # 图像输出目录
        image_dir = None
        if self.keep_images and self.extract_images_dir:
            image_dir = Path(self.extract_images_dir) / doc_id
            image_dir.mkdir(parents=True, exist_ok=True)

        sections: List[Section] = []
        full_text_parts: List[str] = []

        try:
            with pymupdf.open(str(pdf_path)) as pdf:
                # 文档级元数据
                pdf_meta = pdf.metadata
                actual_pages = min(len(pdf), self.max_pages)

                for page_idx in range(actual_pages):
                    page = pdf[page_idx]

                    # 提取文本
                    page_text = page.get_text("text")
                    page_text = self._normalize_text(page_text)
                    page_text = page_text[:self.max_chars_per_page]

                    full_text_parts.append(page_text)

                    # 渲染页面图像
                    image_path = ""
                    if self.keep_images and image_dir:
                        img_file = image_dir / f"{doc_id}_p{page_idx}.png"
                        if not img_file.exists():
                            pix = page.get_pixmap(dpi=self.image_dpi)
                            pix.save(str(img_file))
                        image_path = str(img_file)

                    sections.append(
                        Section(
                            index=page_idx,
                            text=page_text,
                            image_path=image_path,
                            metadata={
                                "page_number": page_idx + 1,  # 1-based
                            },
                        )
                    )

            full_text = "\n\n".join(full_text_parts)

            # 构建元数据
            metadata = DocumentMetadata(
                title=pdf_meta.get("title", "") or pdf_path.stem,
                author=pdf_meta.get("author", ""),
                source_type=SourceType.PDF,
                source_path=str(pdf_path.absolute()),
                file_size=pdf_path.stat().st_size,
                page_count=actual_pages,
                extra={
                    "format": pdf_meta.get("format", "PDF"),
                    "creator": pdf_meta.get("creator", ""),
                    "producer": pdf_meta.get("producer", ""),
                    "dpi": self.image_dpi,
                },
            )

            document = Document(
                id=doc_id,
                content=full_text,
                title=metadata.title,
                source=str(pdf_path.absolute()),
                source_type=SourceType.PDF,
                metadata=metadata,
                sections=sections,
            )

            logger.info(
                "PDFLoader: 完成 %s (%d pages, %d chars)",
                doc_id, actual_pages, len(full_text),
            )
            return document

        except Exception as e:
            logger.error("PDF 加载失败: %s (%s)", source, e)
            raise

    # ---- 内部方法 ----

    @staticmethod
    def _normalize_text(text: str) -> str:
        """基础文本规范化 (不涉及清洗逻辑)"""
        if not text:
            return ""
        # 统一换行符
        text = text.replace("\r\n", "\n").replace("\r", "\n")
        # 压缩连续空行 (保留段落结构)
        while "\n\n\n" in text:
            text = text.replace("\n\n\n", "\n\n")
        return text.strip()

    def load_batch(self, paths: List[str], **kwargs) -> List[Document]:
        """批量加载 PDF 文件"""
        documents = []
        for path in paths:
            try:
                doc = self.load(path, **kwargs)
                documents.append(doc)
            except Exception as e:
                logger.error("批量加载跳过 %s: %s", path, e)
        return documents
