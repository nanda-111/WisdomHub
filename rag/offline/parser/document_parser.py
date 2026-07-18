"""
WisdomHub — Document Parser

统一文档解析器。

职责:
- 识别文档结构 (章节/标题/列表)
- 执行 OCR (图片文档)
- 提取结构化信息 (表格/公式)

不负责:
- 文件 I/O (Loader 职责)
- 内容清洗 (Cleaner 职责)
- 分块 (Splitter 职责)
- Embedding (Embedding 服务职责)
"""

from __future__ import annotations

import re
import sys
from pathlib import Path
from typing import Any, List, Optional

_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from rag.offline.parser.base import BaseParser
from rag.offline.models.document import Document, Section, SourceType
from utils.logger import get_logger

logger = get_logger(__name__)


class DocumentParser(BaseParser):
    """
    统一文档解析器。

    根据 source_type 执行不同的解析策略:
    - PDF: 识别标题/章节结构
    - IMAGE: 执行 OCR
    - WORD: 识别标题层级/列表
    - EXCEL: 识别表头

    用法:
        parser = DocumentParser(ocr_language="chi_sim+eng")
        doc = parser.parse(raw_document)

        # 对图片执行 OCR
        image_doc = loader.load("scan.png")
        parsed = parser.parse(image_doc)  # 自动触发 OCR
    """

    # 标题模式 (Markdown 风格)
    HEADING_PATTERN = re.compile(r'^#{1,6}\s+(.+)$', re.MULTILINE)

    # 列表模式
    LIST_PATTERN = re.compile(r'^[\s]*[-*+]\s+(.+)$', re.MULTILINE)
    NUMBERED_LIST_PATTERN = re.compile(r'^[\s]*\d+[.)]\s+(.+)$', re.MULTILINE)

    def __init__(
        self,
        ocr_enabled: bool = True,
        ocr_language: str = "chi_sim+eng",
        detect_structure: bool = True,
        config: Optional[Any] = None,
    ):
        """
        Args:
            ocr_enabled:      是否对图片文档执行 OCR
            ocr_language:     OCR 语言 (Tesseract 格式)
            detect_structure: 是否识别文档结构 (标题/列表/章节)
            config:           额外配置
        """
        super().__init__(config)
        self.ocr_enabled = ocr_enabled
        self.ocr_language = ocr_language
        self.detect_structure = detect_structure

    # ---- 核心接口 ----

    def parse(self, document: Document, **kwargs) -> Document:
        """
        解析文档。

        Args:
            document: 原始 Document (来自 Loader)
            **kwargs:
                force_ocr:    强制执行 OCR (忽略 source_type)
                ocr_language: 覆盖 OCR 语言

        Returns:
            结构化后的 Document
        """
        force_ocr = kwargs.get("force_ocr", False)
        ocr_lang = kwargs.get("ocr_language", self.ocr_language)

        logger.info(
            "DocumentParser: 解析 %s (type=%s, sections=%d)",
            document.id, document.source_type.value, len(document.sections),
        )

        if document.source_type == SourceType.IMAGE:
            if self.ocr_enabled or force_ocr:
                document = self._parse_image_ocr(document, ocr_lang)

        elif document.source_type == SourceType.PDF:
            document = self._parse_pdf_structure(document)

        elif document.source_type == SourceType.WORD:
            document = self._parse_word_structure(document)

        elif document.source_type == SourceType.EXCEL:
            document = self._parse_excel_structure(document)

        # 通用: 识别文档结构
        if self.detect_structure:
            document = self._detect_structure(document)

        # 更新 content
        if document.sections:
            document.content = "\n\n".join(s.text for s in document.sections)

        return document

    # ---- 内部解析方法 ----

    def _parse_image_ocr(self, document: Document, language: str) -> Document:
        """对图片文档执行 OCR"""
        logger.info("执行 OCR: %s (lang=%s)", document.id, language)

        for section in document.sections:
            if section.image_path and not section.metadata.get("ocr_text"):
                ocr_text = self._run_ocr(section.image_path, language)
                if ocr_text:
                    section.text = ocr_text
                    section.metadata["ocr_text"] = ocr_text
                    section.metadata["ocr_engine"] = "tesseract"

        # 更新全文
        document.content = "\n\n".join(s.text for s in document.sections)
        document.metadata.extra["ocr_performed"] = True
        document.metadata.extra["ocr_language"] = language

        return document

    def _run_ocr(self, image_path: str, language: str) -> str:
        """执行 OCR (Tesseract)"""
        try:
            import pytesseract
            from PIL import Image

            img = Image.open(image_path)
            text = pytesseract.image_to_string(img, lang=language)
            logger.debug("OCR 完成: %s → %d chars", image_path, len(text))
            return text.strip()

        except ImportError:
            logger.debug("pytesseract 未安装，跳过 OCR")
            return ""
        except Exception as e:
            logger.warning("OCR 失败: %s (%s)", image_path, e)
            return ""

    def _parse_pdf_structure(self, document: Document) -> Document:
        """识别 PDF 文档结构"""
        for section in document.sections:
            text = section.text
            if not text:
                continue

            # 检测章节标题 (常见模式)
            # "第X章" / "Chapter X" / "X. 标题" / "X.X 标题"
            lines = text.split("\n")
            first_line = lines[0].strip() if lines else ""

            chapter_patterns = [
                r'^第[一二三四五六七八九十\d]+章',
                r'^Chapter\s+\d+',
                r'^\d+[\.\s]\s+\w',
                r'^\d+\.\d+\s+\w',
            ]

            for pattern in chapter_patterns:
                if re.match(pattern, first_line):
                    section.title = first_line
                    section.metadata["is_chapter_start"] = True
                    break

        return document

    def _parse_word_structure(self, document: Document) -> Document:
        """识别 Word 文档结构"""
        # 标题提取已在 WordLoader 中完成
        # 这里做额外处理: 构建目录
        headings = [
            s for s in document.sections
            if s.metadata.get("is_heading") and s.title
        ]

        if headings:
            toc = "Table of Contents:\n" + "\n".join(
                f"{'  ' * (s.metadata.get('level', 1) - 1)}- {s.title}"
                for s in headings
            )
            document.metadata.extra["toc"] = toc
            document.metadata.extra["heading_count"] = len(headings)

        return document

    def _parse_excel_structure(self, document: Document) -> Document:
        """识别 Excel 结构"""
        for section in document.sections:
            lines = section.text.split("\n")
            # 跳过 Sheet 名称行
            data_lines = [l for l in lines if not l.startswith("[Sheet:")]
            if data_lines:
                # 第一行数据通常是表头
                section.metadata["header"] = data_lines[0] if data_lines else ""
                section.metadata["data_rows"] = len(data_lines) - 1

        return document

    def _detect_structure(self, document: Document) -> Document:
        """通用文档结构识别"""
        # 识别 Markdown 风格的标题
        headings = self.HEADING_PATTERN.findall(document.content)
        if headings:
            document.metadata.extra["detected_headings"] = headings[:20]

        # 统计列表项
        list_items = self.LIST_PATTERN.findall(document.content)
        numbered_items = self.NUMBERED_LIST_PATTERN.findall(document.content)
        if list_items or numbered_items:
            document.metadata.extra["list_count"] = len(list_items) + len(numbered_items)

        return document
