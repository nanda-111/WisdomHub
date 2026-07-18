"""
WisdomHub — Word Loader

支持 .docx 格式 (基于 python-docx)。

加载流程:
    Word 文件 → 提取段落文本 + 表格 → 提取元数据 → Document

与其它 Loader 区别:
- 保留段落结构 (每个段落为一个 Section)
- 表格内容转为结构化文本
- 提取文档属性 (标题/作者/修改时间)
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


class WordLoader(BaseLoader):
    """
    Word 文档加载器 (.docx)。

    使用 python-docx 提取:
    - 段落文本 (保留段落结构)
    - 表格内容 (转为文本)
    - 文档属性 (标题/作者/创建时间)

    用法:
        loader = WordLoader()
        doc = loader.load("/path/to/document.docx")
        print(f"Loaded {len(doc.sections)} paragraphs")
    """

    _SUPPORTED_FORMATS = {".docx", ".DOCX"}

    def __init__(self, config: Optional[Any] = None):
        super().__init__(config)

    def supported_formats(self) -> set:
        return self._SUPPORTED_FORMATS

    # ---- 核心接口 ----

    def load(self, source: str, **kwargs) -> Document:
        """
        加载 Word 文档。

        Args:
            source: .docx 文件路径
            **kwargs:
                doc_id: 自定义文档 ID

        Returns:
            Document 实例

        Raises:
            FileNotFoundError: 文件不存在
            ImportError: python-docx 未安装
        """
        file_path = Path(source)
        if not file_path.exists():
            raise FileNotFoundError(f"Word 文件不存在: {source}")

        doc_id = kwargs.get("doc_id", file_path.stem)

        logger.info("WordLoader: 加载 %s", source)

        try:
            from docx import Document as DocxDocument
        except ImportError:
            raise ImportError("python-docx 未安装。请运行: pip install python-docx")

        try:
            docx = DocxDocument(str(file_path))

            # 提取文档属性
            props = docx.core_properties
            title = props.title or file_path.stem
            author = props.author or ""
            created = str(props.created) if props.created else ""
            modified = str(props.modified) if props.modified else ""

            # 提取段落
            sections: List[Section] = []
            text_parts: List[str] = []

            # 段落
            for idx, para in enumerate(docx.paragraphs):
                text = para.text.strip()
                if not text:
                    continue

                # 判断是否为标题
                is_heading = para.style.name.startswith("Heading") if para.style else False
                heading_level = 0
                if is_heading:
                    try:
                        heading_level = int(para.style.name.replace("Heading ", "").strip())
                    except ValueError:
                        heading_level = 1

                sections.append(
                    Section(
                        index=len(sections),
                        text=text,
                        title=text if is_heading else "",
                        metadata={
                            "is_heading": is_heading,
                            "level": heading_level,
                            "style": para.style.name if para.style else "",
                        },
                    )
                )
                text_parts.append(text)

            # 表格
            for table_idx, table in enumerate(docx.tables):
                table_lines = []
                for row in table.rows:
                    cells = [cell.text.strip() for cell in row.cells]
                    table_lines.append(" | ".join(cells))
                table_text = "\n".join(table_lines)

                if table_text.strip():
                    sections.append(
                        Section(
                            index=len(sections),
                            text=table_text,
                            metadata={"is_table": True, "table_index": table_idx},
                        )
                    )
                    text_parts.append(table_text)

            full_text = "\n\n".join(text_parts)

            metadata = DocumentMetadata(
                title=title,
                author=author,
                source_type=SourceType.WORD,
                source_path=str(file_path.absolute()),
                file_size=file_path.stat().st_size,
                page_count=len(sections),
                created_time=created,
                modified_time=modified,
                extra={
                    "paragraph_count": len(docx.paragraphs),
                    "table_count": len(docx.tables),
                    "section_count": len(docx.sections) if docx.sections else 0,
                },
            )

            document = Document(
                id=doc_id,
                content=full_text,
                title=title,
                source=str(file_path.absolute()),
                source_type=SourceType.WORD,
                metadata=metadata,
                sections=sections,
            )

            logger.info("WordLoader: 完成 %s (%d paragraphs, %d chars)", doc_id, len(sections), len(full_text))
            return document

        except Exception as e:
            logger.error("Word 加载失败: %s (%s)", source, e)
            raise
