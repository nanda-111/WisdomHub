"""
WisdomHub — Unified Document & Chunk Models

企业级统一数据模型。

支持:
- PDF 文档（含页码、图片路径）
- Word 文档（含段落结构）
- Excel 表格（含 Sheet 信息）
- 网页内容（含 URL 元数据）
- 图片 OCR 结果（含识别文本、置信度）

设计原则:
1. Document 是加载/解析的最小单元
2. Chunk 是 Embedding/检索的最小单元
3. metadata 使用扁平 dict，避免深层嵌套
4. 所有时间字段使用 ISO 8601 格式字符串
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Dict, List, Optional


# ============================================================
# 枚举
# ============================================================

class SourceType(str, Enum):
    """文档来源类型"""
    PDF = "pdf"
    WORD = "word"
    EXCEL = "excel"
    IMAGE = "image"
    WEB = "web"
    TEXT = "text"
    MARKDOWN = "markdown"
    UNKNOWN = "unknown"


# ============================================================
# Document
# ============================================================

@dataclass
class DocumentMetadata:
    """
    文档元数据。

    扁平化设计，避免深层嵌套影响检索过滤效率。
    """
    title: str = ""
    """文档标题"""

    author: str = ""
    """作者"""

    source_type: SourceType = SourceType.UNKNOWN
    """来源类型"""

    source_path: str = ""
    """来源路径 (文件路径 / URL)"""

    file_size: int = 0
    """文件大小 (bytes)"""

    page_count: int = 0
    """总页数 (PDF/Word 适用)"""

    language: str = ""
    """文档语言 (zh/en/auto)"""

    created_time: str = ""
    """文档创建时间 (ISO 8601)"""

    modified_time: str = ""
    """文档修改时间 (ISO 8601)"""

    extra: Dict[str, Any] = field(default_factory=dict)
    """扩展元数据 (格式特定字段)"""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "title": self.title,
            "author": self.author,
            "source_type": self.source_type.value,
            "source_path": self.source_path,
            "file_size": self.file_size,
            "page_count": self.page_count,
            "language": self.language,
            "created_time": self.created_time,
            "modified_time": self.modified_time,
            **self.extra,
        }


@dataclass
class Document:
    """
    统一文档模型。

    表示一个完整的文档（PDF 文件 / Word 文档 / 网页等）。

    Attributes:
        id:          文档唯一标识
        content:     文档全文文本
        title:       文档标题
        source:      来源标识 (文件路径 / URL)
        source_type: 来源类型枚举
        metadata:     结构化元数据
        sections:    章节/页面内容 (可选，大文档按需加载)
    """

    id: str = field(default_factory=lambda: f"doc_{uuid.uuid4().hex[:12]}")
    """文档唯一标识"""

    content: str = ""
    """文档全文文本（清洗后）"""

    title: str = ""
    """文档标题"""

    source: str = ""
    """来源路径或 URL"""

    source_type: SourceType = SourceType.UNKNOWN
    """来源类型"""

    metadata: DocumentMetadata = field(default_factory=DocumentMetadata)
    """结构化元数据"""

    sections: List["Section"] = field(default_factory=list)
    """章节列表 (按页/按段落组织，可选)"""

    @property
    def content_length(self) -> int:
        """全文长度 (字符数)"""
        return len(self.content)

    @property
    def is_empty(self) -> bool:
        """文档是否为空"""
        return len(self.content.strip()) == 0

    @property
    def page_count(self) -> int:
        """页面数"""
        return self.metadata.page_count or len(self.sections)

    def get_section_texts(self) -> List[str]:
        """获取所有章节文本"""
        if self.sections:
            return [s.text for s in self.sections]
        return [self.content] if self.content else []

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "title": self.title,
            "source": self.source,
            "source_type": self.source_type.value,
            "content_length": self.content_length,
            "page_count": self.page_count,
            "metadata": self.metadata.to_dict(),
        }

    def __repr__(self) -> str:
        return (
            f"Document(id='{self.id}', title='{self.title[:30]}', "
            f"type={self.source_type.value}, len={self.content_length})"
        )


# ============================================================
# Section (页面/段落)
# ============================================================

@dataclass
class Section:
    """
    文档章节/页面。

    表示文档中的逻辑分区: 页面 (PDF) / 段落 (Word) / Sheet (Excel)。

    Attributes:
        index:       序号 (0-based)
        text:        文本内容
        title:       章节标题 (可选)
        image_path:  关联图片路径 (PDF 渲染页 / 截图)
        metadata:    扩展元数据
    """

    index: int
    """序号 (0-based)"""

    text: str = ""
    """文本内容"""

    title: str = ""
    """章节标题"""

    image_path: str = ""
    """关联图片路径"""

    metadata: Dict[str, Any] = field(default_factory=dict)
    """扩展元数据:
        - page_number: 页码 (PDF)
        - sheet_name:  工作表名 (Excel)
        - level:       标题级别 (Word/Web)
        - ocr_text:    OCR 文本 (图片)
    """

    def has_image(self) -> bool:
        return bool(self.image_path)

    def has_text(self) -> bool:
        return len(self.text.strip()) > 0

    def __repr__(self) -> str:
        preview = self.text[:30].replace("\n", " ") + "..." if len(self.text) > 30 else self.text
        return f"Section(idx={self.index}, title='{self.title}', text='{preview}')"


# ============================================================
# Chunk
# ============================================================

@dataclass
class Chunk:
    """
    文档分块 — RAG 的最小检索单元。

    由 Splitter 从 Document 生成，经 Embedding 服务向量化后存入向量数据库。

    Attributes:
        id:            Chunk 唯一标识
        document_id:   所属 Document ID
        content:       文本内容
        embedding:     向量嵌入 (由 Embedding 服务填充)
        chunk_index:   在文档中的序号 (0-based)
        start_char:    在源文档中的起始字符位置
        end_char:      在源文档中的结束字符位置
        metadata:      检索元数据
    """

    id: str = field(default_factory=lambda: f"chunk_{uuid.uuid4().hex[:16]}")
    """Chunk 唯一标识"""

    document_id: str = ""
    """所属 Document ID"""

    content: str = ""
    """文本内容"""

    embedding: Optional[List[float]] = None
    """向量嵌入 (由 Embedding 服务填充，检索时使用)"""

    chunk_index: int = 0
    """在文档中的序号 (0-based)"""

    start_char: int = 0
    """在源文档中的起始字符位置"""

    end_char: int = 0
    """在源文档中的结束字符位置"""

    metadata: Dict[str, Any] = field(default_factory=dict)
    """检索元数据:
        - document_id: 所属文档
        - page:        来源页码
        - section:     章节标题
        - source_type: 来源类型
        - source:      来源路径
        - chunk_size:  块大小
        - token_count: token 估计数
    """

    @property
    def content_length(self) -> int:
        """文本长度"""
        return len(self.content)

    @property
    def is_embedded(self) -> bool:
        """是否已有嵌入向量"""
        return self.embedding is not None and len(self.embedding) > 0

    @property
    def embedding_dim(self) -> Optional[int]:
        """嵌入向量维度"""
        return len(self.embedding) if self.is_embedded else None

    def to_dict(self, include_embedding: bool = False) -> Dict[str, Any]:
        """导出为字典"""
        result = {
            "id": self.id,
            "document_id": self.document_id,
            "content": self.content[:200] + "..." if len(self.content) > 200 else self.content,
            "content_length": self.content_length,
            "chunk_index": self.chunk_index,
            "is_embedded": self.is_embedded,
            "metadata": self.metadata,
        }
        if include_embedding and self.embedding:
            result["embedding_dim"] = len(self.embedding)
            result["embedding_preview"] = self.embedding[:5]
        return result

    def __repr__(self) -> str:
        preview = self.content[:40].replace("\n", " ") + "..." if len(self.content) > 40 else self.content
        emb = f" [dim={self.embedding_dim}]" if self.is_embedded else ""
        return f"Chunk(id='{self.id}', doc='{self.document_id}', idx={self.chunk_index}{emb})"


# ============================================================
# 向后兼容 (从旧 rag/schemas/ 迁移)
# ============================================================

# 保留旧名称作为别名，确保渐进式迁移期间旧代码不受影响
from rag.schemas.document import Document as LegacyDocument
from rag.schemas.document import PageContent
from rag.schemas.chunk import Chunk as LegacyChunk
from rag.schemas.chunk import SearchResult
