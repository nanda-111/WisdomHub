"""
WisdomHub — Multimodal Document Model

统一多模态文档数据模型。

类型:
- TEXT:      纯文本 Chunk
- IMAGE:     图片 (含 OCR 文本)
- TABLE:     表格 (结构化数据)
- PDF_PAGE:  PDF 页面 (文本 + 图像 + 布局)
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional, Tuple


class ModalType(str, Enum):
    """模态类型"""
    TEXT = "text"
    IMAGE = "image"
    TABLE = "table"
    PDF_PAGE = "pdf_page"
    CHART = "chart"
    MIXED = "mixed"


@dataclass
class BoundingBox:
    """边界框"""
    x: float = 0.0
    y: float = 0.0
    width: float = 0.0
    height: float = 0.0

    def to_dict(self) -> dict:
        return {"x": self.x, "y": self.y, "width": self.width, "height": self.height}


@dataclass
class LayoutRegion:
    """布局区域"""
    region_type: str = ""       # text / image / table / chart / header / footer
    bbox: BoundingBox = field(default_factory=BoundingBox)
    content: str = ""
    confidence: float = 0.0

    def to_dict(self) -> dict:
        return {
            "type": self.region_type,
            "bbox": self.bbox.to_dict(),
            "content": self.content[:200] if self.content else "",
            "confidence": self.confidence,
        }


@dataclass
class MultimodalDocument:
    """
    多模态文档单元。

    统一表示: 文本 Chunk / 图片 / 表格 / PDF 页面。

    Attributes:
        id:            唯一标识
        modal_type:    模态类型
        content:       文本内容
        text_content:  纯文本 (OCR 结果 / 原始文本)
        image_path:    图片路径
        image_vector:  图像 Embedding (CLIP/ColPali)
        text_vector:   文本 Embedding (BGE-M3)
        metadata:      扩展元数据
        page_number:   页码
        layout:        页面布局分析结果
        table_data:    表格结构化数据
    """

    id: str = field(default_factory=lambda: f"mmd_{uuid.uuid4().hex[:12]}")
    modal_type: ModalType = ModalType.TEXT
    content: str = ""
    text_content: str = ""
    image_path: str = ""
    image_vector: Optional[List[float]] = None
    text_vector: Optional[List[float]] = None
    metadata: Dict[str, Any] = field(default_factory=dict)
    page_number: int = 0
    layout: List[LayoutRegion] = field(default_factory=list)
    table_data: Dict[str, Any] = field(default_factory=dict)
    score: float = 0.0

    @property
    def has_image(self) -> bool:
        return bool(self.image_path)

    @property
    def has_text(self) -> bool:
        return bool(self.text_content or self.content)

    @property
    def has_layout(self) -> bool:
        return len(self.layout) > 0

    def to_search_dict(self) -> Dict[str, Any]:
        """导出为检索结果格式"""
        return {
            "id": self.id,
            "type": self.modal_type.value,
            "content": self.content[:500],
            "text_content": self.text_content[:500],
            "image_path": self.image_path,
            "page_number": self.page_number,
            "score": self.score,
            "metadata": self.metadata,
            "has_layout": self.has_layout,
        }

    def to_milvus_payload(self) -> Dict[str, Any]:
        """导出为 Milvus 插入数据"""
        return {
            "id": self.id,
            "document_id": self.metadata.get("document_id", ""),
            "type": self.modal_type.value,
            "content": self.content[:65535],
            "text_content": self.text_content[:65535],
            "image_path": self.image_path,
            "page_number": self.page_number,
            "metadata": {
                **self.metadata,
                "modal_type": self.modal_type.value,
                "has_layout": self.has_layout,
            },
        }

    def __repr__(self) -> str:
        preview = (self.content or self.text_content or self.image_path)[:40]
        return f"MMDoc(id='{self.id}', type={self.modal_type.value}, p={self.page_number})"
