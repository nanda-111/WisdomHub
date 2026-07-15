"""
WisdomHub — Media 数据模型

定义多模态处理中的核心数据结构:
- ImageContent:   图片内容（替代旧 Content dataclass 中的 image 相关字段）
- OCRResult:      OCR 识别结果
- MediaDocument:  多模态文档（图片 + 文本集合）
"""

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple


@dataclass
class ImageContent:
    """
    图片内容。

    替代旧 mydatasets/base_dataset.py:11-14 Content 中的 image 相关职责。

    Attributes:
        id:       图片唯一标识
        path:     图片文件路径
        format:   图片格式 (png/jpeg/webp)
        width:    图片宽度 (像素)
        height:   图片高度 (像素)
        size_bytes: 文件大小
        metadata: 扩展元数据
    """

    id: str
    """图片唯一标识"""

    path: str
    """图片文件路径"""

    format: str = ""
    """图片格式"""

    width: int = 0
    """宽度 (像素)"""

    height: int = 0
    """高度 (像素)"""

    size_bytes: int = 0
    """文件大小 (字节)"""

    metadata: Dict[str, Any] = field(default_factory=dict)
    """扩展元数据:
        - mode: 颜色模式 (RGB/RGBA/L)
        - dpi: 分辨率
        - created_at: 创建时间
        - ocr_text: OCR 文本 (可选, 预处理阶段填充)
    """

    @property
    def size_mb(self) -> float:
        """文件大小 (MB)"""
        return round(self.size_bytes / (1024 * 1024), 2)

    @property
    def resolution(self) -> str:
        """分辨率字符串"""
        return f"{self.width}x{self.height}"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "path": self.path,
            "format": self.format,
            "resolution": self.resolution,
            "size_mb": self.size_mb,
            "metadata": self.metadata,
        }

    def __repr__(self) -> str:
        return f"ImageContent(id='{self.id}', {self.resolution}, {self.format})"


@dataclass
class OCRResult:
    """
    OCR 识别结果。

    Attributes:
        text:       识别的文本内容
        confidence: 整体置信度 (0-1)
        language:   检测到的语言
        boxes:      文本边界框列表 (x, y, w, h) × 4
        words:      逐词结果 (word, confidence)[]
        metadata:   扩展元数据
    """

    text: str
    """识别的文本内容"""

    confidence: float = 0.0
    """整体置信度 (0-1)"""

    language: str = ""
    """检测到的语言"""

    boxes: List[Tuple[int, int, int, int]] = field(default_factory=list)
    """文本边界框: [(x, y, w, h), ...]"""

    words: List[Tuple[str, float]] = field(default_factory=list)
    """逐词结果: [(word, confidence), ...]"""

    metadata: Dict[str, Any] = field(default_factory=dict)
    """扩展元数据:
        - engine: OCR 引擎名称
        - duration_ms: 耗时
        - page_index: 来源页码
    """

    @property
    def word_count(self) -> int:
        """词数"""
        return len(self.words)

    @property
    def has_text(self) -> bool:
        """是否有识别文本"""
        return len(self.text.strip()) > 0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "text": self.text[:200] + "..." if len(self.text) > 200 else self.text,
            "confidence": self.confidence,
            "language": self.language,
            "word_count": self.word_count,
            "box_count": len(self.boxes),
            "metadata": self.metadata,
        }

    def __repr__(self) -> str:
        preview = self.text[:40] + "..." if len(self.text) > 40 else self.text
        return f"OCRResult(conf={self.confidence:.2f}, text='{preview}')"


@dataclass
class MediaDocument:
    """
    多模态文档 — 图片 + 文本 + OCR 的综合载体。

    对应旧代码中的 sample 概念，但结构更清晰。

    Attributes:
        id:       文档 ID
        images:   图片内容列表
        texts:    文本内容列表
        ocr_results: OCR 结果列表（可选）
        metadata: 文档元数据
    """

    id: str
    """文档 ID"""

    images: List[ImageContent] = field(default_factory=list)
    """图片内容列表"""

    texts: List[str] = field(default_factory=list)
    """文本内容列表（每页一段）"""

    ocr_results: List[OCRResult] = field(default_factory=list)
    """OCR 结果列表（可选）"""

    metadata: Dict[str, Any] = field(default_factory=dict)
    """文档元数据:
        - title: 标题
        - page_count: 总页数
        - format: 源格式 (pdf/image)
        - source: 来源路径
    """

    @property
    def page_count(self) -> int:
        """总页数"""
        return max(len(self.images), len(self.texts))

    @property
    def full_text(self) -> str:
        """全部文本"""
        return "\n".join(self.texts)

    def get_page(self, index: int) -> Dict[str, Any]:
        """获取指定页的 image + text"""
        result = {"page_index": index}
        if index < len(self.images):
            result["image"] = self.images[index]
        if index < len(self.texts):
            result["text"] = self.texts[index]
        if index < len(self.ocr_results):
            result["ocr"] = self.ocr_results[index]
        return result

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "page_count": self.page_count,
            "image_count": len(self.images),
            "text_length": sum(len(t) for t in self.texts),
            "ocr_count": len(self.ocr_results),
            "metadata": self.metadata,
        }

    def __repr__(self) -> str:
        return (
            f"MediaDocument(id='{self.id}', pages={self.page_count}, "
            f"images={len(self.images)}, texts={len(self.texts)})"
        )
