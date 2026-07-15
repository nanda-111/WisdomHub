"""
WisdomHub — Multimodal Processing Layer

模块结构:
    schemas/      — ImageContent / OCRResult / MediaDocument 数据模型
    interfaces/   — BaseProcessor 抽象接口
    processors/   — ImageProcessor / DocumentProcessor / OCRProcessor
    vision/       — VisionProcessor (视觉理解接口)
"""

from multimodal.schemas.media import ImageContent, OCRResult, MediaDocument
from multimodal.interfaces.base_processor import BaseProcessor
from multimodal.processors.image_processor import ImageProcessor
from multimodal.processors.document_processor import DocumentProcessor
from multimodal.processors.ocr_processor import OCRProcessor
from multimodal.vision.vision_processor import VisionProcessor

__all__ = [
    "ImageContent",
    "OCRResult",
    "MediaDocument",
    "BaseProcessor",
    "ImageProcessor",
    "DocumentProcessor",
    "OCRProcessor",
    "VisionProcessor",
]
