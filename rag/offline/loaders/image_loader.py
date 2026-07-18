"""
WisdomHub — Image Loader

支持: PNG, JPEG, GIF, WebP, BMP, TIFF

加载流程:
    图片文件 → 读取 + 提取元数据 → Document (可选 OCR)

设计原则:
- Loader 只负责读取 + 元数据提取
- OCR 在 Parser 层处理
- 不在 Loader 中调用 LLM

迁移自: rag/parser/image_parser.py
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, List, Optional

_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from rag.offline.loaders.base import BaseLoader
from rag.offline.models.document import Document, DocumentMetadata, Section, SourceType
from utils.logger import get_logger
from utils.image_utils import load_image, extract_image_metadata

logger = get_logger(__name__)

# 支持的图片格式
SUPPORTED_IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".gif", ".webp", ".bmp", ".tiff", ".tif"}


class ImageLoader(BaseLoader):
    """
    图片加载器。

    支持:
    - 单张图片 → Document (1 个 Section)
    - 图片目录 → Document (每图 1 个 Section)

    用法:
        loader = ImageLoader()
        doc = loader.load("/path/to/image.png")
        print(f"Loaded: {doc.metadata.extra.get('width')}x{doc.metadata.extra.get('height')}")

        # 目录模式
        doc = loader.load_directory("/path/to/images/")
    """

    def __init__(self, config: Optional[Any] = None):
        super().__init__(config)

    def supported_formats(self) -> set:
        return SUPPORTED_IMAGE_EXTS

    # ---- 核心接口 ----

    def load(self, source: str, **kwargs) -> Document:
        """
        加载单张图片。

        Args:
            source: 图片文件路径
            **kwargs:
                doc_id: 自定义文档 ID
                ocr_text: 预识别的 OCR 文本 (可选)

        Returns:
            Document 实例 (1 个 Section)

        Raises:
            FileNotFoundError: 文件不存在
            ValueError: 不支持的格式
        """
        path = Path(source)
        if not path.exists():
            raise FileNotFoundError(f"图片文件不存在: {source}")

        doc_id = kwargs.get("doc_id", path.stem)
        ocr_text = kwargs.get("ocr_text", "")

        ext = path.suffix.lower()
        if ext not in SUPPORTED_IMAGE_EXTS:
            raise ValueError(f"不支持的图片格式: {ext}。支持: {SUPPORTED_IMAGE_EXTS}")

        logger.info("ImageLoader: 加载 %s", source)

        try:
            from PIL import Image
            with Image.open(path) as img:
                width, height = img.size
                mode = img.mode
                fmt = img.format or ext.lstrip(".")
        except ImportError:
            raise ImportError("Pillow 未安装。请运行: pip install Pillow")
        except Exception as e:
            raise ValueError(f"无法打开图片: {source} ({e})")

        section_text = ocr_text or f"[Image: {path.name}, {width}x{height}, {fmt}]"

        sections = [
            Section(
                index=0,
                text=section_text,
                image_path=str(path.absolute()),
                metadata={
                    "ocr_text": ocr_text,
                    "width": width,
                    "height": height,
                    "mode": mode,
                },
            )
        ]

        metadata = DocumentMetadata(
            title=path.stem,
            source_type=SourceType.IMAGE,
            source_path=str(path.absolute()),
            file_size=path.stat().st_size,
            page_count=1,
            extra={
                "format": fmt,
                "width": width,
                "height": height,
                "mode": mode,
                "has_ocr": bool(ocr_text),
            },
        )

        document = Document(
            id=doc_id,
            content=section_text,
            title=path.stem,
            source=str(path.absolute()),
            source_type=SourceType.IMAGE,
            metadata=metadata,
            sections=sections,
        )

        logger.info("ImageLoader: 完成 %s (%dx%d)", doc_id, width, height)
        return document

    def load_directory(
        self,
        dir_path: str,
        doc_id: Optional[str] = None,
        sort: bool = True,
        **kwargs,
    ) -> Document:
        """
        加载图片目录 (每图作为一个 Section)。

        Args:
            dir_path: 图片目录路径
            doc_id:   文档 ID (默认用目录名)
            sort:     按文件名排序
            **kwargs: 传递给单张图片 load() 的参数

        Returns:
            Document (多 Section)
        """
        dir_path_obj = Path(dir_path)
        if not dir_path_obj.is_dir():
            raise NotADirectoryError(f"不是有效目录: {dir_path}")

        if doc_id is None:
            doc_id = dir_path_obj.name

        # 收集图片文件
        image_files: List[Path] = []
        for ext in SUPPORTED_IMAGE_EXTS:
            image_files.extend(dir_path_obj.glob(f"*{ext}"))
            image_files.extend(dir_path_obj.glob(f"*{ext.upper()}"))

        if sort:
            image_files = sorted(image_files, key=lambda x: x.name)

        if not image_files:
            raise ValueError(f"目录中无支持的图片文件: {dir_path}")

        logger.info("ImageLoader: 加载目录 %s (%d images)", dir_path, len(image_files))

        sections: List[Section] = []
        text_parts: List[str] = []

        for idx, img_path in enumerate(image_files):
            try:
                single_doc = self.load(str(img_path), **kwargs)
                section = single_doc.sections[0]
                section.index = idx
                sections.append(section)
                text_parts.append(section.text)
            except Exception as e:
                logger.warning("跳过 %s: %s", img_path, e)

        full_text = "\n".join(text_parts)

        metadata = DocumentMetadata(
            title=doc_id,
            source_type=SourceType.IMAGE,
            source_path=str(dir_path_obj.absolute()),
            file_size=sum(p.stat().st_size for p in image_files),
            page_count=len(sections),
            extra={
                "image_count": len(sections),
                "source_dir": str(dir_path_obj.absolute()),
            },
        )

        document = Document(
            id=doc_id,
            content=full_text,
            title=doc_id,
            source=str(dir_path_obj.absolute()),
            source_type=SourceType.IMAGE,
            metadata=metadata,
            sections=sections,
        )

        logger.info("ImageLoader: 完成目录 %s (%d images)", doc_id, len(sections))
        return document
