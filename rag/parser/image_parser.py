"""
WisdomHub — 图片解析器

负责: 图片文件 → Document

支持:
- 单张图片 → Document (1 页)
- 图片目录 → Document (每图 1 页)
- OCR 文本提取（可选）
"""

import sys
from pathlib import Path
from typing import Dict, List, Optional

_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from rag.schemas.document import Document, PageContent
from utils.logger import get_logger
from utils.image_utils import load_image, extract_image_metadata

logger = get_logger(__name__)


class ImageParser:
    """
    图片解析器。

    将图片文件转换为 Document，每张图片为一个 PageContent。

    支持格式: PNG, JPEG, GIF, WebP, BMP
    """

    # 支持的图片扩展名
    SUPPORTED_EXTENSIONS = {".png", ".jpg", ".jpeg", ".gif", ".webp", ".bmp"}

    def __init__(self):
        pass

    def parse(
        self,
        image_path: str,
        doc_id: Optional[str] = None,
    ) -> Document:
        """
        解析单张图片为 Document。

        Args:
            image_path: 图片文件路径
            doc_id:     文档 ID（默认用文件名）

        Returns:
            Document (1 页)
        """
        path = Path(image_path)
        if not path.exists():
            raise FileNotFoundError(f"图片文件不存在: {image_path}")

        ext = path.suffix.lower()
        if ext not in self.SUPPORTED_EXTENSIONS:
            logger.warning("不支持的图片格式: %s，尝试加载", ext)

        if doc_id is None:
            doc_id = path.stem

        # 获取图片元数据
        meta = extract_image_metadata(image_path)

        page = PageContent(
            page_index=0,
            text="",  # 图片默认无文本，可后续 OCR
            image_path=str(path.absolute()),
        )

        return Document(
            id=doc_id,
            content="",
            pages=[page],
            metadata={
                "format": meta.get("format", ext.lstrip(".")),
                "width": meta.get("width"),
                "height": meta.get("height"),
                "file_size": meta.get("size_bytes"),
            },
            source=str(path.absolute()),
        )

    def parse_directory(
        self,
        dir_path: str,
        doc_id: Optional[str] = None,
        sort: bool = True,
    ) -> Document:
        """
        解析目录中所有图片为一个 Document（每图一页）。

        Args:
            dir_path: 图片目录路径
            doc_id:   文档 ID（默认用目录名）
            sort:     是否按文件名排序

        Returns:
            Document (多页)
        """
        dir_path_obj = Path(dir_path)
        if not dir_path_obj.is_dir():
            raise NotADirectoryError(f"不是有效目录: {dir_path}")

        if doc_id is None:
            doc_id = dir_path_obj.name

        image_files = []
        for ext in self.SUPPORTED_EXTENSIONS:
            image_files.extend(dir_path_obj.glob(f"*{ext}"))
            image_files.extend(dir_path_obj.glob(f"*{ext.upper()}"))

        if sort:
            image_files = sorted(image_files, key=lambda x: x.name)

        pages = []
        for idx, img_path in enumerate(image_files):
            pages.append(
                PageContent(
                    page_index=idx,
                    text="",
                    image_path=str(img_path.absolute()),
                )
            )

        logger.info("图片目录解析: %s → %d 页", dir_path, len(pages))

        return Document(
            id=doc_id,
            content="",
            pages=pages,
            metadata={
                "format": "image_collection",
                "page_count": len(pages),
                "source_dir": str(dir_path_obj.absolute()),
            },
            source=str(dir_path_obj.absolute()),
        )
