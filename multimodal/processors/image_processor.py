"""
WisdomHub — Image Processor

负责: 图片文件 → ImageContent

功能:
- 读取图片基本信息 (尺寸/格式/大小)
- 基础元数据提取
- 格式验证

不调用 LLM / 不执行 OCR / 不做视觉理解。
"""

import sys
from pathlib import Path
from typing import Any, Dict, Optional

_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from multimodal.interfaces.base_processor import BaseProcessor
from multimodal.schemas.media import ImageContent
from utils.logger import get_logger

logger = get_logger(__name__)

# 支持的图片格式
SUPPORTED_IMAGE_FORMATS = {".png", ".jpg", ".jpeg", ".gif", ".webp", ".bmp", ".tiff"}


class ImageProcessor(BaseProcessor):
    """
    图片处理器 — 提取图片元信息和基础属性。

    用法:
        processor = ImageProcessor()
        content = processor.process("/path/to/image.png")
        print(f"{content.resolution}, {content.size_mb}MB")
    """

    def process(
        self,
        input_data: Any,
        image_id: Optional[str] = None,
        **kwargs,
    ) -> ImageContent:
        """
        处理图片并返回 ImageContent。

        Args:
            input_data: 图片文件路径 (str/Path) 或 PIL Image
            image_id:   自定义图片 ID（默认用文件名）
            **kwargs:   保留以备扩展

        Returns:
            ImageContent

        Raises:
            FileNotFoundError: 文件不存在
            ValueError: 不支持的格式
        """
        from PIL import Image

        # ---- 确定输入类型 ----
        if isinstance(input_data, (str, Path)):
            path = Path(input_data)
            if not path.exists():
                raise FileNotFoundError(f"图片文件不存在: {input_data}")

            if image_id is None:
                image_id = path.stem

            fmt = path.suffix.lower().lstrip(".")
            size_bytes = path.stat().st_size

            try:
                with Image.open(path) as img:
                    width, height = img.size
                    mode = img.mode
            except Exception as e:
                logger.error("无法打开图片: %s (%s)", path, e)
                raise ValueError(f"无效的图片文件: {path}") from e

        elif hasattr(input_data, "size"):
            # PIL Image 对象
            img = input_data
            width, height = img.size
            mode = img.mode
            fmt = img.format.lower() if img.format else "unknown"
            size_bytes = 0  # PIL 对象无文件大小
            path_str = ""

            if image_id is None:
                image_id = f"image_{width}x{height}"

            path = Path("")
        else:
            raise ValueError(
                f"不支持的输入类型: {type(input_data)}。"
                f"需要文件路径或 PIL Image。"
            )

        metadata: Dict[str, Any] = {
            "mode": mode,
            "format": fmt,
        }

        content = ImageContent(
            id=image_id,
            path=str(path.absolute()) if isinstance(input_data, (str, Path)) else str(path),
            format=fmt,
            width=width,
            height=height,
            size_bytes=size_bytes,
            metadata=metadata,
        )

        logger.debug("图片处理完成: %s", content)
        return content

    def validate(self, input_data: Any) -> bool:
        """验证图片格式是否支持"""
        if isinstance(input_data, (str, Path)):
            ext = Path(input_data).suffix.lower()
            if ext not in SUPPORTED_IMAGE_FORMATS:
                logger.warning("不支持的图片格式: %s", ext)
                return False
            return Path(input_data).exists()
        # PIL Image 对象始终有效
        return hasattr(input_data, "size")

    def process_batch(
        self,
        paths: list,
        **kwargs,
    ) -> list:
        """
        批量处理图片。

        Args:
            paths:   图片路径列表
            **kwargs: 传递给 process()

        Returns:
            ImageContent 列表（失败的返回 None）
        """
        results = []
        for p in paths:
            try:
                results.append(self.process(p, **kwargs))
            except Exception as e:
                logger.warning("跳过 %s: %s", p, e)
                results.append(None)
        return results
