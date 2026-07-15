"""
WisdomHub — OCR Processor

负责: 图片 → OCRResult (文本识别)

当前为接口定义 + Mock 实现。
未来可接入: PaddleOCR / EasyOCR / Tesseract / 云端 OCR API。

设计原则:
- 不直接绑定具体 OCR 引擎
- 通过子类实现特定引擎
- LLM 的 OCR 能力不在此模块处理（由 VisionProcessor 负责）
"""

import sys
from pathlib import Path
from typing import Any, List, Optional, Tuple

_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from multimodal.interfaces.base_processor import BaseProcessor
from multimodal.schemas.media import OCRResult
from utils.logger import get_logger

logger = get_logger(__name__)


class BaseOCRProcessor(BaseProcessor):
    """
    OCR 处理器抽象基类。

    所有 OCR 引擎实现必须继承此类。

    子类示例:
        class PaddleOCRProcessor(BaseOCRProcessor): ...
        class EasyOCRProcessor(BaseOCRProcessor): ...
        class TesseractProcessor(BaseOCRProcessor): ...
    """

    @property
    def engine_name(self) -> str:
        """OCR 引擎名称"""
        return self.name

    def validate(self, input_data: Any) -> bool:
        """验证输入是否为可处理的图片"""
        if isinstance(input_data, (str, Path)):
            return Path(input_data).exists()
        return hasattr(input_data, "size")  # PIL Image


class OCRProcessor(BaseOCRProcessor):
    """
    默认 OCR 处理器 — 提供基础文本提取。

    当前实现:
    - 不依赖具体 OCR 引擎，返回空结果
    - 未来通过子类化接入 PaddleOCR/EasyOCR

    用法 (未来):
        # 安装 paddleocr 后:
        ocr = PaddleOCRProcessor()
        result = ocr.process("image.png")
        print(result.text)
    """

    def process(
        self,
        input_data: Any,
        **kwargs,
    ) -> OCRResult:
        """
        对图片执行 OCR。

        当前为占位实现 — 不执行真实 OCR。
        返回空 OCRResult，由上层调用方决定是否回退到 LLM OCR。

        Args:
            input_data: 图片路径或 PIL Image
            **kwargs:   引擎特定参数

        Returns:
            OCRResult (当前返回空)
        """
        logger.info(
            "OCRProcessor.process() — 当前为占位实现。"
            "安装特定 OCR 引擎的子类来获得真实 OCR 能力。"
        )

        # 尝试使用 pytesseract 作为基础回退
        text = ""
        confidence = 0.0
        language = ""
        boxes: List[Tuple[int, int, int, int]] = []
        words: List[Tuple[str, float]] = []

        try:
            import pytesseract
            from PIL import Image

            if isinstance(input_data, (str, Path)):
                img = Image.open(input_data)
            else:
                img = input_data

            text = pytesseract.image_to_string(img)
            # tesseract 不直接返回逐词置信度，保持为 0
            language = "auto"
            logger.debug("Tesseract OCR 完成: %d chars", len(text))
        except ImportError:
            logger.debug("pytesseract 未安装，OCR 返回空结果。")
        except Exception as e:
            logger.warning("OCR 失败: %s", e)

        return OCRResult(
            text=text,
            confidence=confidence,
            language=language,
            boxes=boxes,
            words=words,
            metadata={"engine": "tesseract" if text else "none"},
        )
