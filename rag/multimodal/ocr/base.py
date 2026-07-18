"""
WisdomHub — OCR Service

OCR 文本提取服务。

接口定义 + PaddleOCR 实现。

用法:
    ocr = OCRService(engine="paddleocr")
    result = ocr.extract_text("image.png")
    print(result["text"])
    print(result["boxes"])
"""

from __future__ import annotations

import sys
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Dict, List, Optional

_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from utils.logger import get_logger

logger = get_logger(__name__)


class BaseOCR(ABC):
    """OCR 抽象基类"""

    @abstractmethod
    def extract_text(self, image_path: str, **kwargs) -> Dict[str, Any]:
        """
        提取图片中的文本。

        Returns:
            {"text": "全文", "boxes": [{"text": "...", "bbox": [x,y,w,h], "conf": 0.95}, ...]}
        """
        ...

    @abstractmethod
    def is_available(self) -> bool:
        """检查 OCR 引擎是否可用"""
        ...


class OCRService(BaseOCR):
    """
    OCR 服务。

    支持引擎:
    - paddleocr: PaddleOCR (推荐，中文最佳)
    - tesseract: Tesseract (fallback)
    - none: 空操作

    用法:
        ocr = OCRService(engine="paddleocr", lang="ch")
        result = ocr.extract_text("document_scan.png")
    """

    def __init__(
        self,
        engine: str = "paddleocr",
        lang: str = "ch",
        use_gpu: bool = False,
        config: Optional[Any] = None,
    ):
        self.engine = engine
        self.lang = lang
        self.use_gpu = use_gpu
        self.config = config
        self._ocr = None

    def extract_text(self, image_path: str, **kwargs) -> Dict[str, Any]:
        if self.engine == "none":
            return {"text": "", "boxes": [], "note": "OCR engine not configured"}

        if not Path(image_path).exists():
            return {"text": "", "boxes": [], "error": f"File not found: {image_path}"}

        if self.engine == "paddleocr":
            return self._paddleocr_extract(image_path, **kwargs)
        elif self.engine == "tesseract":
            return self._tesseract_extract(image_path, **kwargs)
        else:
            return {"text": "", "boxes": [], "note": "OCR engine not configured"}

    def is_available(self) -> bool:
        if self.engine == "paddleocr":
            try:
                from paddleocr import PaddleOCR
                return True
            except ImportError:
                return False
        elif self.engine == "tesseract":
            try:
                import pytesseract
                return True
            except ImportError:
                return False
        return False

    def _paddleocr_extract(self, image_path: str, **kwargs) -> Dict[str, Any]:
        """PaddleOCR 提取"""
        try:
            from paddleocr import PaddleOCR

            if self._ocr is None:
                self._ocr = PaddleOCR(
                    use_angle_cls=True,
                    lang=self.lang,
                    use_gpu=self.use_gpu,
                )

            result = self._ocr.ocr(image_path, cls=True)
            if not result or not result[0]:
                return {"text": "", "boxes": []}

            full_text_parts = []
            boxes = []

            for line in result[0]:
                text = line[1][0]
                confidence = line[1][1]
                points = line[0]

                # 计算 bbox
                xs = [p[0] for p in points]
                ys = [p[1] for p in points]

                boxes.append({
                    "text": text,
                    "bbox": [min(xs), min(ys), max(xs) - min(xs), max(ys) - min(ys)],
                    "confidence": confidence,
                })
                full_text_parts.append(text)

            full_text = "\n".join(full_text_parts)

            logger.info("PaddleOCR: %s → %d text lines", image_path, len(boxes))
            return {"text": full_text, "boxes": boxes}

        except ImportError:
            logger.debug("PaddleOCR 未安装，fallback to tesseract")
            return self._tesseract_extract(image_path)
        except Exception as e:
            logger.error("PaddleOCR 失败: %s", e)
            return {"text": "", "boxes": [], "error": str(e)}

    def _tesseract_extract(self, image_path: str, **kwargs) -> Dict[str, Any]:
        """Tesseract OCR 提取"""
        try:
            import pytesseract
            from PIL import Image

            img = Image.open(image_path)
            text = pytesseract.image_to_string(img, lang=self.lang)

            return {"text": text.strip(), "boxes": [], "engine": "tesseract"}

        except ImportError:
            return {"text": "", "boxes": [], "error": "Tesseract not installed"}
        except Exception as e:
            return {"text": "", "boxes": [], "error": str(e)}
