"""
WisdomHub — Image Embedding Service

图像向量化服务。

方案:
- CLIP:      通用视觉语义 (OpenCLIP / HuggingFace)
- ColPali:   文档视觉嵌入 (PDF 页面检索)

接口:
- encode_image():      单张图片 → 向量
- encode_image_batch(): 批量图片 → 向量列表
- encode_multimodal():  混合 (文本+图片) → 融合向量

与 Text Embedding (BGE-M3) 保持接口隔离。
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, List, Optional, Union

_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from utils.logger import get_logger

logger = get_logger(__name__)


class ImageEmbeddingService:
    """
    图像 Embedding 服务。

    使用 CLIP 模型进行图像语义编码。

    用法:
        service = ImageEmbeddingService(model_name="openai/clip-vit-base-patch32")
        vec = service.encode_image("image.png")
        vecs = service.encode_image_batch(["img1.png", "img2.png"])
    """

    DEFAULT_MODEL = "openai/clip-vit-base-patch32"
    DEFAULT_DIMENSION = 512

    def __init__(
        self,
        model_name: str = DEFAULT_MODEL,
        device: str = "auto",
        normalize: bool = True,
        config: Optional[Any] = None,
    ):
        self.model_name = model_name
        self.device = device
        self.normalize = normalize
        self.config = config
        self._model = None
        self._processor = None
        self._dimension = self.DEFAULT_DIMENSION

    @property
    def dimension(self) -> int:
        return self._dimension

    def encode_image(self, image_source: Union[str, Any], **kwargs) -> List[float]:
        """
        编码单张图片。

        Args:
            image_source: 图片路径 (str) 或 PIL Image
            **kwargs:     模型参数

        Returns:
            图像向量
        """
        results = self.encode_image_batch([image_source], **kwargs)
        return results[0] if results else [0.0] * self.dimension

    def encode_image_batch(
        self,
        images: List[Union[str, Any]],
        batch_size: int = 16,
        **kwargs,
    ) -> List[List[float]]:
        """
        批量编码图片。

        Args:
            images:     图片路径或 PIL Image 列表
            batch_size: 批大小
            **kwargs:   模型参数

        Returns:
            向量列表
        """
        if not images:
            return []

        if not self._ensure_model():
            return [[0.0] * self.dimension] * len(images)

        try:
            from PIL import Image

            pil_images = []
            valid_indices = []

            for i, img in enumerate(images):
                try:
                    if isinstance(img, (str, Path)):
                        if not Path(img).exists():
                            continue
                        pil_images.append(Image.open(img).convert("RGB"))
                    elif hasattr(img, "convert"):
                        pil_images.append(img.convert("RGB"))
                    else:
                        continue
                    valid_indices.append(i)
                except Exception:
                    continue

            if not pil_images:
                return [[0.0] * self.dimension] * len(images)

            import torch

            inputs = self._processor(images=pil_images, return_tensors="pt")
            if self.device != "cpu":
                inputs = {k: v.to(self.device) for k, v in inputs.items()}

            with torch.no_grad():
                image_features = self._model.get_image_features(**inputs)

            if self.normalize:
                image_features = image_features / image_features.norm(dim=-1, keepdim=True)

            # 恢复原始顺序
            embeddings = [[0.0] * self.dimension] * len(images)
            for j, idx in enumerate(valid_indices):
                embeddings[idx] = image_features[j].cpu().tolist()

            return embeddings

        except Exception as e:
            logger.error("Image Embedding 失败: %s", e)
            return [[0.0] * self.dimension] * len(images)

    def is_available(self) -> bool:
        return self._ensure_model()

    def cleanup(self) -> None:
        if self._model:
            del self._model
            self._model = None

    def _ensure_model(self) -> bool:
        if self._model is not None:
            return True
        try:
            from transformers import CLIPModel, CLIPProcessor
            from utils.device import is_cuda_available

            device = self.device
            if device == "auto":
                device = "cuda" if is_cuda_available() else "cpu"

            self._model = CLIPModel.from_pretrained(self.model_name).to(device)
            self._processor = CLIPProcessor.from_pretrained(self.model_name)
            self._model.eval()

            self._dimension = self._model.config.projection_dim
            logger.info("CLIP 已加载: %s (dim=%d, device=%s)", self.model_name, self._dimension, device)
            return True
        except ImportError:
            logger.debug("transformers 未安装")
            return False
        except Exception as e:
            logger.warning("CLIP 加载失败: %s", e)
            return False
