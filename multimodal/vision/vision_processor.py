"""
WisdomHub — Vision Processor

负责: 图片 → 视觉理解结果

当前为接口定义层 — 不加载真实大模型。
通过 Provider 模式委托给具体的 Vision Provider (GPT-4o Vision / Qwen-VL)。

设计原则:
- VisionProcessor 是业务流程协调者
- 具体视觉推理由 models/providers/ 中的 Provider 完成
- 不直接实例化模型
"""

import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from multimodal.interfaces.base_processor import BaseProcessor
from utils.logger import get_logger

logger = get_logger(__name__)


class VisionResult:
    """
    视觉理解结果。

    由 VisionProcessor.process() 返回。
    """

    def __init__(
        self,
        description: str = "",
        objects: Optional[List[str]] = None,
        text_in_image: str = "",
        confidence: float = 0.0,
        metadata: Optional[Dict[str, Any]] = None,
    ):
        self.description = description
        self.objects = objects or []
        self.text_in_image = text_in_image
        self.confidence = confidence
        self.metadata = metadata or {}

    def to_dict(self) -> Dict[str, Any]:
        return {
            "description": self.description[:200] if self.description else "",
            "objects": self.objects,
            "text_in_image": self.text_in_image[:200] if self.text_in_image else "",
            "confidence": self.confidence,
            "metadata": self.metadata,
        }

    def __repr__(self) -> str:
        preview = self.description[:50] + "..." if len(self.description) > 50 else self.description
        return f"VisionResult(desc='{preview}', objects={len(self.objects)})"


class VisionProcessor(BaseProcessor):
    """
    视觉理解处理器。

    职责:
    1. 接收图片 → 调用 Vision Provider → 返回结构化结果
    2. 协调 ImageProcessor (元数据) + Vision Provider (理解)

    不直接加载模型 — 通过依赖注入接收 Provider 实例。

    用法:
        from models.providers.openai_provider import OpenAIProvider

        provider = OpenAIProvider(config)
        vision = VisionProcessor(vision_provider=provider)
        result = vision.process("image.png", question="What is in this image?")
        print(result.description)
    """

    def __init__(
        self,
        vision_provider: Optional[Any] = None,
        config: Optional[Any] = None,
    ):
        """
        Args:
            vision_provider: BaseLLMProvider 实例（支持 generate_with_image）
            config:          处理器配置
        """
        super().__init__(config)
        self._vision_provider = vision_provider
        self._name = "VisionProcessor"

    def process(
        self,
        input_data: Any,
        question: str = "Describe this image.",
        **kwargs,
    ) -> VisionResult:
        """
        对图片进行视觉理解。

        Args:
            input_data: 图片路径 / PIL Image
            question:   要回答的问题（prompt）
            **kwargs:   传递给 Provider 的参数

        Returns:
            VisionResult (含 description / objects / text_in_image)

        Raises:
            RuntimeError: 未配置 Vision Provider
        """
        if self._vision_provider is None:
            raise RuntimeError(
                "VisionProcessor 未配置 vision_provider。"
                "请注入一个支持 generate_with_image 的 Provider 实例。"
            )

        # 确定图片路径
        image_paths = self._resolve_images(input_data)

        logger.info("视觉理解: %d 图片, question='%s'", len(image_paths), question[:50])

        try:
            messages = [{"role": "user", "content": question}]
            response = self._vision_provider.generate_with_image(
                messages=messages,
                images=image_paths,
                **kwargs,
            )

            return VisionResult(
                description=response.content,
                metadata={
                    "model": response.model_name,
                    "finish_reason": response.finish_reason,
                    "image_count": len(image_paths),
                },
            )
        except Exception as e:
            logger.error("视觉理解失败: %s", e)
            return VisionResult(
                description="",
                metadata={"error": str(e)},
            )

    def _resolve_images(self, input_data: Any) -> List[str]:
        """解析图片输入为路径列表"""
        if isinstance(input_data, (str, Path)):
            return [str(input_data)]
        if isinstance(input_data, list):
            return [str(p) for p in input_data]
        raise ValueError(f"不支持的输入类型: {type(input_data)}")

    def validate(self, input_data: Any) -> bool:
        """验证 Vision Provider 是否已配置"""
        if self._vision_provider is None:
            logger.warning("VisionProcessor 未配置 Provider")
            return False
        return True
