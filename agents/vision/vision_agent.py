"""
WisdomHub — Vision Agent

职责: 图片理解 → 调用 VisionProcessor → 返回视觉分析结果

依赖注入:
- vision_processor: VisionProcessor 实例 (必须)

禁止:
- 直接调用视觉模型（Qwen2VL / GPT-4o）

用法:
    from multimodal.vision.vision_processor import VisionProcessor
    vp = VisionProcessor(vision_provider=qwen_provider)
    agent = VisionAgent(vision_processor=vp)
    result = agent.run(AgentInput(query="Describe", images=["page.png"]))
"""

import sys
from pathlib import Path
from typing import Any, Optional

_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from agents.core.base_agent import BaseAgent, AgentInput, AgentOutput
from multimodal.vision.vision_processor import VisionProcessor
from utils.logger import get_logger

logger = get_logger(__name__)


class VisionAgent(BaseAgent):
    """
    视觉理解 Agent — 分析图片内容。

    依赖:
    - vision_processor (必须): VisionProcessor 实例
    """

    def __init__(
        self,
        vision_processor: VisionProcessor,
        name: str = "VisionAgent",
    ):
        super().__init__(name=name)
        self.processor = vision_processor

    def run(self, input_data: AgentInput, **kwargs) -> AgentOutput:
        """
        对输入图片执行视觉理解。

        Args:
            input_data: 含 images 列表的输入
            **kwargs:   question 覆盖默认问题

        Returns:
            AgentOutput (content=视觉描述)
        """
        if not input_data.has_images:
            return AgentOutput(
                content="",
                agent_name=self.name,
                confidence=1.0,
                metadata={"note": "No images provided"},
            )

        question = kwargs.get("question", input_data.query or "Describe what you see in these images.")
        images = input_data.images

        logger.info("视觉分析: %d images, question='%s'", len(images), question[:50])

        try:
            vision_result = self.processor.process(
                input_data=images,  # 路径列表
                question=question,
            )

            return AgentOutput(
                content=vision_result.description,
                agent_name=self.name,
                confidence=vision_result.confidence,
                metadata={
                    "objects": vision_result.objects,
                    "text_in_image": vision_result.text_in_image,
                    "image_count": len(images),
                },
            )
        except Exception as e:
            logger.error("视觉分析失败: %s", e)
            return AgentOutput(
                content="",
                agent_name=self.name,
                confidence=0.0,
                metadata={"error": str(e)},
            )

    def validate(self, input_data: AgentInput) -> bool:
        return input_data.has_images and self.processor.validate(input_data.images)
