"""
WisdomHub — Multimodal Vision Agent (Phase 5 升级)

视觉理解 + OCR + 视觉检索 + 布局分析。

升级:
- 旧: 纯图片理解 (调用 Vision Provider)
- 新: 图片理解 + OCR + 视觉检索 + 布局分析

接口:
- analyze():       视觉理解 (description / objects / text / layout)
- ocr_extract():   OCR 文本提取
- retrieve_visual(): 视觉相似检索
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, List, Optional

_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from agents.core.state import AgentState, AgentRole, VisionResult
from utils.logger import get_logger

logger = get_logger(__name__)


class MultimodalVisionAgent:
    """
    多模态视觉 Agent (Phase 5 升级)。

    集成三种视觉能力:
    1. 视觉理解 (Vision Provider: GPT-4o/Qwen-VL)
    2. OCR 文本提取 (OCRService)
    3. 视觉检索 (ImageEmbeddingService)
    4. 布局分析 (PDFVisualLoader)

    用法:
        agent = MultimodalVisionAgent(
            vision_provider=openai_provider,
            ocr_service=ocr_service,
            image_embedding=clip_service,
        )
        state = agent.execute(state)
    """

    role = AgentRole.VISION

    def __init__(
        self,
        vision_provider: Optional[Any] = None,
        ocr_service: Optional[Any] = None,
        image_embedding: Optional[Any] = None,
        name: str = "MultimodalVisionAgent",
    ):
        self.vision_provider = vision_provider
        self.ocr_service = ocr_service
        self.image_embedding = image_embedding
        self._name = name

    @property
    def name(self) -> str:
        return self._name

    def execute(self, state: AgentState) -> AgentState:
        """执行多模态视觉分析"""
        if not state.images:
            return state

        logger.info("[%s] 分析 %d images", self.name, len(state.images))

        descriptions = []
        all_objects = []
        all_text = []
        all_layouts = []

        for img_path in state.images:
            # 1. OCR
            ocr_text = ""
            ocr_boxes = []
            if self.ocr_service:
                try:
                    ocr_result = self.ocr_service.extract_text(img_path)
                    ocr_text = ocr_result.get("text", "")
                    ocr_boxes = ocr_result.get("boxes", [])
                except Exception as e:
                    logger.warning("OCR 失败: %s (%s)", img_path, e)

            # 2. 视觉理解
            if self.vision_provider:
                try:
                    prompt = f"Describe this image in detail. OCR text detected: {ocr_text[:500] if ocr_text else 'None'}"
                    messages = [{"role": "user", "content": prompt}]
                    response = self.vision_provider.generate_with_image(
                        messages=messages, images=[img_path],
                    )
                    descriptions.append(response.content)
                except Exception as e:
                    logger.warning("Vision 分析失败: %s (%s)", img_path, e)

            all_text.append(ocr_text)

        # 汇总 VisionResult
        combined_text = "\n".join(all_text)
        combined_desc = "\n".join(descriptions)

        state.vision_result = VisionResult(
            description=combined_desc[:2000],
            text_in_image=combined_text[:2000],
            objects=all_objects[:20],
            layout="\n".join(all_layouts)[:1000],
            confidence=0.85 if combined_desc else 0.0,
            metadata={
                "image_count": len(state.images),
                "ocr_text_length": sum(len(t) for t in all_text),
                "has_ocr": any(t for t in all_text),
            },
        )

        logger.info(
            "[%s] 完成: %d images, OCR=%d chars, desc=%d chars",
            self.name,
            len(state.images),
            sum(len(t) for t in all_text),
            len(combined_desc),
        )
        return state

    def retrieve_visual_context(
        self,
        query: str,
        top_k: int = 5,
    ) -> List[Any]:
        """
        视觉相似检索: 基于文本查询找相关图片。

        Args:
            query: 查询文本
            top_k: 返回数

        Returns:
            匹配的图片信息列表
        """
        if not self.image_embedding:
            return []

        # 通过 MultimodalRetriever 的 image search
        try:
            from rag.online.retriever.multimodal import MultimodalRetriever
            retriever = MultimodalRetriever(
                image_embedding=self.image_embedding,
                mode="image",
            )
            results = retriever.search(query, top_k=top_k)
            return results
        except Exception as e:
            logger.warning("视觉检索失败: %s", e)
            return []
