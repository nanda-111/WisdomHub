"""
WisdomHub — Vision Agent (Phase 4)

视觉理解 Agent。

处理:
- 图片分析
- PDF 页面截图分析
- 扫描文档 OCR

输入:  AgentState.query + AgentState.images
输出:  AgentState.vision_result

依赖注入:
- vision_provider: 支持 generate_with_image 的 LLM Provider (GPT-4o/Qwen-VL)
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Optional

_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from agents.core.base import BaseAgent
from agents.core.state import AgentState, AgentRole, VisionResult
from utils.logger import get_logger

logger = get_logger(__name__)

VISION_PROMPT = """Analyze the provided image(s) carefully and respond with a structured analysis.

Focus on:
1. Text content: Extract any visible text (OCR)
2. Objects: Identify key objects, people, or elements
3. Layout: Describe the page layout and structure
4. Tables: Identify any tables or structured data
5. Charts: Describe any charts, graphs, or diagrams

Question: {question}

Return your analysis in this JSON format:
{{
    "description": "<overall description>",
    "text": "<extracted text>",
    "objects": ["object1", "object2"],
    "layout": "<layout description>",
    "tables": ["table1 description"],
    "charts": ["chart1 description"]
}}"""


class VisionAgent(BaseAgent):
    """
    视觉理解 Agent。

    输入:  state.query + state.images
    输出:  state.vision_result (VisionResult)

    用法:
        from models.providers.openai_provider import OpenAIProvider

        provider = OpenAIProvider(config)
        agent = VisionAgent(vision_provider=provider)
        state = agent.execute(state)
        print(state.vision_result.description)
    """

    role = AgentRole.VISION

    def __init__(
        self,
        vision_provider: Optional[Any] = None,
        name: str = "VisionAgent",
    ):
        super().__init__(name=name)
        self.vision_provider = vision_provider

    def execute(self, state: AgentState) -> AgentState:
        state = self.pre_execute(state)

        if not state.images:
            logger.info("Vision Agent: 无图片，跳过")
            return self.post_execute(state, success=True)

        if not self.vision_provider:
            logger.warning("Vision Agent: 未配置 vision_provider")
            state.vision_result = VisionResult(
                description="Vision provider not configured.",
                confidence=0.0,
            )
            return self.post_execute(state, success=True)

        try:
            prompt = VISION_PROMPT.format(question=state.query)
            messages = [{"role": "user", "content": prompt}]

            response = self.vision_provider.generate_with_image(
                messages=messages,
                images=state.images,
            )

            # 解析结果
            from utils.json_utils import extract_json_content
            result_dict = extract_json_content(response.content, default={})

            vision = VisionResult(
                description=result_dict.get("description", response.content[:500]),
                objects=result_dict.get("objects", []),
                text_in_image=result_dict.get("text", ""),
                layout=result_dict.get("layout", ""),
                tables=result_dict.get("tables", []),
                confidence=0.85 if result_dict else 0.5,
                metadata={
                    "model": getattr(response, "model_name", "unknown"),
                    "image_count": len(state.images),
                },
            )

            state.vision_result = vision
            logger.info(
                "Vision Agent: 完成分析 (%d images, %d objects)",
                len(state.images), len(vision.objects),
            )

        except Exception as e:
            logger.error("Vision Agent 失败: %s", e)
            state.vision_result = VisionResult(
                description="",
                confidence=0.0,
                metadata={"error": str(e)},
            )
            state.add_error(str(e))

        return self.post_execute(state, success=True)
