"""
WisdomHub — OpenAI Provider

适配旧的 models.openai.MyOpenAI 到新的 BaseLLMProvider 接口。

设计原则:
1. 不重写模型逻辑 — 内部委托给 MyOpenAI
2. 统一返回 ModelResponse
3. 图片编码通过 utils.image_utils
4. 与旧 Agent 代码完全兼容
"""

import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

# 确保项目根在 sys.path（直接执行兼容）
_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from models.interfaces.base_model import BaseLLMProvider
from models.interfaces.model_response import ModelResponse

# 注意：旧模型类惰性导入，避免在没有 openai SDK 的环境报错
from utils.logger import get_logger
from utils.image_utils import encode_image_as_data_url

logger = get_logger(__name__)


class OpenAIProvider(BaseLLMProvider):
    """
    OpenAI GPT 系列模型 Provider。

    内部委托给 models.openai.MyOpenAI，保持推理逻辑不变。

    支持:
    - generate():      纯文本对话
    - generate_with_image(): GPT-4o Vision
    - 多轮对话 (messages 历史)
    """

    def __init__(self, config: Any):
        """
        Args:
            config: 模型配置，需包含 api_key, model, temperature, max_new_tokens 等字段
        """
        super().__init__(config)
        self._model_name = f"OpenAI({self._get_cfg('model', 'gpt-4o')})"
        self._legacy_model = None  # 惰性初始化

    # ---- 配置辅助 ----

    def _get_cfg(self, key: str, default: Any = None) -> Any:
        """从配置对象获取值（兼容 OmegaConf / dict / Settings）"""
        # 先尝试属性访问（OmegaConf），注意：不带 default 参数，否则 dict 会返回 default 而非抛异常
        try:
            return getattr(self.config, key)
        except (AttributeError, TypeError):
            pass
        # 再尝试 key 访问（dict）
        try:
            return self.config[key]
        except (TypeError, KeyError):
            return default

    # ---- 核心接口 ----

    def generate(
        self,
        messages: List[dict],
        **kwargs: Any,
    ) -> ModelResponse:
        """
        纯文本生成。

        Args:
            messages: [{"role": "user", "content": "..."}, ...]
            **kwargs: 覆盖 temperature / max_tokens

        Returns:
            ModelResponse
        """
        legacy = self._get_legacy_model()
        try:
            # 提取最后一条 user 消息作为 question
            question = self._extract_question(messages)
            history = self._convert_to_legacy_history(messages[:-1]) if len(messages) > 1 else None

            result = legacy.predict(
                question=question,
                texts=None,
                images=None,
                history=history,
            )
            return ModelResponse.from_legacy(result, self.model_name)
        except Exception as e:
            logger.error("OpenAI 生成失败: %s", e)
            return ModelResponse.error(str(e), self.model_name)

    def generate_with_image(
        self,
        messages: List[dict],
        images: List[str],
        **kwargs: Any,
    ) -> ModelResponse:
        """
        带图片的视觉生成（GPT-4o Vision）。

        Args:
            messages: 消息列表
            images:   图片文件路径列表
            **kwargs: 覆盖参数

        Returns:
            ModelResponse
        """
        legacy = self._get_legacy_model()
        try:
            question = self._extract_question(messages)
            history = self._convert_to_legacy_history(messages[:-1]) if len(messages) > 1 else None

            result = legacy.predict(
                question=question,
                texts=None,
                images=images,  # MyOpenAI 内部会用 encode_image
                history=history,
            )
            return ModelResponse.from_legacy(result, self.model_name)
        except Exception as e:
            logger.error("OpenAI Vision 生成失败: %s", e)
            return ModelResponse.error(str(e), self.model_name)

    def is_available(self) -> bool:
        """检查 API 是否可用"""
        try:
            from openai import OpenAI
            return True
        except ImportError:
            return False

    def cleanup(self) -> None:
        self._legacy_model = None

    # ---- 内部方法 ----

    def _get_legacy_model(self):
        """惰性初始化旧的 MyOpenAI 实例"""
        if self._legacy_model is None:
            from models.openai import MyOpenAI

            self._legacy_model = MyOpenAI(self.config)
            logger.info("OpenAI Provider 已初始化: %s", self._get_cfg("model", "gpt-4o"))
        return self._legacy_model

    @staticmethod
    def _extract_question(messages: List[dict]) -> str:
        """从消息列表中提取问题文本"""
        for msg in reversed(messages):
            if msg.get("role") == "user":
                content = msg.get("content", "")
                if isinstance(content, list):
                    # OpenAI 多模态格式: [{"type": "text", "text": "..."}, ...]
                    texts = [c.get("text", "") for c in content if c.get("type") == "text"]
                    return " ".join(texts)
                return str(content)
        return ""

    @staticmethod
    def _convert_to_legacy_history(messages: List[dict]) -> Optional[List[dict]]:
        """将标准消息格式转换为旧 MyOpenAI 格式"""
        if not messages:
            return None
        converted = []
        for msg in messages:
            role = msg.get("role", "user")
            content = msg.get("content", "")
            if isinstance(content, str):
                content = [{"type": "text", "text": content}]
            converted.append({"role": role, "content": content})
        return converted if converted else None
