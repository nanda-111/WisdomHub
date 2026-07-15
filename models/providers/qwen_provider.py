"""
WisdomHub — Qwen Provider

适配旧的 models.qwen.Qwen2VL / Qwen2_5VL 到新的 BaseLLMProvider 接口。

设计原则:
1. 不重写模型逻辑 — 内部委托给旧的 Qwen2VL/Qwen2_5VL
2. 统一返回 ModelResponse
3. 支持 generate() + generate_with_image()
4. 自动管理 GPU 缓存

注意:
- Qwen2VL 是本地模型，加载耗内存，建议惰性初始化
- generate_with_image 中 images 应为图片文件路径列表
"""

import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from models.interfaces.base_model import BaseLLMProvider
from models.interfaces.model_response import ModelResponse
from utils.logger import get_logger

logger = get_logger(__name__)


class QwenProvider(BaseLLMProvider):
    """
    Qwen2-VL 系列多模态模型 Provider。

    内部委托给 models.qwen.Qwen2VL 或 Qwen2_5VL。

    支持:
    - generate():           纯文本生成
    - generate_with_image(): 视觉语言推理（支持多图）
    """

    def __init__(self, config: Any):
        super().__init__(config)
        model_id = self._get_cfg("model_id", "Qwen/Qwen2-VL-7B-Instruct")
        self._model_name = f"Qwen({model_id.split('/')[-1]})"
        self._legacy_model = None

    # ---- 配置辅助 ----

    def _get_cfg(self, key: str, default: Any = None) -> Any:
        try:
            return getattr(self.config, key)
        except (AttributeError, TypeError):
            pass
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
        纯文本生成（无图片）。

        Args:
            messages: 消息列表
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
                images=None,
                history=history,
            )
            return ModelResponse.from_legacy(result, self.model_name)
        except RuntimeError as e:
            if "out of memory" in str(e):
                from utils.device import clear_gpu_cache
                clear_gpu_cache()
                logger.warning("OOM，已清理 GPU 缓存")
            return ModelResponse.error(str(e), self.model_name)
        except Exception as e:
            logger.error("Qwen 生成失败: %s", e)
            return ModelResponse.error(str(e), self.model_name)

    def generate_with_image(
        self,
        messages: List[dict],
        images: List[str],
        **kwargs: Any,
    ) -> ModelResponse:
        """
        带图片的视觉语言生成。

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
                images=images,
                history=history,
            )
            return ModelResponse.from_legacy(result, self.model_name)
        except RuntimeError as e:
            if "out of memory" in str(e):
                from utils.device import clear_gpu_cache
                clear_gpu_cache()
            return ModelResponse.error(str(e), self.model_name)
        except Exception as e:
            logger.error("Qwen Vision 生成失败: %s", e)
            return ModelResponse.error(str(e), self.model_name)

    def is_available(self) -> bool:
        """检查 Qwen 模型是否可用（transformers + GPU）"""
        try:
            from utils.device import is_cuda_available
            return is_cuda_available()
        except ImportError:
            return False

    def cleanup(self) -> None:
        """释放 GPU 显存"""
        if self._legacy_model is not None:
            try:
                self._legacy_model.clean_up()
            except Exception:
                pass
            self._legacy_model = None
        from utils.device import clear_gpu_cache
        clear_gpu_cache()
        logger.info("QwenProvider 已清理")

    # ---- 内部 ----

    def _get_legacy_model(self):
        """惰性初始化旧的 Qwen2VL 实例"""
        if self._legacy_model is None:
            class_name = self._get_cfg("class_name", "Qwen2VL")
            if class_name == "Qwen2_5VL":
                from models.qwen import Qwen2_5VL
                self._legacy_model = Qwen2_5VL(self.config)
            else:
                from models.qwen import Qwen2VL
                self._legacy_model = Qwen2VL(self.config)
            logger.info("QwenProvider 已初始化: %s", self._get_cfg("model_id", ""))
        return self._legacy_model

    @staticmethod
    def _extract_question(messages: List[dict]) -> str:
        for msg in reversed(messages):
            if msg.get("role") == "user":
                content = msg.get("content", "")
                if isinstance(content, list):
                    texts = [c.get("text", "") for c in content if c.get("type") == "text"]
                    return " ".join(texts)
                return str(content)
        return ""

    @staticmethod
    def _convert_to_legacy_history(messages: List[dict]) -> Optional[List[dict]]:
        if not messages:
            return None
        converted = []
        for msg in messages:
            role = msg.get("role", "user")
            content = msg.get("content", "")
            if isinstance(content, str):
                content = [{"type": "text", "text": content}]
            converted.append({"role": role, "content": content})
        return converted
