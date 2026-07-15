"""
WisdomHub — Llama Provider

适配旧的 models.llama.Llama3 到新的 BaseLLMProvider 接口。

设计原则:
1. 不重写模型逻辑 — 内部委托给 Llama3
2. 统一返回 ModelResponse
3. 仅支持 generate() — 纯文本模型，无视觉能力
4. 惰性加载 — Llama pipeline 加载慢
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


class LlamaProvider(BaseLLMProvider):
    """
    Llama 3.1 8B 纯文本 Provider。

    内部委托给 models.llama.Llama3。

    支持:
    - generate():           纯文本生成
    - generate_with_image(): 不支持（抛出 NotImplementedError）
    """

    def __init__(self, config: Any):
        super().__init__(config)
        model_id = self._get_cfg("model_id", "meta-llama/Meta-Llama-3.1-8B-Instruct")
        self._model_name = f"Llama({model_id.split('/')[-1]})"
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
        纯文本生成。

        Args:
            messages: 消息列表（Llama 会将多条消息拼接为 prompt）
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
            return ModelResponse.error(str(e), self.model_name)
        except Exception as e:
            logger.error("Llama 生成失败: %s", e)
            return ModelResponse.error(str(e), self.model_name)

    def is_available(self) -> bool:
        """检查 transformers 是否可用"""
        try:
            import transformers
            return True
        except ImportError:
            return False

    def cleanup(self) -> None:
        if self._legacy_model is not None:
            try:
                self._legacy_model.clean_up()
            except Exception:
                pass
            self._legacy_model = None
        from utils.device import clear_gpu_cache
        clear_gpu_cache()

    # ---- 内部 ----

    def _get_legacy_model(self):
        """惰性初始化旧的 Llama3 实例（pipeline 加载慢）"""
        if self._legacy_model is None:
            from models.llama import Llama3
            self._legacy_model = Llama3(self.config)
            logger.info("LlamaProvider 已初始化: %s", self._get_cfg("model_id", ""))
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
        return [
            {"role": msg.get("role", "user"), "content": msg.get("content", "")}
            for msg in messages
        ]
