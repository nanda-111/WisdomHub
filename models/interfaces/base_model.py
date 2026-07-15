"""
WisdomHub — 模型抽象接口

定义企业级 LLM Provider 必须实现的接口。

设计原则:
1. 使用 ABC 强制子类实现核心方法
2. 分离 text-only / vision / embedding 三种调用模式
3. 使用 ModelResponse 统一返回值，不用不稳定的元组
4. 与旧代码兼容 — 旧 models/ 代码继续可用
"""

from abc import ABC, abstractmethod
from typing import Any, List, Optional, Union

# Forward reference for type hint (resolved at runtime)
# ModelResponse is imported lazily to avoid circular import


class BaseLLMProvider(ABC):
    """
    大语言模型抽象基类。

    所有 LLM Provider 必须实现 generate 方法。
    可选实现 generate_with_image（视觉模型）和 embed（嵌入模型）。

    与旧 BaseModel 的区别:
    - 旧: predict(question, texts, images, history) → 一个方法处理所有
    - 新: generate(messages) / generate_with_image(messages, images) → 职责分离
    """

    def __init__(self, config: Any):
        """
        Args:
            config: 模型配置（兼容 OmegaConf / dict / Settings）
        """
        self.config = config
        self._model_name: str = self.__class__.__name__

    @property
    def model_name(self) -> str:
        """模型名称标识"""
        return self._model_name

    @abstractmethod
    def generate(
        self,
        messages: List[dict],
        **kwargs: Any,
    ) -> "ModelResponse":
        """
        纯文本生成。

        Args:
            messages: 消息列表，格式 [{"role": "user", "content": "..."}]
            **kwargs: 模型特定参数（temperature, max_tokens 等）

        Returns:
            ModelResponse 统一响应对象

        Raises:
            NotImplementedError: 子类必须实现
        """
        ...

    def generate_with_image(
        self,
        messages: List[dict],
        images: List[str],
        **kwargs: Any,
    ) -> "ModelResponse":
        """
        视觉语言生成（支持图片输入）。

        默认抛出 NotImplementedError — 纯文本模型无需实现。

        Args:
            messages: 消息列表
            images:   图片路径列表
            **kwargs: 模型特定参数

        Returns:
            ModelResponse
        """
        raise NotImplementedError(
            f"{self.model_name} 不支持图像输入。"
            f"请使用 Vision Provider（如 QwenProvider, OpenAIProvider）。"
        )

    def embed(
        self,
        texts: Union[str, List[str]],
        **kwargs: Any,
    ) -> List[List[float]]:
        """
        文本嵌入。

        默认抛出 NotImplementedError — 非嵌入模型无需实现。

        Args:
            texts: 单个文本或文本列表
            **kwargs: 模型特定参数

        Returns:
            嵌入向量列表
        """
        raise NotImplementedError(
            f"{self.model_name} 不支持文本嵌入。"
            f"请使用 Embedding Provider。"
        )

    @abstractmethod
    def is_available(self) -> bool:
        """
        检查模型是否可用（API 可达 / 本地模型已加载）。

        Returns:
            True 如果模型就绪
        """
        ...

    def cleanup(self) -> None:
        """清理资源（GPU 缓存等）。默认空操作。"""
        pass

    def __repr__(self) -> str:
        return f"<{self.model_name}>"
