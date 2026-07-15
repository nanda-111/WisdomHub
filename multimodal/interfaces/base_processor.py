"""
WisdomHub — BaseProcessor 抽象接口

定义所有多模态处理器的统一接口。

设计原则:
1. process() — 核心处理方法，子类必须实现
2. validate() — 输入验证，基类提供默认实现
3. 所有 Processor 不直接调用 LLM（VisionProcessor 除外）
"""

from abc import ABC, abstractmethod
from typing import Any, Optional


class BaseProcessor(ABC):
    """
    多模态处理器抽象基类。

    每个 Processor 负责一种模态的特定处理:
    - ImageProcessor:  图片 → ImageContent
    - OCRProcessor:    图片 → OCRResult
    - DocumentProcessor: 文件 → MediaDocument
    - VisionProcessor: 图片 → 视觉理解结果

    用法:
        processor = ImageProcessor()
        if processor.validate("image.png"):
            result = processor.process("image.png")
    """

    def __init__(self, config: Optional[Any] = None):
        self.config = config
        self._name: str = self.__class__.__name__

    @property
    def name(self) -> str:
        return self._name

    @abstractmethod
    def process(self, input_data: Any, **kwargs) -> Any:
        """
        核心处理方法。

        Args:
            input_data: 输入数据（文件路径 / PIL Image / bytes）
            **kwargs:   处理器特定参数

        Returns:
            处理结果（类型取决于具体 Processor）

        Raises:
            ValueError: 输入无效
            FileNotFoundError: 文件不存在
        """
        ...

    def validate(self, input_data: Any) -> bool:
        """
        验证输入是否可处理。

        基类默认返回 True，子类可覆盖以增加类型/格式检查。

        Args:
            input_data: 待验证的输入

        Returns:
            True 如果输入有效
        """
        return True

    def cleanup(self) -> None:
        """清理处理器资源"""
        pass

    def __repr__(self) -> str:
        return f"<{self.name}>"
