"""
WisdomHub — BaseEmbedding 抽象接口

所有 Embedding 服务必须继承此类。

设计原则:
1. encode(text) — 单文本编码
2. encode_batch(texts) — 批量编码 (用于离线索引)
3. 统一返回 List[float]
4. 子类负责模型加载和设备管理
"""

from abc import ABC, abstractmethod
from typing import Any, List, Optional, Union


class BaseEmbedding(ABC):
    """
    Embedding 服务抽象基类。

    职责:
    - 加载嵌入模型
    - 将文本编码为向量
    - 管理设备 (CPU/GPU)

    子类必须实现:
    - encode()
    - encode_batch()

    用法:
        embedding = BGEEmbedding(model_name="BAAI/bge-m3")
        vec = embedding.encode("Hello world")
        vecs = embedding.encode_batch(["text1", "text2", "text3"])
        print(f"Dimension: {embedding.dimension}")
    """

    def __init__(
        self,
        model_name: str,
        device: str = "auto",
        normalize: bool = True,
        config: Optional[Any] = None,
    ):
        """
        Args:
            model_name: 模型名称或路径
            device:     设备 (cpu/cuda/auto)
            normalize:  是否 L2 归一化
            config:     额外配置
        """
        self.model_name = model_name
        self.device = device
        self.normalize = normalize
        self.config = config
        self._dimension: Optional[int] = None

    @property
    def dimension(self) -> Optional[int]:
        """向量维度"""
        return self._dimension

    @abstractmethod
    def encode(self, text: str, **kwargs) -> List[float]:
        """
        编码单条文本。

        Args:
            text:   输入文本
            **kwargs: 模型特定参数

        Returns:
            向量 (List[float])
        """
        ...

    @abstractmethod
    def encode_batch(
        self,
        texts: List[str],
        batch_size: int = 32,
        show_progress: bool = False,
        **kwargs,
    ) -> List[List[float]]:
        """
        批量编码文本。

        Args:
            texts:         文本列表
            batch_size:    批大小
            show_progress: 是否显示进度条
            **kwargs:      模型特定参数

        Returns:
            向量列表 (List[List[float]])
        """
        ...

    @abstractmethod
    def is_available(self) -> bool:
        """
        检查模型是否可用。

        Returns:
            True 如果模型已加载且可用
        """
        ...

    def cleanup(self) -> None:
        """清理资源 (GPU 缓存)"""
        pass

    def __repr__(self) -> str:
        return f"<{self.__class__.__name__}(model={self.model_name}, dim={self.dimension})>"
