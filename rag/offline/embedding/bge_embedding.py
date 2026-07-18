"""
WisdomHub — BGE Embedding Service

BGE-M3 (BAAI/bge-m3) 嵌入服务。

模型: BAAI/bge-m3
维度: 1024
特性:
- 多语言支持 (中英文混合)
- 支持长文本 (max_seq_length=8192)
- Dense + Sparse 混合检索 (M3 特性)
- L2 归一化 (默认)

用法:
    embedding = BGEEmbedding()
    vec = embedding.encode("这是一个测试文本")
    vecs = embedding.encode_batch(["text1", "text2", "text3"])

依赖:
    pip install sentence-transformers
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, List, Optional

_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from rag.offline.embedding.base import BaseEmbedding
from utils.logger import get_logger

logger = get_logger(__name__)


class BGEEmbedding(BaseEmbedding):
    """
    BGE-M3 嵌入服务。

    基于 sentence-transformers 实现。

    用法:
        # 自动检测设备
        emb = BGEEmbedding()

        # 指定 CPU
        emb = BGEEmbedding(device="cpu")

        # 自定义批大小
        emb = BGEEmbedding(batch_size=64)
    """

    DEFAULT_MODEL = "BAAI/bge-m3"
    DEFAULT_DIMENSION = 1024
    DEFAULT_MAX_SEQ_LENGTH = 8192

    def __init__(
        self,
        model_name: str = DEFAULT_MODEL,
        device: str = "auto",
        normalize: bool = True,
        max_seq_length: int = DEFAULT_MAX_SEQ_LENGTH,
        batch_size: int = 32,
        config: Optional[Any] = None,
    ):
        """
        Args:
            model_name:     模型名称 (默认 BAAI/bge-m3)
            device:         设备 (cpu/cuda/auto)
            normalize:      是否 L2 归一化
            max_seq_length: 最大输入长度
            batch_size:     默认批大小
            config:         额外配置
        """
        super().__init__(model_name=model_name, device=device, normalize=normalize, config=config)
        self.max_seq_length = max_seq_length
        self.batch_size = batch_size
        self._model = None  # 惰性初始化
        self._dimension = self.DEFAULT_DIMENSION

    # ---- 核心接口 ----

    def encode(self, text: str, **kwargs) -> List[float]:
        """
        编码单条文本。

        Args:
            text:   输入文本
            **kwargs: 模型特定参数

        Returns:
            向量 (1024 维)
        """
        if not text or not text.strip():
            logger.warning("BGEEmbedding: 输入文本为空")
            return [0.0] * self.dimension

        model = self._get_model()
        embedding = model.encode(
            [text],
            normalize_embeddings=self.normalize,
            show_progress_bar=False,
            **kwargs,
        )
        return embedding[0].tolist()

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
            向量列表
        """
        if not texts:
            return []

        # 过滤空文本
        valid_indices = [i for i, t in enumerate(texts) if t and t.strip()]
        valid_texts = [texts[i] for i in valid_indices]

        if not valid_texts:
            return [[0.0] * self.dimension] * len(texts)

        logger.info(
            "BGEEmbedding: 批量编码 %d texts (batch=%d)",
            len(valid_texts), batch_size,
        )

        model = self._get_model()

        embeddings = model.encode(
            valid_texts,
            batch_size=batch_size or self.batch_size,
            normalize_embeddings=self.normalize,
            show_progress_bar=show_progress,
            **kwargs,
        )

        # 恢复原始顺序 (空文本填充零向量)
        result = []
        emb_iter = iter(embeddings.tolist())
        for i in range(len(texts)):
            if i in valid_indices:
                result.append(next(emb_iter))
            else:
                result.append([0.0] * self.dimension)

        logger.info("BGEEmbedding: 完成 %d embeddings", len(result))
        return result

    def is_available(self) -> bool:
        """检查模型是否已加载且可用"""
        try:
            self._get_model()
            return True
        except Exception:
            return False

    def cleanup(self) -> None:
        """释放 GPU 显存"""
        if self._model is not None:
            del self._model
            self._model = None

        try:
            from utils.device import clear_gpu_cache
            clear_gpu_cache()
        except Exception:
            pass

        logger.info("BGEEmbedding: 已清理")

    # ---- 内部方法 ----

    def _get_model(self):
        """惰性初始化模型 (首次调用时加载)"""
        if self._model is not None:
            return self._model

        try:
            from sentence_transformers import SentenceTransformer
        except ImportError:
            raise ImportError(
                "sentence-transformers 未安装。请运行: pip install sentence-transformers"
            )

        # 确定设备
        if self.device == "auto":
            from utils.device import is_cuda_available
            device = "cuda" if is_cuda_available() else "cpu"
        else:
            device = self.device

        logger.info("BGEEmbedding: 加载模型 %s (device=%s)", self.model_name, device)

        self._model = SentenceTransformer(
            self.model_name,
            device=device,
        )

        # 设置最大长度
        if hasattr(self._model, 'max_seq_length'):
            self._model.max_seq_length = self.max_seq_length

        # 验证维度
        test_vec = self._model.encode(["test"], normalize_embeddings=False)
        actual_dim = test_vec.shape[1]
        if actual_dim != self._dimension:
            logger.info(
                "BGEEmbedding: 实际维度=%d (预期=%d), 自动更新",
                actual_dim, self._dimension,
            )
            self._dimension = actual_dim

        logger.info("BGEEmbedding: 就绪 (dim=%d, max_seq=%d)", self.dimension, self.max_seq_length)
        return self._model
