"""
WisdomHub — BGE Reranker Service

BGE-Reranker Cross-encoder 重排序。

模型: BAAI/bge-reranker-v2-m3
类型: Cross-encoder
输入: (query, document) pairs
输出: 相关性分数 (0-1)

流程:
    Hybrid Top-50 → Reranker → Top-5

用法:
    from rag.rerank.bge_reranker import BGERerankerService

    reranker = BGERerankerService()
    results = reranker.rerank("员工请假", documents, top_k=5)
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, List, Optional

_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from rag.online.schemas.retrieval import RetrievalResult
from utils.logger import get_logger

logger = get_logger(__name__)


class BGERerankerService:
    """
    BGE-Reranker 服务。

    使用 SentenceTransformer CrossEncoder 进行 cross-encoding 重排序。

    特性:
    - 惰性加载 (首次调用时加载模型)
    - GPU 自动检测
    - 异常回退 (加载失败 → NoOp)

    用法:
        reranker = BGERerankerService(model_name="BAAI/bge-reranker-v2-m3")
        reranked = reranker.rerank(query, results, top_k=5)
    """

    DEFAULT_MODEL = "BAAI/bge-reranker-v2-m3"

    def __init__(
        self,
        model_name: str = DEFAULT_MODEL,
        device: str = "auto",
        top_k: int = 5,
        input_top_k: int = 50,
        batch_size: int = 16,
        max_length: int = 512,
        config: Optional[Any] = None,
    ):
        """
        Args:
            model_name:   模型名称
            device:       设备 (auto/cuda/cpu)
            top_k:        最终返回数
            input_top_k:  重排序输入数 (Hybrid 候选数)
            batch_size:   批大小
            max_length:   最大输入长度
            config:       额外配置
        """
        self.model_name = model_name
        self.device = device
        self.top_k = top_k
        self.input_top_k = input_top_k
        self.batch_size = batch_size
        self.max_length = max_length
        self.config = config
        self._model = None
        self._model_loaded = False

    # ---- 核心接口 ----

    def rerank(
        self,
        query: str,
        results: List[RetrievalResult],
        top_k: Optional[int] = None,
        **kwargs,
    ) -> List[RetrievalResult]:
        """
        重排序检索结果。

        Args:
            query:   原始查询
            results: 检索结果列表 (Hybrid Top-50)
            top_k:   返回结果数 (覆盖配置)
            **kwargs: 模型参数

        Returns:
            重排序后的 Top-K 结果
        """
        final_top_k = top_k or self.top_k
        candidates = results[:self.input_top_k] if len(results) > self.input_top_k else results

        if not candidates:
            return []

        if not self._ensure_model():
            logger.warning("Reranker 模型不可用，使用原始排序")
            return self._score_sort(candidates, final_top_k)

        logger.info(
            "BGEReranker: rerank %d candidates → top %d (model=%s)",
            len(candidates), final_top_k, self.model_name,
        )

        try:
            # 构建 (query, document) pairs
            pairs = [[query, r.content[:self.max_length]] for r in candidates]

            # Cross-encode
            scores = self._model.predict(
                pairs,
                batch_size=kwargs.get("batch_size", self.batch_size),
                show_progress_bar=False,
            )

            # 附加分数并排序
            scored = list(zip(candidates, scores))
            scored.sort(key=lambda x: x[1], reverse=True)

            reranked = []
            for result, score in scored[:final_top_k]:
                reranked.append(
                    RetrievalResult(
                        chunk_id=result.chunk_id,
                        document_id=result.document_id,
                        content=result.content,
                        score=float(score),
                        source_type="reranked",
                        page_index=result.page_index,
                        metadata={
                            **result.metadata,
                            "rerank_score": round(float(score), 4),
                            "reranker": self.model_name,
                            "original_score": round(result.score, 4),
                        },
                        embedding=result.embedding,
                    )
                )

            logger.info(
                "BGEReranker: %d → %d results (top_score=%.3f)",
                len(candidates), len(reranked),
                reranked[0].score if reranked else 0,
            )
            return reranked

        except Exception as e:
            logger.error("BGEReranker 失败: %s, 回退原始排序", e)
            return self._score_sort(candidates, final_top_k)

    # ---- 模型管理 ----

    def _ensure_model(self) -> bool:
        """确保模型已加载"""
        if self._model_loaded:
            return True

        try:
            from sentence_transformers import CrossEncoder

            device = self.device
            if device == "auto":
                try:
                    from utils.device import is_cuda_available
                    device = "cuda" if is_cuda_available() else "cpu"
                except Exception:
                    device = "cpu"

            self._model = CrossEncoder(
                self.model_name,
                device=device,
                max_length=self.max_length,
            )
            self._model_loaded = True
            logger.info("BGEReranker: 模型已加载 %s (device=%s)", self.model_name, device)
            return True

        except ImportError:
            logger.debug("sentence-transformers 未安装")
            return False
        except Exception as e:
            logger.warning("BGEReranker 模型加载失败: %s", e)
            return False

    def is_available(self) -> bool:
        return self._ensure_model()

    def cleanup(self) -> None:
        if self._model:
            del self._model
            self._model = None
            self._model_loaded = False

    # ---- 回退 ----

    @staticmethod
    def _score_sort(results: List[RetrievalResult], top_k: int) -> List[RetrievalResult]:
        """按原始分数排序 (回退)"""
        return sorted(results, key=lambda r: r.score, reverse=True)[:top_k]
