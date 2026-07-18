"""
WisdomHub — Reciprocal Rank Fusion (RRF)

RRF 是一种无监督的结果融合算法，将多个检索结果列表合并为单一排序列表。

公式:
    RRF_score(d) = Σ 1 / (k + rank_i(d))

    其中:
    - k: 平滑参数 (默认 60)，防止高排名结果主导
    - rank_i(d): 文档 d 在第 i 个结果列表中的排名 (1-based)

加权 RRF:
    RRF_score(d) = Σ w_i * 1 / (k + rank_i(d))

参考:
    Cormack et al. "Reciprocal Rank Fusion outperforms Condorcet and
    individual rank learning methods." SIGIR 2009.

用法:
    from rag.online.fusion.rrf import rrf_fusion

    fused = rrf_fusion(dense_results, sparse_results, k=60, top_k=20)
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from rag.online.schemas.retrieval import RetrievalResult

from utils.logger import get_logger

logger = get_logger(__name__)


def rrf_fusion(
    *result_lists: Sequence[RetrievalResult],
    k: int = 60,
    top_k: int = 20,
) -> List[RetrievalResult]:
    """
    RRF (Reciprocal Rank Fusion) 融合多路检索结果。

    对所有结果列表等权重融合。

    Args:
        *result_lists: 多个 RetrievalResult 列表
        k:             RRF 平滑参数 (默认 60)
        top_k:         返回结果数

    Returns:
        融合后的 RetrievalResult 列表 (按 RRF score 降序)

    Example:
        dense_results = dense.search(query, top_k=20)
        sparse_results = sparse.search(query, top_k=20)
        fused = rrf_fusion(dense_results, sparse_results, k=60, top_k=10)
    """
    if not result_lists:
        return []

    # 按 chunk_id 聚合 RRF 分数
    scores: Dict[str, float] = {}
    results_map: Dict[str, RetrievalResult] = {}

    for result_list in result_lists:
        for rank, result in enumerate(result_list, start=1):
            key = result.chunk_id or result.document_id or result.content[:50]

            rrf_score = 1.0 / (k + rank)
            scores[key] = scores.get(key, 0.0) + rrf_score

            # 保留最高分的原始结果
            if key not in results_map or result.score > results_map[key].score:
                results_map[key] = result

    # 按 RRF 分数排序
    sorted_keys = sorted(scores.keys(), key=lambda x: scores[x], reverse=True)
    top_keys = sorted_keys[:top_k]

    # 构建融合结果
    fused = []
    for key in top_keys:
        result = results_map[key]
        fused.append(
            RetrievalResult(
                chunk_id=result.chunk_id,
                document_id=result.document_id,
                content=result.content,
                score=round(scores[key], 6),
                source_type="hybrid",
                page_index=result.page_index,
                metadata={
                    **result.metadata,
                    "rrf_score": round(scores[key], 6),
                },
                embedding=result.embedding,
            )
        )

    logger.debug("RRF: %d lists → %d fused (top_k=%d)", len(result_lists), len(fused), top_k)
    return fused


def weighted_rrf_fusion(
    dense_results: Sequence[RetrievalResult],
    sparse_results: Sequence[RetrievalResult],
    k: int = 60,
    top_k: int = 20,
    dense_weight: float = 0.6,
    sparse_weight: float = 0.4,
) -> List[RetrievalResult]:
    """
    加权 RRF 融合。

    为 Dense 和 Sparse 结果分配不同权重。

    Args:
        dense_results:  Dense 检索结果
        sparse_results: Sparse 检索结果
        k:              RRF 平滑参数
        top_k:          返回结果数
        dense_weight:   Dense 权重 (默认 0.6)
        sparse_weight:  Sparse 权重 (默认 0.4)

    Returns:
        融合后的 RetrievalResult 列表

    Example:
        fused = weighted_rrf_fusion(
            dense, sparse, k=60, dense_weight=0.7, sparse_weight=0.3,
        )
    """
    scores: Dict[str, float] = {}
    results_map: Dict[str, RetrievalResult] = {}

    # Dense 结果
    for rank, result in enumerate(dense_results, start=1):
        key = result.chunk_id or result.content[:50]
        rrf_score = dense_weight * 1.0 / (k + rank)
        scores[key] = scores.get(key, 0.0) + rrf_score

        if key not in results_map or result.score > results_map[key].score:
            results_map[key] = result

    # Sparse 结果
    for rank, result in enumerate(sparse_results, start=1):
        key = result.chunk_id or result.content[:50]
        rrf_score = sparse_weight * 1.0 / (k + rank)
        scores[key] = scores.get(key, 0.0) + rrf_score

        if key not in results_map or result.score > results_map[key].score:
            results_map[key] = result

    # 排序
    sorted_keys = sorted(scores.keys(), key=lambda x: scores[x], reverse=True)
    top_keys = sorted_keys[:top_k]

    fused = []
    for key in top_keys:
        result = results_map[key]
        fused.append(
            RetrievalResult(
                chunk_id=result.chunk_id,
                document_id=result.document_id,
                content=result.content,
                score=round(scores[key], 6),
                source_type="hybrid",
                page_index=result.page_index,
                metadata={
                    **result.metadata,
                    "rrf_score": round(scores[key], 6),
                    "dense_weight": dense_weight,
                    "sparse_weight": sparse_weight,
                },
                embedding=result.embedding,
            )
        )

    logger.debug(
        "Weighted RRF: dense=%d sparse=%d → %d fused (w_d=%.1f w_s=%.1f)",
        len(dense_results), len(sparse_results), len(fused),
        dense_weight, sparse_weight,
    )
    return fused
