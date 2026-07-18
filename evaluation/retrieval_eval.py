"""
WisdomHub — Retrieval Evaluation

评测指标:
- Recall@K: 前 K 个结果中命中正确答案的比例
- MRR: Mean Reciprocal Rank (第一个正确答案的排位)
- NDCG@K: Normalized Discounted Cumulative Gain
"""

from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from utils.logger import get_logger

logger = get_logger(__name__)


class RetrievalEvaluator:
    """
    检索评测器。

    用法:
        evaluator = RetrievalEvaluator()
        metrics = evaluator.evaluate(test_queries, retriever)
        # → {"recall@5": 0.85, "mrr": 0.72, "ndcg@10": 0.68}
    """

    def __init__(self, k_values: List[int] = None):
        self.k_values = k_values or [1, 3, 5, 10, 20]

    def evaluate(
        self,
        queries: List[Dict[str, Any]],
        retriever=None,
        search_fn=None,
    ) -> Dict[str, float]:
        """
        批量评测。

        Args:
            queries:   [{"query": "...", "relevant_ids": ["c1","c3"]}, ...]
            retriever: 检索器实例 (有 search 方法)
            search_fn: 自定义搜索函数 (query, top_k) → List[RetrievalResult]

        Returns:
            指标汇总
        """
        all_metrics = []

        for q in queries:
            query_text = q["query"]
            relevant_ids = set(q.get("relevant_ids", []))

            # 搜索
            if search_fn:
                results = search_fn(query_text, top_k=max(self.k_values))
            elif retriever:
                results = retriever.search(query_text, top_k=max(self.k_values))
            else:
                continue

            result_ids = [r.chunk_id for r in results] if hasattr(results[0], 'chunk_id') else [r.get("id", "") for r in results]

            # 计算指标
            metrics = {}
            for k in self.k_values:
                metrics.update(self._compute_metrics(query_text, result_ids[:k], relevant_ids, k))

            all_metrics.append(metrics)

        # 平均
        return self._average(all_metrics)

    def _compute_metrics(
        self, query: str, retrieved_ids: List[str], relevant_ids: set, k: int,
    ) -> Dict[str, float]:
        return {
            f"recall@{k}": self._recall_at_k(retrieved_ids, relevant_ids),
            f"precision@{k}": self._precision_at_k(retrieved_ids, relevant_ids),
        }

    @staticmethod
    def recall_at_k(retrieved: List[str], relevant: set, k: int) -> float:
        """Recall@K"""
        if not relevant:
            return 0.0
        hits = sum(1 for r in retrieved[:k] if r in relevant)
        return hits / len(relevant)

    @staticmethod
    def mrr(results_list: List[Tuple[List[str], set]]) -> float:
        """Mean Reciprocal Rank"""
        total = 0.0
        for retrieved, relevant in results_list:
            for i, doc_id in enumerate(retrieved):
                if doc_id in relevant:
                    total += 1.0 / (i + 1)
                    break
        return total / len(results_list) if results_list else 0.0

    @staticmethod
    def ndcg_at_k(retrieved: List[str], relevant_scores: Dict[str, float], k: int) -> float:
        """NDCG@K"""
        dcg = sum(
            relevant_scores.get(doc_id, 0.0) / math.log2(i + 2)
            for i, doc_id in enumerate(retrieved[:k])
        )
        ideal = sorted(relevant_scores.values(), reverse=True)[:k]
        idcg = sum(s / math.log2(i + 2) for i, s in enumerate(ideal)) if ideal else 1.0
        return dcg / idcg if idcg > 0 else 0.0

    @staticmethod
    def _average(metrics_list: List[Dict]) -> Dict[str, float]:
        if not metrics_list:
            return {}
        result = {}
        for key in metrics_list[0]:
            values = [m[key] for m in metrics_list]
            result[key] = round(sum(values) / len(values), 4)
        return result


# Convenience
def recall_at_k(retrieved, relevant, k):
    return RetrievalEvaluator.recall_at_k(retrieved, relevant, k)


def mrr(results_list):
    return RetrievalEvaluator.mrr(results_list)


def ndcg_at_k(retrieved, relevant_scores, k):
    return RetrievalEvaluator.ndcg_at_k(retrieved, relevant_scores, k)
