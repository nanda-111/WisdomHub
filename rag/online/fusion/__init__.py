"""
WisdomHub — Result Fusion

检索结果融合算法。
"""
from rag.online.fusion.rrf import rrf_fusion, weighted_rrf_fusion

__all__ = ["rrf_fusion", "weighted_rrf_fusion"]
