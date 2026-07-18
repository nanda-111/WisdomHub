"""
测试: RRF Fusion
"""

import sys
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))


class TestRRFFusion:
    def _make_result(self, chunk_id, doc_id, content, score):
        from rag.online.schemas.retrieval import RetrievalResult
        return RetrievalResult(
            chunk_id=chunk_id,
            document_id=doc_id,
            content=content,
            score=score,
            source_type="test",
        )

    def test_rrf_basic(self):
        from rag.online.fusion.rrf import rrf_fusion

        dense = [
            self._make_result("c1", "d1", "Doc 1 content", 0.9),
            self._make_result("c2", "d1", "Doc 2 content", 0.8),
            self._make_result("c3", "d2", "Doc 3 content", 0.7),
        ]
        sparse = [
            self._make_result("c2", "d1", "Doc 2 content", 0.9),
            self._make_result("c4", "d3", "Doc 4 content", 0.8),
            self._make_result("c1", "d1", "Doc 1 content", 0.6),
        ]

        fused = rrf_fusion(dense, sparse, k=60, top_k=10)
        assert len(fused) > 0
        # c1 和 c2 在两个列表中都有，应该得分更高
        c1_fused = next((r for r in fused if r.chunk_id == "c1"), None)
        c2_fused = next((r for r in fused if r.chunk_id == "c2"), None)
        assert c1_fused is not None
        assert c2_fused is not None
        assert c1_fused.source_type == "hybrid"

    def test_weighted_rrf(self):
        from rag.online.fusion.rrf import weighted_rrf_fusion

        dense = [
            self._make_result("c1", "d1", "Dense only", 0.9),
        ]
        sparse = [
            self._make_result("c2", "d2", "Sparse only", 0.9),
        ]

        # Dense 权重高 → c1 排前面
        fused_dense_biased = weighted_rrf_fusion(
            dense, sparse, dense_weight=0.9, sparse_weight=0.1, top_k=10,
        )
        assert fused_dense_biased[0].chunk_id == "c1"

        # Sparse 权重高 → c2 排前面
        fused_sparse_biased = weighted_rrf_fusion(
            dense, sparse, dense_weight=0.1, sparse_weight=0.9, top_k=10,
        )
        assert fused_sparse_biased[0].chunk_id == "c2"

    def test_rrf_empty_input(self):
        from rag.online.fusion.rrf import rrf_fusion
        assert rrf_fusion() == []
        assert rrf_fusion([], []) == []

    def test_rrf_single_list(self):
        from rag.online.fusion.rrf import rrf_fusion

        results = [
            self._make_result("c1", "d1", "Content 1", 0.9),
            self._make_result("c2", "d1", "Content 2", 0.5),
        ]
        fused = rrf_fusion(results, top_k=5)
        assert len(fused) == 2
        assert fused[0].chunk_id == "c1"

    def test_rrf_top_k_limit(self):
        from rag.online.fusion.rrf import rrf_fusion

        dense = [self._make_result(f"c{i}", "d1", f"Content {i}", 1.0 - i * 0.1) for i in range(10)]
        sparse = [self._make_result(f"c{i+5}", "d2", f"Content {i+5}", 1.0 - i * 0.1) for i in range(10)]

        fused = rrf_fusion(dense, sparse, k=60, top_k=5)
        assert len(fused) <= 5

    def test_rrf_scores_descending(self):
        from rag.online.fusion.rrf import rrf_fusion

        dense = [self._make_result(f"c{i}", "d1", f"C{i}", 1.0 - i * 0.1) for i in range(5)]
        fused = rrf_fusion(dense, top_k=5)
        for i in range(len(fused) - 1):
            assert fused[i].score >= fused[i + 1].score
