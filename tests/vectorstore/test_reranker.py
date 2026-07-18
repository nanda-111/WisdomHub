"""
测试: Reranker
"""

import sys
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))


class TestRerankerService:
    def _make_result(self, chunk_id, content, score=0.9):
        from rag.online.schemas.retrieval import RetrievalResult
        return RetrievalResult(
            chunk_id=chunk_id,
            document_id="d1",
            content=content,
            score=score,
            source_type="hybrid",
        )

    def test_noop_reranker(self):
        from rag.online.rerank.base import NoOpReranker

        results = [
            self._make_result("c1", "content 1", 0.9),
            self._make_result("c2", "content 2", 0.5),
            self._make_result("c3", "content 3", 0.7),
        ]

        reranker = NoOpReranker()
        reranked = reranker.rerank("query", results, top_k=2)
        assert len(reranked) == 2
        assert reranked[0].chunk_id == "c1"

    def test_bge_no_model_fallback(self):
        """BGE 模型不可用时应回退到分数排序"""
        from rag.rerank.bge_reranker import BGERerankerService

        results = [
            self._make_result("c1", "high score", 0.95),
            self._make_result("c2", "low score", 0.3),
        ]

        reranker = BGERerankerService(model_name="nonexistent/model")
        reranked = reranker.rerank("test query", results, top_k=5)
        assert len(reranked) == 2
        assert reranked[0].score >= reranked[1].score

    def test_bge_service_init(self):
        from rag.rerank.bge_reranker import BGERerankerService

        s = BGERerankerService()
        assert s.model_name == "BAAI/bge-reranker-v2-m3"
        assert s.top_k == 5
        assert s.input_top_k == 50
        assert s.batch_size == 16

    def test_bge_score_sort_fallback(self):
        from rag.rerank.bge_reranker import BGERerankerService

        results = [
            self._make_result("c1", "C", 0.3),
            self._make_result("c2", "A", 0.9),
            self._make_result("c3", "B", 0.5),
        ]

        sorted_results = BGERerankerService._score_sort(results, 2)
        assert len(sorted_results) == 2
        assert sorted_results[0].chunk_id == "c2"  # 最高分
