"""
测试: Dense / Sparse / Hybrid Retriever
"""

import sys
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))


class TestSparseRetriever:
    """BM25 Sparse Retriever 测试"""

    def _make_sparse(self):
        from rag.online.retriever.sparse import SparseRetriever
        return SparseRetriever(k1=1.5, b=0.75)

    @staticmethod
    def _sample_docs():
        return [
            {"id": "c1", "document_id": "doc1", "content": "员工请假流程说明文档", "metadata": {"page": 1}},
            {"id": "c2", "document_id": "doc1", "content": "请假审批规则和流程", "metadata": {"page": 2}},
            {"id": "c3", "document_id": "doc2", "content": "假期管理制度与考勤办法", "metadata": {"page": 1}},
            {"id": "c4", "document_id": "doc3", "content": "Python编程语言入门教程", "metadata": {"page": 1}},
            {"id": "c5", "document_id": "doc3", "content": "机器学习算法原理与实践应用", "metadata": {"page": 2}},
        ]

    def test_add_and_search(self):
        retriever = self._make_sparse()
        retriever.add_documents(self._sample_docs())
        assert retriever.document_count == 5

        results = retriever.search("请假流程", top_k=3)
        assert len(results) > 0
        assert results[0].source_type == "sparse"

    def test_relevant_results(self):
        retriever = self._make_sparse()
        retriever.add_documents(self._sample_docs())

        results = retriever.search("请假", top_k=5)
        assert len(results) >= 2  # c1, c2 都应该匹配

        # 最高分应该与 "请假" 相关
        assert any("请假" in r.content for r in results[:2])

    def test_empty_query(self):
        retriever = self._make_sparse()
        retriever.add_documents(self._sample_docs())
        assert retriever.search("") == []
        assert retriever.search("   ") == []

    def test_no_docs(self):
        retriever = self._make_sparse()
        assert retriever.search("test", top_k=5) == []

    def test_remove_document(self):
        retriever = self._make_sparse()
        retriever.add_documents(self._sample_docs())
        assert retriever.document_count == 5

        retriever.remove_document("c1")
        assert retriever.document_count == 4
        assert retriever.remove_document("nonexistent") is False

    def test_score_normalization(self):
        retriever = self._make_sparse()
        retriever.add_documents(self._sample_docs())
        results = retriever.search("请假", top_k=5)
        for r in results:
            assert 0.0 <= r.score <= 1.0

    def test_chinese_tokenization(self):
        retriever = self._make_sparse()
        tokens = retriever._tokenize("员工请假流程")
        assert len(tokens) > 0
        # 应该包含 bigram
        assert "员工" in tokens or "请假" in tokens

    def test_english_tokenization(self):
        retriever = self._make_sparse()
        tokens = retriever._tokenize("Hello World Python")
        assert "hello" in tokens
        assert "world" in tokens


class TestDenseRetriever:
    """Dense Retriever 接口测试 (不连接 Milvus)"""

    def test_no_embedding_service(self):
        from rag.online.retriever.dense import DenseRetriever
        retriever = DenseRetriever()  # 无 embedding_service
        assert retriever.search("test") == []
        assert not retriever.is_ready()

    def test_no_query(self):
        from rag.online.retriever.dense import DenseRetriever
        retriever = DenseRetriever()
        assert retriever.search("") == []


class TestHybridRetriever:
    """Hybrid Retriever 测试"""

    def test_sparse_only(self):
        from rag.online.retriever.sparse import SparseRetriever
        from rag.online.retriever.hybrid import HybridRetriever
        from rag.online.schemas.retrieval import HybridSearchResult

        sparse = SparseRetriever()
        sparse.add_documents([
            {"id": "c1", "document_id": "d1", "content": "员工请假流程"},
            {"id": "c2", "document_id": "d1", "content": "请假审批规则"},
        ])

        hybrid = HybridRetriever(sparse_retriever=sparse)
        assert hybrid.is_ready()

        results = hybrid.search("请假", top_k=5)
        assert len(results) > 0

    def test_no_retrievers(self):
        from rag.online.retriever.hybrid import HybridRetriever
        hybrid = HybridRetriever()  # 无任何检索器
        assert not hybrid.is_ready()
        assert hybrid.search("test") == []

    def test_search_hybrid_detail(self):
        from rag.online.retriever.sparse import SparseRetriever
        from rag.online.retriever.hybrid import HybridRetriever
        from rag.online.schemas.retrieval import HybridSearchResult

        sparse = SparseRetriever()
        sparse.add_documents([
            {"id": "c1", "document_id": "d1", "content": "Python语言基础教程"},
            {"id": "c2", "document_id": "d1", "content": "机器学习入门"},
        ])

        hybrid = HybridRetriever(sparse_retriever=sparse)
        result = hybrid.search_hybrid("Python", top_k=5)

        assert isinstance(result, HybridSearchResult)
        assert result.query == "Python"
        assert len(result.sparse_results) > 0
        assert len(result.dense_results) == 0  # 无 dense
        assert len(result.fused_results) > 0
        assert result.total_latency_ms > 0
