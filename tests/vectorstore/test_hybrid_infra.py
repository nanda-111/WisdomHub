"""
测试: Hybrid Retrieval 端到端 (Infrastructure 集成)
"""

import sys
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))


class TestHybridWithInfra:
    """端到端测试: HybridRetriever + Sparse BM25"""

    def _make_sparse_results(self, retriever, query):
        return retriever.search(query, top_k=5)

    def test_simple_hybrid_workflow(self):
        """Sparse-only 基本工作流"""
        from rag.online.retriever.sparse import SparseRetriever
        from rag.online.retriever.hybrid import HybridRetriever
        from rag.online.query.processor import QueryProcessor
        from rag.online.context.builder import ContextBuilder

        # Setup
        sparse = SparseRetriever()
        sparse.add_documents([
            {"id": "c1", "document_id": "d1", "content": "员工请假需要提前三天提交申请，经部门经理审批后方可休假。", "metadata": {"page": 1}},
            {"id": "c2", "document_id": "d1", "content": "年假累计不超过15天，可分段休假，每次至少半天。", "metadata": {"page": 2}},
            {"id": "c3", "document_id": "d2", "content": "病假需提供医院证明，3天以内由部门审批，3天以上需HR审批。", "metadata": {"page": 1}},
            {"id": "c4", "document_id": "d3", "content": "Python是一种解释型编程语言，由Guido van Rossum于1991年创建。", "metadata": {"page": 1}},
        ])

        hybrid = HybridRetriever(sparse_retriever=sparse)
        processor = QueryProcessor()
        builder = ContextBuilder(max_tokens=2000)

        # Query
        req = processor.process("请假需要什么流程？")
        results = hybrid.search(req.query, top_k=3)

        assert len(results) > 0
        # 应该返回与请假相关的内容
        assert any("请假" in r.content or "病假" in r.content for r in results)

        # Context
        ctx = builder.build(results)
        assert ctx.total_chunks > 0
        assert "formatted_text" in ctx.__dict__

    def test_empty_sparse_index(self):
        """空索引应返回空列表"""
        from rag.online.retriever.sparse import SparseRetriever
        from rag.online.retriever.hybrid import HybridRetriever

        sparse = SparseRetriever()
        hybrid = HybridRetriever(sparse_retriever=sparse)
        results = hybrid.search("test")
        assert results == []


class TestConfigLoading:
    def test_vector_config(self):
        """验证 vector.yaml 可正常加载"""
        import yaml
        config_path = Path(__file__).parent.parent.parent / "config" / "vector.yaml"

        with open(config_path, "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f)

        assert "milvus" in cfg
        assert "elasticsearch" in cfg
        assert "reranker" in cfg
        assert "hybrid" in cfg
        assert cfg["milvus"]["host"] == "localhost"
        assert cfg["reranker"]["model"].startswith("BAAI")
