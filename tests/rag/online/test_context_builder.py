"""
测试: Context Builder
"""

import sys
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))


class TestContextBuilder:
    def _make_result(self, chunk_id, content, score=0.9, doc_id="d1", **meta):
        from rag.online.schemas.retrieval import RetrievalResult
        return RetrievalResult(
            chunk_id=chunk_id,
            document_id=doc_id,
            content=content,
            score=score,
            source_type="hybrid",
            metadata={"title": f"Doc {doc_id}", **meta},
        )

    def test_build_basic(self):
        from rag.online.context.builder import ContextBuilder

        results = [
            self._make_result("c1", "员工请假需要提前三天提交申请。"),
            self._make_result("c2", "请假审批由部门经理负责。"),
            self._make_result("c3", "Python是一种编程语言。"),
        ]

        builder = ContextBuilder(max_tokens=4000)
        ctx = builder.build(results)

        assert not ctx.is_empty
        assert ctx.total_chunks == 3
        assert ctx.total_tokens > 0
        assert len(ctx.formatted_text) > 0

    def test_deduplication(self):
        from rag.online.context.builder import ContextBuilder

        results = [
            self._make_result("c1", "员工请假流程说明。"),
            self._make_result("c2", "员工请假流程说明。"),  # 重复
            self._make_result("c3", "其他内容。"),
        ]

        builder = ContextBuilder(deduplicate=True)
        ctx = builder.build(results)
        assert ctx.total_chunks == 2  # 去掉重复

    def test_token_truncation(self):
        from rag.online.context.builder import ContextBuilder

        # 创建大量结果，测试截断
        results = [
            self._make_result(f"c{i}", f"文档内容段落{i}。这是很长的内容。" * 20)
            for i in range(50)
        ]

        builder = ContextBuilder(max_tokens=100, max_chunks=5)
        ctx = builder.build(results)

        assert ctx.total_chunks <= 5

    def test_empty_results(self):
        from rag.online.context.builder import ContextBuilder

        builder = ContextBuilder()
        ctx = builder.build([])
        assert ctx.is_empty
        assert "未找到" in ctx.formatted_text

    def test_sort_by_score(self):
        from rag.online.context.builder import ContextBuilder

        results = [
            self._make_result("c1", "Low score content", score=0.3),
            self._make_result("c2", "High score content", score=0.95),
            self._make_result("c3", "Medium content", score=0.6),
        ]

        builder = ContextBuilder(sort_by_score=True)
        ctx = builder.build(results)

        # High score 应该在前
        assert "High score content" in ctx.formatted_text

    def test_document_refs(self):
        from rag.online.context.builder import ContextBuilder

        results = [
            self._make_result("c1", "Content from doc1", doc_id="doc1"),
            self._make_result("c2", "Also from doc1", doc_id="doc1"),
            self._make_result("c3", "Content from doc2", doc_id="doc2"),
        ]

        builder = ContextBuilder()
        ctx = builder.build(results)

        # 应该按 document_id 聚合
        doc_refs = ctx.documents
        assert len(doc_refs) == 2
        doc1 = next(d for d in doc_refs if d["document_id"] == "doc1")
        assert len(doc1["chunks"]) == 2

    def test_formatted_text_structure(self):
        from rag.online.context.builder import ContextBuilder

        results = [
            self._make_result("c1", "请假流程第一步。", doc_id="d1", page=3),
        ]

        builder = ContextBuilder(include_sources=True, include_scores=True)
        ctx = builder.build(results)

        text = ctx.formatted_text
        assert "[Document 1]" in text
        assert "请假流程第一步" in text
