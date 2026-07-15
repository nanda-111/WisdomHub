"""
测试 rag/interfaces/ — BaseRetriever 抽象接口

禁止: 加载模型 / 调用 API
策略: Mock Retriever 验证接口契约
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent.parent))

from rag.interfaces.base_retriever import BaseRetriever
from rag.schemas.document import Document, PageContent
from rag.schemas.chunk import SearchResult


# ============================================================
# Mock Retriever
# ============================================================

class MockRetriever(BaseRetriever):
    """完整实现 BaseRetriever 的 Mock（含 search/add_documents/delete）"""

    def __init__(self, config=None):
        super().__init__(config)
        self._index: dict[str, list] = {}  # doc_id → chunks/embeddings
        self._documents: dict[str, Document] = {}

    def search(self, query, top_k=10, **kwargs):
        results = []
        for doc_id, chunks in self._index.items():
            for chunk in chunks:
                if query.lower() in chunk.get("text", "").lower():
                    results.append(
                        SearchResult(
                            chunk_id=chunk["id"],
                            document_id=doc_id,
                            text=chunk["text"],
                            score=0.8,
                        )
                    )
        return sorted(results, key=lambda r: r.score, reverse=True)[:top_k]

    def add_documents(self, documents, **kwargs):
        for doc in documents:
            self._documents[doc.id] = doc
            self._index[doc.id] = [
                {"id": f"{doc.id}_chunk_{i}", "text": page.text}
                for i, page in enumerate(doc.pages)
                if page.text.strip()
            ]
        return len(documents)

    def delete(self, document_ids, **kwargs):
        removed = 0
        for did in document_ids:
            if did in self._index:
                del self._index[did]
                removed += 1
        return removed

    def is_ready(self):
        return True


class MinimalRetriever(BaseRetriever):
    """最小实现：仅 search（add/delete 抛 NotImplementedError）"""

    def search(self, query, top_k=10, **kwargs):
        return [SearchResult(text=f"Result for: {query}", score=1.0)]

    def add_documents(self, documents, **kwargs):
        raise NotImplementedError("MinimalRetriever 不支持索引")


# ============================================================
# 测试
# ============================================================

class TestRetrieverInterface:
    """测试 BaseRetriever 接口契约"""

    def test_cannot_instantiate_abstract(self):
        try:
            BaseRetriever()
            assert False, "应抛出 TypeError"
        except TypeError:
            pass

    def test_mock_instantiable(self):
        r = MockRetriever()
        assert isinstance(r, BaseRetriever)
        assert r.name == "MockRetriever"

    def test_add_and_search(self):
        r = MockRetriever()
        doc = Document(
            id="doc1",
            pages=[PageContent(page_index=0, text="Python is great")]
        )
        count = r.add_documents([doc])
        assert count == 1

        results = r.search("python", top_k=5)
        assert len(results) == 1
        assert results[0].document_id == "doc1"

    def test_search_no_match(self):
        r = MockRetriever()
        r.add_documents([
            Document(id="d1", pages=[PageContent(page_index=0, text="AAA")])
        ])
        results = r.search("ZZZ", top_k=5)
        assert results == []

    def test_delete(self):
        r = MockRetriever()
        r.add_documents([
            Document(id="d1", pages=[PageContent(page_index=0, text="X")])
        ])
        removed = r.delete(["d1"])
        assert removed == 1
        assert r.search("X") == []

    def test_default_delete_not_implemented(self):
        class NoDeleteRetriever(BaseRetriever):
            def search(self, query, top_k=10, **kwargs):
                return []
            def add_documents(self, documents, **kwargs):
                return 0
        r = NoDeleteRetriever()
        try:
            r.delete(["x"])
            assert False
        except NotImplementedError:
            pass

    def test_minimal_retriever(self):
        r = MinimalRetriever()
        results = r.search("hello")
        assert len(results) == 1
        assert "hello" in results[0].text

    def test_minimal_add_raises(self):
        r = MinimalRetriever()
        try:
            r.add_documents([Document(id="x")])
            assert False
        except NotImplementedError:
            pass

    def test_is_ready_default(self):
        class DefaultRetriever(BaseRetriever):
            def search(self, q, top_k=10, **kw):
                return []
            def add_documents(self, docs, **kw):
                return 0
        assert DefaultRetriever().is_ready() is True

    def test_cleanup_default_noop(self):
        r = MockRetriever()
        r.cleanup()  # no exception


def run_tests():
    tester = TestRetrieverInterface()
    tests = [
        ("抽象类不可直接实例化", tester.test_cannot_instantiate_abstract),
        ("Mock 可实例化", tester.test_mock_instantiable),
        ("添加文档并搜索", tester.test_add_and_search),
        ("搜索无匹配", tester.test_search_no_match),
        ("删除文档", tester.test_delete),
        ("默认 delete 抛异常", tester.test_default_delete_not_implemented),
        ("最小实现搜索", tester.test_minimal_retriever),
        ("最小实现添加抛异常", tester.test_minimal_add_raises),
        ("is_ready 默认 True", tester.test_is_ready_default),
        ("cleanup 默认无操作", tester.test_cleanup_default_noop),
    ]

    passed = 0
    for name, func in tests:
        try:
            func()
            print(f"  [OK] {name}")
            passed += 1
        except Exception as e:
            print(f"  [FAIL] {name}: {e}")

    print(f"\n  Total: {passed}/{len(tests)}")
    return passed == len(tests)


if __name__ == "__main__":
    ok = run_tests()
    exit(0 if ok else 1)
