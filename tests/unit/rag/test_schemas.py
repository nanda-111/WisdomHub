"""
测试 rag/schemas/ — Document, Chunk, SearchResult 数据模型

禁止: 加载模型 / 调用 API
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent.parent))

from rag.schemas.document import Document, PageContent
from rag.schemas.chunk import Chunk, SearchResult


class TestPageContent:
    """测试 PageContent"""

    def test_create(self):
        pc = PageContent(page_index=0, text="Hello", image_path="/tmp/img.png")
        assert pc.page_index == 0
        assert pc.text == "Hello"
        assert pc.image_path == "/tmp/img.png"

    def test_has_image(self):
        assert PageContent(page_index=0, image_path="/tmp/x.png").has_image() is True
        assert PageContent(page_index=0).has_image() is False

    def test_has_text(self):
        assert PageContent(page_index=0, text="x").has_text() is True
        assert PageContent(page_index=0, text="").has_text() is False
        assert PageContent(page_index=0, text="   ").has_text() is False


class TestDocument:
    """测试 Document"""

    def test_create_minimal(self):
        doc = Document(id="test_doc")
        assert doc.id == "test_doc"
        assert doc.page_count == 0
        assert doc.content == ""

    def test_create_with_pages(self):
        pages = [
            PageContent(page_index=0, text="Page 1"),
            PageContent(page_index=1, text="Page 2"),
            PageContent(page_index=2, text="Page 3"),
        ]
        doc = Document(id="doc", pages=pages)
        assert doc.page_count == 3

    def test_full_text_from_content(self):
        doc = Document(id="doc", content="full content")
        assert doc.full_text == "full content"

    def test_full_text_from_pages(self):
        pages = [PageContent(page_index=0, text="A"), PageContent(page_index=1, text="B")]
        doc = Document(id="doc", pages=pages)
        assert doc.full_text == "A\nB"

    def test_get_page(self):
        pages = [PageContent(page_index=0, text="zero"), PageContent(page_index=1, text="one")]
        doc = Document(id="doc", pages=pages)
        assert doc.get_page(0).text == "zero"
        assert doc.get_page(1).text == "one"
        assert doc.get_page(99) is None

    def test_get_page_texts(self):
        pages = [PageContent(page_index=0, text="A"), PageContent(page_index=1, text="B")]
        doc = Document(id="doc", pages=pages)
        assert doc.get_page_texts() == ["A", "B"]

    def test_get_page_image_paths(self):
        pages = [
            PageContent(page_index=0, image_path="/a.png"),
            PageContent(page_index=1, text="no image"),
            PageContent(page_index=2, image_path="/b.png"),
        ]
        doc = Document(id="doc", pages=pages)
        assert doc.get_page_image_paths() == ["/a.png", "/b.png"]

    def test_to_dict(self):
        doc = Document(id="doc", content="Hello", metadata={"author": "test"})
        d = doc.to_dict()
        assert d["id"] == "doc"
        assert "Hello" in d["content"]

    def test_metadata_persisted(self):
        doc = Document(id="doc", metadata={"title": "Test Doc", "author": "Alice"})
        assert doc.metadata["title"] == "Test Doc"

    def test_page_count_from_metadata(self):
        doc = Document(id="doc", metadata={"page_count": 42})
        assert doc.page_count == 42


class TestChunk:
    """测试 Chunk"""

    def test_create(self):
        c = Chunk(
            id="doc_0_chunk_0",
            document_id="doc_0",
            text="Hello World",
            page_index=0,
            char_start=0,
            char_end=11,
        )
        assert c.id == "doc_0_chunk_0"
        assert c.document_id == "doc_0"
        assert c.text_length == 11
        assert c.is_embedded is False

    def test_with_embedding(self):
        c = Chunk(id="c1", document_id="d1", text="test", embedding=[0.1, 0.2, 0.3])
        assert c.is_embedded is True

    def test_empty_embedding_not_embedded(self):
        c = Chunk(id="c1", document_id="d1", text="test", embedding=[])
        assert c.is_embedded is False

    def test_to_search_result(self):
        c = Chunk(id="c1", document_id="d1", text="result text", page_index=3)
        sr = c.to_search_result(score=0.85)
        assert isinstance(sr, SearchResult)
        assert sr.chunk_id == "c1"
        assert sr.score == 0.85
        assert sr.page_index == 3

    def test_repr(self):
        c = Chunk(id="c1", document_id="d1", text="short text")
        assert "c1" in repr(c)
        assert "d1" in repr(c)


class TestSearchResult:
    """测试 SearchResult"""

    def test_create(self):
        sr = SearchResult(
            chunk_id="c1",
            document_id="d1",
            text="match",
            score=0.95,
            page_index=2,
        )
        assert sr.score == 0.95
        assert sr.text == "match"

    def test_defaults(self):
        sr = SearchResult()
        assert sr.score == 0.0
        assert sr.page_index == 0
        assert sr.text == ""

    def test_with_image(self):
        sr = SearchResult(document_id="d1", image_path="/img/5.png", score=0.9)
        assert sr.image_path == "/img/5.png"


def run_tests():
    test_groups = [
        TestPageContent(),
        TestDocument(),
        TestChunk(),
        TestSearchResult(),
    ]

    all_tests = []
    for obj in test_groups:
        for name in dir(obj):
            if name.startswith("test_"):
                all_tests.append((f"{obj.__class__.__name__}.{name}", getattr(obj, name)))

    passed = 0
    for name, func in all_tests:
        try:
            func()
            print(f"  [OK] {name}")
            passed += 1
        except Exception as e:
            print(f"  [FAIL] {name}: {e}")

    print(f"\n  Total: {passed}/{len(all_tests)}")
    return passed == len(all_tests)


if __name__ == "__main__":
    ok = run_tests()
    exit(0 if ok else 1)
