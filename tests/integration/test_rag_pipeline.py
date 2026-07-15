"""
Integration: RAG Pipeline (Parser → Splitter → Document → Chunk)
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from rag.schemas.document import Document, PageContent
from rag.schemas.chunk import Chunk, SearchResult
from rag.splitter.document_splitter import DocumentSplitter
from rag.interfaces.base_retriever import BaseRetriever


class MockRetriever(BaseRetriever):
    def search(self, query, top_k=10, **kwargs):
        return [SearchResult(document_id="d1", text=f"Match: {query}", score=0.9, page_index=0)]
    def add_documents(self, documents, **kwargs):
        return len(documents)


class TestRAGPipeline:
    def test_parse_to_search(self):
        # 1. Build Document
        pages = [PageContent(page_index=i, text=f"Page {i} content here.") for i in range(5)]
        doc = Document(id="test_doc", pages=pages, source="test.pdf")
        assert doc.page_count == 5

        # 2. Split
        splitter = DocumentSplitter(strategy="page")
        chunks = splitter.split(doc)
        assert len(chunks) == 5
        assert all(isinstance(c, Chunk) for c in chunks)

        # 3. Index + Search
        retriever = MockRetriever()
        retriever.add_documents([doc])
        results = retriever.search("content", top_k=3)
        assert len(results) == 1
        assert results[0].score == 0.9

    def test_fixed_size_split(self):
        doc = Document(id="d2", content="A" * 2000 + "B" * 2000, source="large.txt")
        splitter = DocumentSplitter(strategy="fixed_size", chunk_size=500, chunk_overlap=50)
        chunks = splitter.split(doc)
        assert len(chunks) >= 4

    def test_media_document_integration(self):
        from multimodal.schemas.media import MediaDocument, ImageContent
        md = MediaDocument(id="md1", texts=["T1", "T2", "T3"])
        assert md.page_count == 3
        assert "T1" in md.full_text
        pg = md.get_page(0)
        assert pg["text"] == "T1"


def run():
    t = TestRAGPipeline()
    tests = [("parse_to_search", t.test_parse_to_search), ("fixed_size_split", t.test_fixed_size_split), ("media_integration", t.test_media_document_integration)]
    passed = 0
    for name, fn in tests:
        try: fn(); print(f"  [OK] {name}"); passed += 1
        except Exception as e: print(f"  [FAIL] {name}: {e}")
    print(f"  Total: {passed}/{len(tests)}")
    return passed == len(tests)


if __name__ == "__main__":
    exit(0 if run() else 1)
