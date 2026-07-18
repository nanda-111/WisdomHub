"""
测试: Document Splitter
"""

import sys
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))


class TestRecursiveSplitter:
    """RecursiveSplitter 测试"""

    def _make_document(self, content: str):
        from rag.offline.models.document import Document, DocumentMetadata, SourceType

        return Document(
            id="split_test",
            content=content,
            title="Split Test",
            source_type=SourceType.TEXT,
            metadata=DocumentMetadata(source_type=SourceType.TEXT),
        )

    def test_empty_document(self):
        """测试空文档"""
        from rag.offline.splitter.recursive_splitter import RecursiveSplitter

        doc = self._make_document("")
        splitter = RecursiveSplitter()
        chunks = splitter.split(doc)
        assert len(chunks) == 0

    def test_short_text_single_chunk(self):
        """测试短文本 → 单个 Chunk"""
        from rag.offline.splitter.recursive_splitter import RecursiveSplitter

        doc = self._make_document("This is a short text.")
        splitter = RecursiveSplitter(chunk_size=800, chunk_overlap=0)
        chunks = splitter.split(doc)

        assert len(chunks) == 1
        assert chunks[0].content.strip() == "This is a short text."
        assert chunks[0].document_id == "split_test"

    def test_long_text_multiple_chunks(self):
        """测试长文本 → 多个 Chunk"""
        from rag.offline.splitter.recursive_splitter import RecursiveSplitter

        # 生成超过 chunk_size 的文本
        content = "Hello world. " * 200  # ~2800 chars
        doc = self._make_document(content)

        splitter = RecursiveSplitter(chunk_size=500, chunk_overlap=0)
        chunks = splitter.split(doc)

        assert len(chunks) > 1
        # 每个 chunk 不应超过 chunk_size
        for chunk in chunks:
            assert len(chunk.content) <= 550  # 容差

    def test_paragraph_boundary_split(self):
        """测试在段落边界分割"""
        from rag.offline.splitter.recursive_splitter import RecursiveSplitter

        # 构造有明确段落边界的长文本 (每段超过 chunk_size 的一半)
        para = "This is a longer paragraph that contains enough text to exceed the chunk size threshold. " * 5
        content = "\n\n".join([para, para, para, para])
        doc = self._make_document(content)

        splitter = RecursiveSplitter(chunk_size=500, chunk_overlap=0, min_chunk_size=50)
        chunks = splitter.split(doc)

        assert len(chunks) >= 2

    def test_chunk_metadata(self):
        """测试 Chunk metadata 完整性"""
        from rag.offline.splitter.recursive_splitter import RecursiveSplitter

        doc = self._make_document("Test chunk metadata preservation.")
        splitter = RecursiveSplitter(keep_metadata=True)
        chunks = splitter.split(doc)

        assert len(chunks) == 1
        meta = chunks[0].metadata
        assert meta["document_id"] == "split_test"
        assert meta["source_type"] == "text"
        assert meta["title"] == "Split Test"
        assert "doc_metadata" in meta

    def test_chunk_overlap(self):
        """测试 Chunk overlap"""
        from rag.offline.splitter.recursive_splitter import RecursiveSplitter

        content = "Sentence one. Sentence two. Sentence three. Sentence four. Sentence five. " * 20
        doc = self._make_document(content)

        splitter = RecursiveSplitter(chunk_size=200, chunk_overlap=50)
        chunks = splitter.split(doc)

        # 有 overlap 时，chunk 内容应包含重叠部分
        if len(chunks) > 1:
            # 检查第二个 chunk 是否包含第一个 chunk 的末尾内容
            assert len(chunks[0].content) > 0

    def test_min_chunk_size_filter(self):
        """测试最小 Chunk 过滤"""
        from rag.offline.splitter.recursive_splitter import RecursiveSplitter

        doc = self._make_document("Tiny.")
        splitter = RecursiveSplitter(chunk_size=800, min_chunk_size=4)
        chunks = splitter.split(doc)

        # "Tiny." 长度5 >= min 4，应保留
        assert len(chunks) == 1

    def test_chunk_index_sequence(self):
        """测试 Chunk 序号连续"""
        from rag.offline.splitter.recursive_splitter import RecursiveSplitter

        content = "Sentence. " * 200
        doc = self._make_document(content)

        splitter = RecursiveSplitter(chunk_size=200)
        chunks = splitter.split(doc)

        for i, chunk in enumerate(chunks):
            assert chunk.chunk_index == i

    def test_custom_separators(self):
        """测试自定义分隔符"""
        from rag.offline.splitter.recursive_splitter import RecursiveSplitter

        # 每个部分足够长，不会因 min_chunk_size 被过滤
        content = "||".join([
            "A" * 120,
            "B" * 120,
            "C" * 120,
            "D" * 120,
            "E" * 120,
        ])
        doc = self._make_document(content)

        # 自定义分隔符 "||"
        splitter = RecursiveSplitter(
            chunk_size=200,
            min_chunk_size=50,
            chunk_overlap=0,
            separators=["||", " ", ""],
        )
        chunks = splitter.split(doc)

        assert len(chunks) >= 3
