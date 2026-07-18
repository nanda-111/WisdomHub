"""
测试: 统一 Document / Chunk 数据模型
"""

import sys
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))


class TestDocumentModel:
    """Document 模型测试"""

    def test_create_document(self):
        """测试创建 Document"""
        from rag.offline.models.document import Document, DocumentMetadata, SourceType

        doc = Document(
            id="test_doc_001",
            content="Hello World",
            title="Test Document",
            source="/path/to/test.pdf",
            source_type=SourceType.PDF,
            metadata=DocumentMetadata(
                title="Test Document",
                source_type=SourceType.PDF,
                source_path="/path/to/test.pdf",
                page_count=10,
            ),
        )

        assert doc.id == "test_doc_001"
        assert doc.content == "Hello World"
        assert doc.title == "Test Document"
        assert doc.source_type == SourceType.PDF
        assert doc.content_length == 11
        assert not doc.is_empty
        assert doc.page_count == 10

    def test_empty_document(self):
        """测试空文档"""
        from rag.offline.models.document import Document, SourceType

        doc = Document(
            id="empty",
            content="   ",
            source_type=SourceType.TEXT,
        )

        assert doc.is_empty
        assert doc.content_length == 3

    def test_auto_id(self):
        """测试自动生成 ID"""
        from rag.offline.models.document import Document

        doc1 = Document()
        doc2 = Document()

        assert doc1.id != doc2.id
        assert doc1.id.startswith("doc_")

    def test_document_to_dict(self):
        """测试导出字典"""
        from rag.offline.models.document import Document, DocumentMetadata, SourceType

        doc = Document(
            id="dict_test",
            content="Test content",
            title="Dict Test",
            source_type=SourceType.TEXT,
            metadata=DocumentMetadata(source_type=SourceType.TEXT),
        )

        d = doc.to_dict()
        assert d["id"] == "dict_test"
        assert d["title"] == "Dict Test"
        assert d["source_type"] == "text"
        assert d["content_length"] == 12

    def test_section_model(self):
        """测试 Section 模型"""
        from rag.offline.models.document import Section

        section = Section(
            index=0,
            text="Page content",
            title="Introduction",
            image_path="/tmp/page_0.png",
            metadata={"page_number": 1},
        )

        assert section.index == 0
        assert section.text == "Page content"
        assert section.has_text()
        assert section.has_image()
        assert section.metadata["page_number"] == 1


class TestChunkModel:
    """Chunk 模型测试"""

    def test_create_chunk(self):
        """测试创建 Chunk"""
        from rag.offline.models.document import Chunk

        chunk = Chunk(
            document_id="doc_001",
            content="This is a chunk of text.",
            chunk_index=0,
            start_char=0,
            end_char=24,
        )

        assert chunk.document_id == "doc_001"
        assert chunk.content == "This is a chunk of text."
        assert chunk.chunk_index == 0
        assert chunk.content_length == 24
        assert not chunk.is_embedded
        assert chunk.embedding_dim is None

    def test_chunk_with_embedding(self):
        """测试带 embedding 的 Chunk"""
        from rag.offline.models.document import Chunk

        emb = [0.1, 0.2, 0.3]
        chunk = Chunk(
            document_id="doc_002",
            content="Embedded chunk",
            embedding=emb,
        )

        assert chunk.is_embedded
        assert chunk.embedding_dim == 3
        assert chunk.embedding == emb

    def test_chunk_metadata(self):
        """测试 Chunk metadata"""
        from rag.offline.models.document import Chunk

        chunk = Chunk(
            document_id="doc_003",
            content="Chunk with metadata",
            metadata={
                "page": 3,
                "section": "Results",
                "source_type": "pdf",
            },
        )

        assert chunk.metadata["page"] == 3
        assert chunk.metadata["section"] == "Results"

    def test_chunk_to_dict(self):
        """测试导出字典"""
        from rag.offline.models.document import Chunk

        chunk = Chunk(
            document_id="doc_004",
            content="A" * 300,
            embedding=[0.1, 0.2],
        )

        d = chunk.to_dict()
        assert d["document_id"] == "doc_004"
        assert d["content_length"] == 300
        assert d["is_embedded"] is True
        assert len(d["content"]) < 300  # 截断

        d_full = chunk.to_dict(include_embedding=True)
        assert d_full["embedding_dim"] == 2
        assert d_full["embedding_preview"] == [0.1, 0.2]


class TestSourceTypeEnum:
    """SourceType 枚举测试"""

    def test_source_types(self):
        from rag.offline.models.document import SourceType

        assert SourceType.PDF.value == "pdf"
        assert SourceType.WORD.value == "word"
        assert SourceType.EXCEL.value == "excel"
        assert SourceType.IMAGE.value == "image"
        assert SourceType.WEB.value == "web"
        assert SourceType.TEXT.value == "text"
        assert SourceType.MARKDOWN.value == "markdown"


class TestBackwardCompatibility:
    """向后兼容性测试 — 确保旧 import 路径仍可用"""

    def test_legacy_imports(self):
        """测试旧 rag.schemas 仍可导入"""
        from rag.schemas.document import Document, PageContent
        from rag.schemas.chunk import Chunk, SearchResult

        # 能创建实例即可
        doc = Document(id="legacy", content="test")
        assert doc.id == "legacy"

        pc = PageContent(page_index=0, text="test")
        assert pc.page_index == 0

        chunk = Chunk(id="legacy_chunk", document_id="legacy", text="test")
        assert chunk.id == "legacy_chunk"
