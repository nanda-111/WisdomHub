"""
测试: Document Loaders
"""

import sys
import tempfile
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))


class TestBaseLoader:
    """BaseLoader 测试"""

    def test_abstract_interface(self):
        """测试 BaseLoader 不可直接实例化"""
        import pytest
        from rag.offline.loaders.base import BaseLoader

        with pytest.raises(TypeError):
            BaseLoader()  # ABC 不能直接实例化

    def test_validate_method(self):
        """测试 validate 逻辑"""
        from rag.offline.loaders.pdf_loader import PDFLoader

        loader = PDFLoader()
        assert not loader.validate("nonexistent.pdf")
        assert not loader.validate("/tmp/not_real.pdf")


class TestPDFLoader:
    """PDF Loader 测试"""

    def test_supported_formats(self):
        """测试支持的格式"""
        from rag.offline.loaders.pdf_loader import PDFLoader

        loader = PDFLoader()
        formats = loader.supported_formats()
        assert ".pdf" in formats
        assert ".PDF" in formats

    def test_load_creates_document(self):
        """测试加载 PDF 创建正确 Document 结构"""
        from rag.offline.models.document import SourceType

        # 创建一个最简单的单页 PDF 用于测试
        try:
            import pymupdf
        except ImportError:
            import pytest
            pytest.skip("pymupdf 未安装")

        with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as tmp:
            pdf_path = tmp.name

        try:
            # 创建测试 PDF
            doc = pymupdf.open()
            page = doc.new_page()
            page.insert_text((50, 50), "Hello WisdomHub Test", fontsize=12)
            doc.save(pdf_path)
            doc.close()

            # 加载
            from rag.offline.loaders.pdf_loader import PDFLoader

            loader = PDFLoader(keep_images=False)
            document = loader.load(pdf_path, doc_id="test_pdf")

            assert document.id == "test_pdf"
            assert document.source_type == SourceType.PDF
            assert document.content_length > 0
            assert "Hello WisdomHub Test" in document.content
            assert len(document.sections) > 0
            assert document.metadata.page_count > 0
            assert document.metadata.source_type == SourceType.PDF

        finally:
            Path(pdf_path).unlink(missing_ok=True)

    def test_load_nonexistent_file(self):
        """测试加载不存在的文件"""
        import pytest
        from rag.offline.loaders.pdf_loader import PDFLoader

        loader = PDFLoader()
        with pytest.raises(FileNotFoundError):
            loader.load("/nonexistent/path/file.pdf")


class TestImageLoader:
    """Image Loader 测试"""

    def test_supported_formats(self):
        """测试支持的格式"""
        from rag.offline.loaders.image_loader import ImageLoader

        loader = ImageLoader()
        formats = loader.supported_formats()
        assert ".png" in formats
        assert ".jpg" in formats

    def test_load_nonexistent(self):
        """测试加载不存在的图片"""
        import pytest
        from rag.offline.loaders.image_loader import ImageLoader

        loader = ImageLoader()
        with pytest.raises(FileNotFoundError):
            loader.load("/nonexistent/image.png")

    def test_invalid_format(self):
        """测试不支持的格式"""
        import pytest
        import tempfile
        from rag.offline.loaders.image_loader import ImageLoader

        loader = ImageLoader()
        # 创建一个存在的文件但扩展名不支持
        with tempfile.NamedTemporaryFile(suffix=".xyz", delete=False) as tmp:
            tmp.write(b"fake content")
            tmp_path = tmp.name
        try:
            with pytest.raises(ValueError):
                loader.load(tmp_path)
        finally:
            Path(tmp_path).unlink(missing_ok=True)


class TestWordAndExcelLoader:
    """Word/Excel Loader 接口测试 (不需要实际文件)"""

    def test_word_supported_formats(self):
        from rag.offline.loaders.word_loader import WordLoader
        loader = WordLoader()
        assert ".docx" in loader.supported_formats()

    def test_excel_supported_formats(self):
        from rag.offline.loaders.excel_loader import ExcelLoader
        loader = ExcelLoader()
        assert ".xlsx" in loader.supported_formats()
        assert ".xls" in loader.supported_formats()

    def test_word_file_not_found(self):
        import pytest
        from rag.offline.loaders.word_loader import WordLoader
        loader = WordLoader()
        with pytest.raises(FileNotFoundError):
            loader.load("/nonexistent.docx")

    def test_excel_file_not_found(self):
        import pytest
        from rag.offline.loaders.excel_loader import ExcelLoader
        loader = ExcelLoader()
        with pytest.raises(FileNotFoundError):
            loader.load("/nonexistent.xlsx")
