"""
测试: Multimodal Pipeline (PDF Visual / OCR / Embedding / Indexer / Retriever)
"""

import sys
from pathlib import Path
_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_PROJECT_ROOT) not in sys.path: sys.path.insert(0, str(_PROJECT_ROOT))


class TestPDFVisualLoader:
    def test_load_pdf(self):
        import tempfile
        try:
            import pymupdf
        except ImportError:
            import pytest; pytest.skip("pymupdf 未安装")

        # 创建测试 PDF
        pdf_path = None
        try:
            doc = pymupdf.open()
            page = doc.new_page()
            page.insert_text((50, 50), "Hello Multimodal Test", fontsize=12)
            page.insert_text((50, 100), "Line two content", fontsize=12)
            with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as tmp:
                pdf_path = tmp.name
            doc.save(pdf_path)
            doc.close()

            from rag.multimodal.loaders.pdf_visual_loader import PDFVisualLoader

            loader = PDFVisualLoader(output_dir="./tmp/visual_test", extract_layout=True)
            docs = loader.load(pdf_path, doc_id="test_doc")

            assert len(docs) >= 1
            assert docs[0].has_text
            assert docs[0].has_image
            assert "Hello Multimodal Test" in docs[0].content
            assert docs[0].page_number == 0
            assert docs[0].modal_type.value == "pdf_page"

        finally:
            if pdf_path:
                Path(pdf_path).unlink(missing_ok=True)


class TestOCRService:
    def test_tesseract_fallback(self):
        from rag.multimodal.ocr.base import OCRService

        ocr = OCRService(engine="tesseract")
        assert ocr.engine == "tesseract"

    def test_paddleocr_init(self):
        from rag.multimodal.ocr.base import OCRService

        ocr = OCRService(engine="paddleocr", lang="ch")
        assert ocr.engine == "paddleocr"

    def test_nonexistent_file(self):
        from rag.multimodal.ocr.base import OCRService

        ocr = OCRService()
        result = ocr.extract_text("/nonexistent/image.png")
        assert result["text"] == ""
        assert "error" in result

    def test_none_engine(self):
        from rag.multimodal.ocr.base import OCRService

        ocr = OCRService(engine="none")
        result = ocr.extract_text("/some/image.png")
        assert "note" in result


class TestImageEmbedding:
    def test_no_model(self):
        from rag.multimodal.embedding.image_embedding import ImageEmbeddingService

        service = ImageEmbeddingService(model_name="nonexistent/model")
        vec = service.encode_image("/nonexistent.png")
        assert len(vec) == service.dimension
        assert all(v == 0.0 for v in vec)

    def test_batch_empty(self):
        from rag.multimodal.embedding.image_embedding import ImageEmbeddingService

        service = ImageEmbeddingService()
        vecs = service.encode_image_batch([])
        assert vecs == []

    def test_default_dimension(self):
        from rag.multimodal.embedding.image_embedding import ImageEmbeddingService

        service = ImageEmbeddingService()
        assert service.dimension == 512


class TestMultimodalIndexer:
    def test_no_milvus(self):
        from rag.multimodal.indexer.multimodal_indexer import MultimodalIndexer
        from rag.multimodal.models import MultimodalDocument, ModalType

        docs = [
            MultimodalDocument(
                id="mm_1", modal_type=ModalType.TEXT,
                content="Test", text_content="Test",
            ),
        ]
        indexer = MultimodalIndexer()  # 无 Milvus
        count = indexer.insert(docs)
        assert count == 1  # 降级处理


class TestMultimodalRetriever:
    def test_mode_inference(self):
        from rag.online.retriever.multimodal import MultimodalRetriever

        r = MultimodalRetriever()
        assert r._infer_mode("请假流程", None) == "text"
        assert r._infer_mode("分析这张图片", None) == "hybrid"
        assert r._infer_mode("test", "img.png") == "hybrid"

    def test_no_retriever(self):
        from rag.online.retriever.multimodal import MultimodalRetriever

        r = MultimodalRetriever()
        results = r.search("test")
        assert results == []

    def test_is_ready(self):
        from rag.online.retriever.multimodal import MultimodalRetriever

        r = MultimodalRetriever()
        assert not r.is_ready()


class TestMultimodalVisionAgent:
    def test_no_providers(self):
        from agents.core.state import AgentState
        from agents.vision_agent.multimodal_vision import MultimodalVisionAgent

        state = AgentState(query="test", images=["/nonexistent.png"])
        agent = MultimodalVisionAgent()  # 无任何 provider
        state = agent.execute(state)
        # 有 images 就会创建 VisionResult (即使无 provider)
        assert state.vision_result is not None
        assert state.vision_result.confidence == 0.0

    def test_without_images(self):
        from agents.core.state import AgentState
        from agents.vision_agent.multimodal_vision import MultimodalVisionAgent

        state = AgentState(query="test")  # 无 images
        agent = MultimodalVisionAgent()
        state = agent.execute(state)
        assert state.vision_result is None
