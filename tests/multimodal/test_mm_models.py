"""
测试: Multimodal Models
"""

import sys
from pathlib import Path
_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_PROJECT_ROOT) not in sys.path: sys.path.insert(0, str(_PROJECT_ROOT))


class TestMultimodalDocument:
    def test_create(self):
        from rag.multimodal.models import MultimodalDocument, ModalType, BoundingBox, LayoutRegion

        doc = MultimodalDocument(
            id="test_page",
            modal_type=ModalType.PDF_PAGE,
            content="Sample text",
            text_content="Sample text",
            image_path="/tmp/page_0.png",
            page_number=0,
            layout=[
                LayoutRegion(
                    region_type="text",
                    bbox=BoundingBox(10, 20, 200, 50),
                    content="Hello",
                    confidence=0.95,
                ),
                LayoutRegion(
                    region_type="image",
                    bbox=BoundingBox(10, 80, 200, 150),
                ),
            ],
        )

        assert doc.modal_type == ModalType.PDF_PAGE
        assert doc.has_image
        assert doc.has_text
        assert doc.has_layout
        assert len(doc.layout) == 2

    def test_modal_types(self):
        from rag.multimodal.models import ModalType
        assert ModalType.TEXT.value == "text"
        assert ModalType.IMAGE.value == "image"
        assert ModalType.TABLE.value == "table"
        assert ModalType.PDF_PAGE.value == "pdf_page"

    def test_to_milvus_payload(self):
        from rag.multimodal.models import MultimodalDocument, ModalType

        doc = MultimodalDocument(
            id="mm_1",
            modal_type=ModalType.TEXT,
            content="Test content",
        )
        doc.metadata["document_id"] = "doc_1"

        payload = doc.to_milvus_payload()
        assert payload["id"] == "mm_1"
        assert payload["type"] == "text"
        assert payload["document_id"] == "doc_1"

    def test_bounding_box(self):
        from rag.multimodal.models import BoundingBox

        bb = BoundingBox(10, 20, 100, 50)
        d = bb.to_dict()
        assert d["x"] == 10
        assert d["y"] == 20
        assert d["width"] == 100
        assert d["height"] == 50

    def test_search_dict(self):
        from rag.multimodal.models import MultimodalDocument, ModalType

        doc = MultimodalDocument(
            id="mm_2",
            modal_type=ModalType.IMAGE,
            content="OCR text",
            image_path="/tmp/img.png",
            score=0.95,
        )
        d = doc.to_search_dict()
        assert d["type"] == "image"
        assert d["score"] == 0.95
