"""
测试 multimodal/schemas/media.py — ImageContent / OCRResult / MediaDocument

禁止: 加载模型 / 调用 API
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent.parent))

from multimodal.schemas.media import ImageContent, OCRResult, MediaDocument


class TestImageContent:
    def test_create_basic(self):
        ic = ImageContent(id="img_1", path="/tmp/test.png", format="png", width=800, height=600, size_bytes=102400)
        assert ic.id == "img_1"
        assert ic.width == 800
        assert ic.height == 600

    def test_size_mb(self):
        ic = ImageContent(id="x", path="x.png", size_bytes=2097152)
        assert ic.size_mb == 2.0

    def test_resolution(self):
        ic = ImageContent(id="x", path="x.png", width=1920, height=1080)
        assert ic.resolution == "1920x1080"

    def test_to_dict(self):
        ic = ImageContent(id="x", path="x.png", format="png", width=100, height=200, size_bytes=5000)
        d = ic.to_dict()
        assert d["id"] == "x"
        assert "100x200" in d["resolution"]

    def test_metadata(self):
        ic = ImageContent(id="x", path="x.png", metadata={"dpi": 144, "mode": "RGB"})
        assert ic.metadata["dpi"] == 144


class TestOCRResult:
    def test_create_basic(self):
        r = OCRResult(text="Hello World", confidence=0.95, language="en")
        assert r.text == "Hello World"
        assert r.confidence == 0.95

    def test_has_text(self):
        assert OCRResult(text="Hello").has_text is True
        assert OCRResult(text="").has_text is False
        assert OCRResult(text="   ").has_text is False

    def test_word_count(self):
        r = OCRResult(text="a b c", words=[("a", 0.9), ("b", 0.8), ("c", 0.7)])
        assert r.word_count == 3

    def test_with_boxes(self):
        boxes = [(10, 20, 100, 30), (10, 60, 100, 30)]
        r = OCRResult(text="two lines", boxes=boxes)
        assert len(r.boxes) == 2

    def test_to_dict(self):
        r = OCRResult(text="short", confidence=0.5)
        d = r.to_dict()
        assert d["text"] == "short"
        assert d["confidence"] == 0.5


class TestMediaDocument:
    def test_create_empty(self):
        doc = MediaDocument(id="doc_1")
        assert doc.id == "doc_1"
        assert doc.page_count == 0

    def test_with_images(self):
        images = [
            ImageContent(id="p0", path="0.png", width=100, height=200),
            ImageContent(id="p1", path="1.png", width=100, height=200),
        ]
        doc = MediaDocument(id="d1", images=images, texts=["Page 1", "Page 2"])
        assert doc.page_count == 2

    def test_full_text(self):
        doc = MediaDocument(id="d1", texts=["AAA", "BBB", "CCC"])
        assert doc.full_text == "AAA\nBBB\nCCC"

    def test_get_page(self):
        images = [ImageContent(id="p0", path="0.png", width=100, height=200)]
        doc = MediaDocument(id="d1", images=images, texts=["Page text"])
        page = doc.get_page(0)
        assert page["page_index"] == 0
        assert page["text"] == "Page text"
        assert page["image"].id == "p0"

    def test_to_dict(self):
        doc = MediaDocument(id="d1", texts=["A"], metadata={"title": "Test"})
        d = doc.to_dict()
        assert d["id"] == "d1"
        assert d["page_count"] == 1


def run_tests():
    groups = [TestImageContent(), TestOCRResult(), TestMediaDocument()]
    all_tests = []
    for obj in groups:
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
