"""
测试 multimodal/processors/ + vision/ — Image / Document / OCR / Vision Processors

禁止: 加载真实模型 / 调用真实 API
策略: Mock Provider / 小测试图片
"""

import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent.parent))

from multimodal.interfaces.base_processor import BaseProcessor
from multimodal.schemas.media import ImageContent, OCRResult, MediaDocument
from multimodal.processors.image_processor import ImageProcessor
from multimodal.processors.document_processor import DocumentProcessor
from multimodal.processors.ocr_processor import OCRProcessor, BaseOCRProcessor
from multimodal.vision.vision_processor import VisionProcessor, VisionResult


# ============================================================
# Helper: Create a minimal test image
# ============================================================

def _create_test_png() -> str:
    """创建 1x1 测试 PNG 文件"""
    from PIL import Image
    tmp = tempfile.NamedTemporaryFile(suffix=".png", delete=False)
    img = Image.new("RGB", (100, 50), color="red")
    img.save(tmp.name)
    tmp.close()
    return tmp.name


# ============================================================
# Tests: ImageProcessor
# ============================================================

class TestImageProcessor:
    def test_is_base_processor(self):
        assert issubclass(ImageProcessor, BaseProcessor)

    def test_process_png_file(self):
        path = _create_test_png()
        try:
            p = ImageProcessor()
            result = p.process(path)
            assert isinstance(result, ImageContent)
            assert result.format == "png"
            assert result.width == 100
            assert result.height == 50
            assert result.size_bytes > 0  # 小文件也应有正文件大小
        finally:
            Path(path).unlink(missing_ok=True)

    def test_process_pil_image(self):
        from PIL import Image
        img = Image.new("RGB", (200, 100), color="blue")
        p = ImageProcessor()
        result = p.process(img)
        assert result.width == 200
        assert result.height == 100

    def test_validate_supported(self):
        p = ImageProcessor()
        path = _create_test_png()
        try:
            assert p.validate(path) is True
        finally:
            Path(path).unlink(missing_ok=True)

    def test_validate_unsupported(self):
        p = ImageProcessor()
        assert p.validate("/tmp/nonexistent.xyz") is False

    def test_validate_nonexistent_file(self):
        p = ImageProcessor()
        assert p.validate("/tmp/nonexistent_12345.png") is False

    def test_process_file_not_found(self):
        p = ImageProcessor()
        try:
            p.process("/tmp/nonexistent_98765.png")
            assert False
        except FileNotFoundError:
            pass


# ============================================================
# Tests: OCRProcessor
# ============================================================

class TestOCRProcessor:
    def test_is_base_processor(self):
        assert issubclass(OCRProcessor, BaseProcessor)

    def test_process_returns_ocr_result(self):
        path = _create_test_png()
        try:
            p = OCRProcessor()
            result = p.process(path)
            assert isinstance(result, OCRResult)
            # 无 tesseract 时返回空
            assert isinstance(result.text, str)
        finally:
            Path(path).unlink(missing_ok=True)

    def test_base_ocr_processor_subclass(self):
        assert issubclass(OCRProcessor, BaseOCRProcessor)

    def test_validate(self):
        p = OCRProcessor()
        path = _create_test_png()
        try:
            assert p.validate(path) is True
        finally:
            Path(path).unlink(missing_ok=True)


# ============================================================
# Tests: DocumentProcessor
# ============================================================

class TestDocumentProcessor:
    def test_is_base_processor(self):
        assert issubclass(DocumentProcessor, BaseProcessor)

    def test_validate_pdf(self):
        p = DocumentProcessor()
        assert p.validate("/tmp/test.pdf") is False  # 文件不存在
        assert p.validate("/tmp/test.docx") is False  # 不支持

    def test_validate_image(self):
        p = DocumentProcessor()
        assert p.validate("/tmp/test.png") is False  # 不存在
        assert p.validate("/tmp/test.jpg") is False


# ============================================================
# Tests: VisionProcessor
# ============================================================

class MockVisionProvider:
    """Mock Vision Provider（不调用真实 API）"""

    def __init__(self):
        self.model_name = "MockVision"

    def generate_with_image(self, messages, images, **kwargs):
        from models.interfaces.model_response import ModelResponse
        return ModelResponse(
            content=f"Vision analysis of {len(images)} image(s)",
            model_name="MockVision",
        )


class TestVisionProcessor:
    def test_requires_provider(self):
        """无 Provider 时抛出 RuntimeError"""
        vp = VisionProcessor()
        try:
            vp.process("/tmp/test.png")
            assert False
        except RuntimeError:
            pass

    def test_process_with_mock(self):
        path = _create_test_png()
        try:
            vp = VisionProcessor(vision_provider=MockVisionProvider())
            result = vp.process(path, question="What is this?")
            assert isinstance(result, VisionResult)
            assert "1 image" in result.description
        finally:
            Path(path).unlink(missing_ok=True)

    def test_validate_without_provider(self):
        vp = VisionProcessor()
        assert vp.validate("test") is False

    def test_validate_with_provider(self):
        vp = VisionProcessor(vision_provider=MockVisionProvider())
        assert vp.validate("test") is True


# ============================================================
# Tests: BaseProcessor
# ============================================================

class TestBaseProcessor:
    def test_cannot_instantiate_abstract(self):
        try:
            BaseProcessor()
            assert False
        except TypeError:
            pass

    def test_concrete_has_name(self):
        p = ImageProcessor()
        assert p.name == "ImageProcessor"

    def test_cleanup_default_noop(self):
        p = ImageProcessor()
        p.cleanup()  # no exception


def run_tests():
    groups = [
        TestBaseProcessor(),
        TestImageProcessor(),
        TestOCRProcessor(),
        TestDocumentProcessor(),
        TestVisionProcessor(),
    ]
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
            import traceback
            traceback.print_exc()

    print(f"\n  Total: {passed}/{len(all_tests)}")
    return passed == len(all_tests)


if __name__ == "__main__":
    ok = run_tests()
    exit(0 if ok else 1)
