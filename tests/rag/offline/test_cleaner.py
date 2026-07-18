"""
测试: Text Cleaner
"""

import sys
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))


class TestTextCleaner:
    """TextCleaner 测试"""

    def _make_document(self, content: str):
        from rag.offline.models.document import Document, DocumentMetadata, SourceType

        return Document(
            id="clean_test",
            content=content,
            source_type=SourceType.TEXT,
            metadata=DocumentMetadata(source_type=SourceType.TEXT),
        )

    def test_remove_empty_lines(self):
        """测试删除空行"""
        from rag.offline.cleaner.text_cleaner import TextCleaner

        cleaner = TextCleaner(remove_empty_lines=True)
        text = "Line 1\n\n\nLine 2\n\nLine 3"
        result = cleaner.clean_text(text)

        assert "Line 1" in result
        assert "Line 2" in result
        assert "Line 3" in result
        # 不应该有连续空行
        assert "\n\n\n" not in result

    def test_normalize_whitespace(self):
        """测试空白字符规范化"""
        from rag.offline.cleaner.text_cleaner import TextCleaner

        cleaner = TextCleaner(normalize_whitespace=True)
        text = "Hello    world\t\ttest"
        result = cleaner.clean_text(text)

        # 多个空格应被压缩
        assert "    " not in result
        assert "\t" not in result

    def test_deduplicate_lines(self):
        """测试连续重复行去重"""
        from rag.offline.cleaner.text_cleaner import TextCleaner

        cleaner = TextCleaner(deduplicate_lines=True)
        text = "Unique line\nUnique line\nDifferent line"
        result = cleaner.clean_text(text)

        # "Unique line" 只出现一次
        lines = result.split("\n")
        unique_count = sum(1 for l in lines if "Unique line" in l)
        assert unique_count == 1

    def test_min_line_length(self):
        """测试最小行长度过滤"""
        from rag.offline.cleaner.text_cleaner import TextCleaner

        cleaner = TextCleaner(min_line_length=5)
        text = "ab\nThis is a valid line\ncd\nAnother valid line"
        result = cleaner.clean_text(text)

        assert "ab" not in result
        assert "cd" not in result
        assert "This is a valid line" in result
        assert "Another valid line" in result

    def test_clean_document(self):
        """测试清洗完整 Document"""
        from rag.offline.cleaner.text_cleaner import TextCleaner

        doc = self._make_document("\n\nClean me\n\n\nPlease\n\n")
        cleaner = TextCleaner()
        cleaned = cleaner.clean(doc)

        assert not cleaned.is_empty
        assert "Clean me" in cleaned.content
        assert "Please" in cleaned.content

    def test_garbled_text_detection(self):
        """测试乱码检测"""
        from rag.offline.cleaner.text_cleaner import TextCleaner

        cleaner = TextCleaner()

        # 正常文本
        assert not cleaner._is_garbled("This is normal text.")

        # 乱码文本 (高比例非可读字符)
        garbled = "\x00\x01\x02\x03\x04\x05\x06\x07"
        assert cleaner._is_garbled(garbled)

    def test_empty_input(self):
        """测试空输入"""
        from rag.offline.cleaner.text_cleaner import TextCleaner

        cleaner = TextCleaner()
        assert cleaner.clean_text("") == ""
        assert cleaner.clean_text("   ") == ""
