"""
WisdomHub — Text Cleaner

文本清洗器。

处理:
- 删除空行
- 删除页眉页脚 (基于重复模式检测)
- 规范化空白字符
- 去除重复行
- 删除乱码行 (非可读字符比例过高)
- 保留: 标题/列表/章节关系

不处理:
- 分块 (Splitter 职责)
- OCR (Parser 职责)
"""

from __future__ import annotations

import re
import sys
from pathlib import Path
from typing import Any, List, Optional

_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from rag.offline.models.document import Document, Section
from utils.logger import get_logger

logger = get_logger(__name__)


class TextCleaner:
    """
    文本清洗器。

    按顺序执行以下清洗步骤:
    1. 删除空行
    2. 删除重复行
    3. 规范化空白字符
    4. 删除页眉页脚 (重复模式)
    5. 删除乱码行

    用法:
        cleaner = TextCleaner()
        doc = cleaner.clean(document)

        # 只清洗文本字符串
        text = cleaner.clean_text("some raw  text\n\n\nwith noise...")
    """

    # 页眉页脚常见模式
    HEADER_FOOTER_PATTERNS = [
        re.compile(r'^\s*\d+\s*$'),                    # 纯页码
        re.compile(r'^\s*第\s*\d+\s*页\s*$'),           # "第X页"
        re.compile(r'^\s*Page\s+\d+\s*$', re.I),        # "Page X"
        re.compile(r'^\s*\d+\s*/\s*\d+\s*$'),           # "1/10"
        re.compile(r'^[_\-\=]{3,}$'),                   # 分隔线
    ]

    # 乱码检测: 非可读字符比例阈值
    GARBLED_THRESHOLD = 0.5

    def __init__(
        self,
        remove_empty_lines: bool = True,
        remove_headers_footers: bool = True,
        remove_urls: bool = False,
        normalize_whitespace: bool = True,
        min_line_length: int = 3,
        deduplicate_lines: bool = True,
        config: Optional[Any] = None,
    ):
        """
        Args:
            remove_empty_lines:     删除空行
            remove_headers_footers: 删除页眉页脚
            remove_urls:            删除 URL
            normalize_whitespace:   规范化空白字符
            min_line_length:        最小保留行长度
            deduplicate_lines:      连续重复行去重
            config:                 额外配置
        """
        self.remove_empty_lines = remove_empty_lines
        self.remove_headers_footers = remove_headers_footers
        self.remove_urls = remove_urls
        self.normalize_whitespace = normalize_whitespace
        self.min_line_length = min_line_length
        self.deduplicate_lines = deduplicate_lines

    # ---- 公共接口 ----

    def clean(self, document: Document) -> Document:
        """
        清洗文档。

        Args:
            document: 待清洗的 Document

        Returns:
            清洗后的 Document
        """
        logger.info("TextCleaner: 清洗 %s (%d sections)", document.id, len(document.sections))

        # 清洗全文
        document.content = self.clean_text(document.content)

        # 清洗每个 Section
        for section in document.sections:
            section.text = self.clean_text(section.text)

        # 移除空 Section
        document.sections = [
            s for s in document.sections
            if s.text and len(s.text.strip()) >= self.min_line_length
        ]

        # 重新索引 Section
        for i, s in enumerate(document.sections):
            s.index = i

        cleaned_chars = sum(len(s.text) for s in document.sections)
        logger.info("TextCleaner: 完成 %s (%d sections, %d chars)", document.id, len(document.sections), cleaned_chars)

        return document

    def clean_text(self, text: str) -> str:
        """
        清洗纯文本。

        Args:
            text: 原始文本

        Returns:
            清洗后的文本
        """
        if not text or not text.strip():
            return ""

        lines = text.split("\n")

        # 逐行处理
        cleaned_lines: List[str] = []
        prev_line = ""

        for line in lines:
            # Step 1: 规范化空白
            if self.normalize_whitespace:
                line = self._normalize_whitespace(line)

            # Step 2: 跳过空行
            if self.remove_empty_lines and not line.strip():
                continue

            # Step 3: 跳过过短的行
            if len(line.strip()) < self.min_line_length and not self._is_heading(line):
                continue

            # Step 4: 跳过页眉页脚
            if self.remove_headers_footers and self._is_header_footer(line):
                continue

            # Step 5: 跳过乱码行
            if self._is_garbled(line):
                continue

            # Step 6: 连续重复行去重
            if self.deduplicate_lines and line.strip() == prev_line.strip():
                continue

            cleaned_lines.append(line)
            prev_line = line

        return "\n".join(cleaned_lines)

    # ---- 内部方法 ----

    @staticmethod
    def _normalize_whitespace(line: str) -> str:
        """规范化空白字符"""
        # 制表符转空格
        line = line.replace("\t", "    ")
        # 压缩连续空格 (保留缩进)
        line = re.sub(r' {2,}', ' ', line)
        # 去除行首尾空白
        return line.strip()

    def _is_header_footer(self, line: str) -> bool:
        """检测是否为页眉页脚"""
        stripped = line.strip()
        for pattern in self.HEADER_FOOTER_PATTERNS:
            if pattern.match(stripped):
                return True
        return False

    def _is_heading(self, line: str) -> bool:
        """检测是否为标题行 (标题可短)"""
        stripped = line.strip()
        # Markdown 标题
        if re.match(r'^#{1,6}\s+', stripped):
            return True
        # 全大写短行 (可能是英文标题)
        if len(stripped) < 60 and stripped.isupper() and len(stripped) > 2:
            return True
        return False

    def _is_garbled(self, line: str) -> bool:
        """
        检测乱码行。

        如果非可读字符比例 > GARBLED_THRESHOLD，判定为乱码。
        可读字符: 字母/数字/中文/标点/空白
        """
        if not line:
            return False

        # 可读字符集
        readable = len(re.findall(r'[\w一-鿿　-〿＀-￯\s\.,;:!?\-\(\)\[\]{}""''【】《》]', line))
        total = len(line)
        ratio = (total - readable) / total if total > 0 else 0

        return ratio > self.GARBLED_THRESHOLD
