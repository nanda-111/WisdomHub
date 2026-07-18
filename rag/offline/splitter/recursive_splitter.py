"""
WisdomHub — Recursive Character Splitter

递归字符分割器。

算法:
    按优先级从高到低尝试分隔符列表:
    1. "\\n\\n" (段落)
    2. "\\n"   (换行)
    3. "。"    (中文句号)
    4. "."     (英文句号)
    5. " "     (空格)

    对每个分隔符:
        - 如果段落长度 <= chunk_size: 直接作为一个 chunk
        - 如果段落长度 > chunk_size: 使用下一个分隔符继续分割

与旧 DocumentSplitter 的区别:
- 旧: page / fixed_size / sentence 三种策略分离
- 新: recursive 策略自动选择最佳断点
- 新: 保留更丰富的 metadata
- 新: chunk_overlap 在边界处实现重叠

迁移自: rag/splitter/document_splitter.py
"""

from __future__ import annotations

import re
import sys
from pathlib import Path
from typing import Any, List, Optional

_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from rag.offline.splitter.base import BaseSplitter
from rag.offline.models.document import Document, Chunk
from utils.logger import get_logger

logger = get_logger(__name__)


class RecursiveSplitter(BaseSplitter):
    """
    递归字符分割器。

    特性:
    - 优先在段落/句子边界分割 (保留语义完整性)
    - 支持 chunk_overlap (上下文连续性)
    - 保留丰富的 metadata (文档/页码/章节/来源)

    用法:
        splitter = RecursiveSplitter(chunk_size=800, chunk_overlap=100)
        chunks = splitter.split(document)

        for chunk in chunks:
            print(f"Chunk {chunk.chunk_index}: {chunk.content[:50]}...")
            print(f"  Metadata: {chunk.metadata}")
    """

    # 默认分隔符 (优先级从高到低)
    DEFAULT_SEPARATORS = [
        "\n\n",    # 段落
        "\n",      # 换行
        "。",      # 中文句号
        ".",       # 英文句号 (注意: 特殊处理，不分割数字)
        "！",      # 中文感叹号
        "？",      # 中文问号
        "!",       # 英文感叹号
        "?",       # 英文问号
        "；",      # 中文分号
        ";",       # 英文分号
        "，",      # 中文逗号
        ",",       # 英文逗号
        " ",       # 空格
        "",        # 字符级分割 (最终回退)
    ]

    def __init__(
        self,
        chunk_size: int = 800,
        chunk_overlap: int = 100,
        min_chunk_size: int = 100,
        separators: Optional[List[str]] = None,
        keep_metadata: bool = True,
        config: Optional[Any] = None,
    ):
        """
        Args:
            chunk_size:     chunk 目标大小 (字符数)
            chunk_overlap:  chunk 间重叠大小 (字符数)
            min_chunk_size: 最小 chunk 大小 (小于此值合并到前一个 chunk)
            separators:     自定义分隔符列表 (None=使用默认)
            keep_metadata:  是否在 chunk 中保留文档元数据
            config:         额外配置
        """
        super().__init__(config)
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.min_chunk_size = min_chunk_size
        self.separators = separators or self.DEFAULT_SEPARATORS
        self.keep_metadata = keep_metadata

    # ---- 核心接口 ----

    def split(self, document: Document, **kwargs) -> List[Chunk]:
        """
        将文档分割为 Chunk 列表。

        Args:
            document: 待分割的 Document
            **kwargs:
                chunk_size:    覆盖分块大小
                chunk_overlap: 覆盖重叠大小
                start_index:   起始 chunk 序号 (用于批量处理)

        Returns:
            Chunk 列表
        """
        chunk_size = kwargs.get("chunk_size", self.chunk_size)
        chunk_overlap = kwargs.get("chunk_overlap", self.chunk_overlap)
        start_index = kwargs.get("start_index", 0)

        text = document.content
        if not text or not text.strip():
            logger.warning("RecursiveSplitter: 文档 %s 无文本内容", document.id)
            return []

        logger.info(
            "RecursiveSplitter: 分割 %s (size=%d, overlap=%d, len=%d)",
            document.id, chunk_size, chunk_overlap, len(text),
        )

        # 递归分割
        splits = self._split_text(text, self.separators, chunk_size)

        # 构建 Chunk 列表
        chunks: List[Chunk] = []
        char_pos = 0

        for i, split_text in enumerate(splits):
            if not split_text.strip():
                char_pos += len(split_text)
                continue

            # 过小的 chunk 合并到前一个
            if len(split_text) < self.min_chunk_size and chunks:
                chunks[-1].content += "\n" + split_text
                chunks[-1].end_char += len(split_text) + 1
                char_pos += len(split_text)
                continue

            chunk = Chunk(
                document_id=document.id,
                content=split_text,
                chunk_index=start_index + len(chunks),
                start_char=char_pos,
                end_char=char_pos + len(split_text),
                metadata=self._build_metadata(document),
            )
            chunks.append(chunk)
            char_pos += len(split_text)

        # 实现 overlap: 每个 chunk 末尾追加下一个 chunk 的开头部分
        if chunk_overlap > 0 and len(chunks) > 1:
            chunks = self._apply_overlap(chunks, chunk_overlap)

        logger.info("RecursiveSplitter: 完成 → %d chunks", len(chunks))
        return chunks

    # ---- 内部方法 ----

    def _split_text(
        self,
        text: str,
        separators: List[str],
        chunk_size: int,
    ) -> List[str]:
        """
        递归分割文本。

        使用第一个分隔符分割 → 如果段落仍超过 chunk_size → 递归使用下一个分隔符。
        """
        # 最终回退: 字符级分割
        if not separators:
            return [text[i:i + chunk_size] for i in range(0, len(text), chunk_size)]

        separator = separators[0]
        remaining_separators = separators[1:]

        if not separator:
            # 空分隔符 = 字符级分割
            return [text[i:i + chunk_size] for i in range(0, len(text), chunk_size)]

        splits = text.split(separator)
        final_chunks: List[str] = []

        current_chunk = ""

        for i, split in enumerate(splits):
            # 英文句号特殊处理: 不分割数字/缩写
            if separator == "." and self._is_number_or_abbrev(split):
                if current_chunk:
                    current_chunk += separator + split
                else:
                    current_chunk = split
                continue

            # 尝试加入当前 chunk
            candidate = current_chunk + (separator + split if current_chunk else split)

            if len(candidate) <= chunk_size:
                current_chunk = candidate
            else:
                # 当前 chunk 已满
                if current_chunk:
                    final_chunks.append(current_chunk.strip())

                # 如果单个 split 仍超过 chunk_size → 递归
                if len(split) > chunk_size:
                    sub_splits = self._split_text(split, remaining_separators, chunk_size)
                    final_chunks.extend(sub_splits)
                    current_chunk = ""
                else:
                    current_chunk = split

        # 最后一个 chunk
        if current_chunk.strip():
            final_chunks.append(current_chunk.strip())

        # 合并过小的 chunk
        return self._merge_small_chunks(final_chunks, chunk_size)

    def _merge_small_chunks(self, chunks: List[str], chunk_size: int) -> List[str]:
        """合并过小的 chunk"""
        if not chunks:
            return chunks

        merged: List[str] = []
        buffer = ""

        for chunk in chunks:
            candidate = buffer + ("\n" + chunk if buffer else chunk)
            if len(candidate) <= chunk_size:
                buffer = candidate
            else:
                if buffer:
                    merged.append(buffer.strip())
                buffer = chunk

        if buffer.strip():
            merged.append(buffer.strip())

        return merged

    def _apply_overlap(self, chunks: List[Chunk], overlap: int) -> List[Chunk]:
        """为每个 chunk 添加与下一个 chunk 的重叠内容"""
        for i in range(len(chunks) - 1):
            next_start = chunks[i + 1].content[:overlap]
            chunks[i].content += "\n" + next_start
            chunks[i].end_char += len(next_start) + 1
        return chunks

    def _build_metadata(self, document: Document) -> dict:
        """构建 Chunk metadata"""
        meta = {
            "document_id": document.id,
            "source_type": document.source_type.value,
            "source": document.source,
            "title": document.title,
        }
        if self.keep_metadata:
            meta["doc_metadata"] = document.metadata.to_dict()
        return meta

    # ---- 辅助 ----

    @staticmethod
    def _is_number_or_abbrev(text: str) -> bool:
        """检测英文句号前是否为数字或缩写"""
        if not text:
            return False
        # 常见缩写
        abbrevs = {"Mr", "Mrs", "Ms", "Dr", "Prof", "etc", "vs", "e.g", "i.e"}
        words = text.strip().split()
        if words and words[-1] in abbrevs:
            return True
        # 数字
        if re.match(r'^\d+$', text.strip()):
            return True
        return False
