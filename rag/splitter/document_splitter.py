"""
WisdomHub — 文档分块器

负责: Document → List[Chunk]

支持多种分割策略:
- fixed_size:    固定大小分割（按字符数）
- page:          按页面分割（每页一个 Chunk）
- sentence:      按句子分割（基于标点）
"""

import sys
from pathlib import Path
from typing import List, Optional

_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from rag.schemas.document import Document
from rag.schemas.chunk import Chunk
from utils.logger import get_logger

logger = get_logger(__name__)


class DocumentSplitter:
    """
    文档分块器。

    策略:
    - "page":      每页一个 Chunk（默认，兼容旧行为）
    - "fixed_size": 固定字符数分割
    - "sentence":   按句子边界分割

    用法:
        splitter = DocumentSplitter(strategy="page")
        chunks = splitter.split(document)
        print(f"Split into {len(chunks)} chunks")
    """

    # 句子边界标点模式
    SENTENCE_ENDINGS = {". ", "! ", "? ", ".\n", "!\n", "?\n"}

    def __init__(
        self,
        strategy: str = "page",
        chunk_size: int = 500,
        chunk_overlap: int = 50,
    ):
        """
        Args:
            strategy:       分割策略: "page" | "fixed_size" | "sentence"
            chunk_size:     固定分割的 chunk 大小（字符数）
            chunk_overlap:  chunk 重叠大小
        """
        if strategy not in ("page", "fixed_size", "sentence"):
            raise ValueError(f"不支持的分割策略: {strategy}。可选: page, fixed_size, sentence")

        self.strategy = strategy
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    def split(self, document: Document) -> List[Chunk]:
        """
        将 Document 分割为 Chunk 列表。

        Args:
            document: 输入文档

        Returns:
            Chunk 列表
        """
        if self.strategy == "page":
            return self._split_by_page(document)
        elif self.strategy == "fixed_size":
            return self._split_by_fixed_size(document)
        elif self.strategy == "sentence":
            return self._split_by_sentence(document)
        else:
            return []

    def _split_by_page(self, document: Document) -> List[Chunk]:
        """按页面分割"""
        chunks = []
        for page in document.pages:
            text = page.text
            if not text or len(text.strip()) == 0:
                continue

            chunk_id = f"{document.id}_chunk_p{page.page_index}"
            chunks.append(
                Chunk(
                    id=chunk_id,
                    document_id=document.id,
                    text=text,
                    page_index=page.page_index,
                    char_start=0,
                    char_end=len(text),
                    metadata={"strategy": "page", "image_path": page.image_path or ""},
                )
            )

        logger.debug("按页分割: %s → %d chunks", document.id, len(chunks))
        return chunks

    def _split_by_fixed_size(self, document: Document) -> List[Chunk]:
        """按固定大小分割"""
        full_text = document.full_text
        if not full_text:
            return []

        chunks = []
        seq = 0
        start = 0

        while start < len(full_text):
            end = min(start + self.chunk_size, len(full_text))
            text = full_text[start:end]

            if text.strip():
                chunk_id = f"{document.id}_chunk_{seq}"
                chunks.append(
                    Chunk(
                        id=chunk_id,
                        document_id=document.id,
                        text=text,
                        char_start=start,
                        char_end=end,
                        metadata={"strategy": "fixed_size", "chunk_seq": seq},
                    )
                )
                seq += 1

            start = end - self.chunk_overlap if end < len(full_text) else end

        logger.debug("固定大小分割: %s → %d chunks", document.id, len(chunks))
        return chunks

    def _split_by_sentence(self, document: Document) -> List[Chunk]:
        """按句子边界分割（并用 chunk_size 控制最大长度）"""
        full_text = document.full_text
        if not full_text:
            return []

        chunks = []
        seq = 0
        i = 0
        current_chunk = ""
        current_start = 0

        while i < len(full_text):
            current_chunk += full_text[i]

            # 检查是否为句子边界
            is_boundary = False
            for ending in self.SENTENCE_ENDINGS:
                if full_text[i:i+len(ending)] == ending:
                    is_boundary = True
                    break

            if (is_boundary and len(current_chunk) >= self.chunk_size // 2) or \
               len(current_chunk) >= self.chunk_size:
                # 到达 chunk 边界
                chunk_id = f"{document.id}_chunk_{seq}"
                chunks.append(
                    Chunk(
                        id=chunk_id,
                        document_id=document.id,
                        text=current_chunk.strip(),
                        char_start=current_start,
                        char_end=current_start + len(current_chunk),
                        metadata={"strategy": "sentence", "chunk_seq": seq},
                    )
                )
                seq += 1
                current_start += len(current_chunk)
                current_chunk = ""

            i += 1

        # 剩余文本
        if current_chunk.strip():
            chunk_id = f"{document.id}_chunk_{seq}"
            chunks.append(
                Chunk(
                    id=chunk_id,
                    document_id=document.id,
                    text=current_chunk.strip(),
                    char_start=current_start,
                    char_end=current_start + len(current_chunk),
                    metadata={"strategy": "sentence", "chunk_seq": seq},
                )
            )

        logger.debug("按句子分割: %s → %d chunks", document.id, len(chunks))
        return chunks
