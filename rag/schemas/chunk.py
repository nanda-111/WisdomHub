"""
WisdomHub — Chunk 数据模型

Document 经过 Splitter 分割后的最小检索单元。

每个 Chunk 包含:
- 唯一的 chunk_id
- 所属 document_id
- 文本内容
- 可选的 embedding 向量
- 元数据 (页码、位置等)
"""

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


@dataclass
class Chunk:
    """
    文档分块 — RAG 的最小检索单元。

    Attributes:
        id:            Chunk 唯一标识
        document_id:   所属 Document ID
        text:          文本内容
        embedding:     向量嵌入（检索时填充）
        page_index:    来源页码 (0-based)
        char_start:    在源文档中的起始字符位置
        char_end:      在源文档中的结束字符位置
        metadata:      扩展元数据
    """

    id: str
    """Chunk 唯一标识 (建议格式: {doc_id}_chunk_{seq})"""

    document_id: str
    """所属 Document ID"""

    text: str
    """文本内容"""

    embedding: Optional[List[float]] = None
    """向量嵌入 (由 Embedder 填充)"""

    page_index: int = 0
    """来源页码 (0-based)"""

    char_start: int = 0
    """在源文档中的起始字符位置"""

    char_end: int = 0
    """在源文档中的结束字符位置"""

    metadata: Dict[str, Any] = field(default_factory=dict)
    """扩展元数据:
        - token_count: token 数量
        - language: 语言标识
        - section: 章节标题
    """

    @property
    def text_length(self) -> int:
        """文本长度"""
        return len(self.text)

    @property
    def is_embedded(self) -> bool:
        """是否已有嵌入向量"""
        return self.embedding is not None and len(self.embedding) > 0

    def to_search_result(self, score: float = 0.0) -> "SearchResult":
        """
        转换为检索结果（便捷方法）。

        Args:
            score: 检索分数

        Returns:
            SearchResult 实例
        """
        return SearchResult(
            chunk_id=self.id,
            document_id=self.document_id,
            text=self.text,
            score=score,
            page_index=self.page_index,
            metadata=self.metadata,
        )

    def __repr__(self) -> str:
        preview = self.text[:40].replace("\n", " ") + "..." if len(self.text) > 40 else self.text
        emb = " [embedded]" if self.is_embedded else ""
        return f"Chunk(id='{self.id}', doc='{self.document_id}', text='{preview}'{emb})"


@dataclass
class SearchResult:
    """
    检索结果 — BaseRetriever.search() 的标准返回值。

    独立于 Chunk 存在，因为检索可能返回不是 Chunk 格式的结果
    （如 ColPali 返回的是页面级匹配）。
    """

    chunk_id: str = ""
    """匹配的 Chunk ID (如无则用页面标识)"""

    document_id: str = ""
    """所属 Document ID"""

    text: str = ""
    """匹配的文本内容"""

    score: float = 0.0
    """相关性分数 (0-1 或原始分数)"""

    page_index: int = 0
    """来源页码"""

    image_path: Optional[str] = None
    """关联图片路径 (视觉检索时填充)"""

    metadata: Dict[str, Any] = field(default_factory=dict)
    """扩展元数据"""

    def __repr__(self) -> str:
        preview = self.text[:30].replace("\n", " ") + "..." if len(self.text) > 30 else self.text
        return f"SearchResult(doc='{self.document_id}', page={self.page_index}, score={self.score:.3f}, text='{preview}')"
