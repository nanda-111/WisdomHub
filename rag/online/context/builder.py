"""
WisdomHub — Context Builder

将检索结果转换为 LLM 可用的上下文。

职责:
- 拼接检索结果
- Token 限制截断
- 来源信息附加
- 去重 (基于内容 hash)
- Metadata 注入

用法:
    builder = ContextBuilder(max_tokens=4000)
    context = builder.build(retrieval_results)

    print(context.formatted_text)
    print(context.documents)
"""

from __future__ import annotations

import hashlib
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from rag.online.schemas.retrieval import RetrievalResult
from utils.logger import get_logger

logger = get_logger(__name__)


@dataclass
class Context:
    """
    LLM 上下文。

    Attributes:
        formatted_text: 格式化后的上下文文本 (可直接注入 LLM prompt)
        documents:      引用文档列表
        total_chunks:   Chunk 总数
        total_tokens:   估算 Token 数
        metadata:       统计元数据
    """

    formatted_text: str = ""
    """格式化上下文文本"""

    documents: List[Dict[str, Any]] = field(default_factory=list)
    """引用文档列表:
        [{"document_id": "...", "title": "...", "chunks": [...], "score": 0.95}]
    """

    total_chunks: int = 0
    """使用的 Chunk 总数"""

    total_tokens: int = 0
    """估算的 Token 总数"""

    metadata: Dict[str, Any] = field(default_factory=dict)
    """统计元数据"""

    @property
    def is_empty(self) -> bool:
        return len(self.formatted_text.strip()) == 0 or self.total_chunks == 0


class ContextBuilder:
    """
    Context Builder — 将检索结果构建为 LLM 上下文。

    处理管道:
        Results → Dedup → Sort by Score → Truncate (by tokens) → Format

    用法:
        builder = ContextBuilder(max_tokens=4000)
        ctx = builder.build(results)

        # 注入 LLM prompt
        prompt = f"基于以下上下文回答问题:\n\n{ctx.formatted_text}\n\n问题: {query}"
    """

    # Token 估算: 中文 ~1.5 chars/token, 英文 ~4 chars/token
    CHARS_PER_TOKEN_CN = 1.5
    CHARS_PER_TOKEN_EN = 4.0

    def __init__(
        self,
        max_tokens: int = 4000,
        max_chunks: int = 20,
        include_scores: bool = True,
        include_sources: bool = True,
        deduplicate: bool = True,
        sort_by_score: bool = True,
        config: Optional[Any] = None,
    ):
        """
        Args:
            max_tokens:      最大 Token 数 (超出则截断)
            max_chunks:      最大 Chunk 数
            include_scores:  是否包含分数
            include_sources: 是否包含来源信息
            deduplicate:     是否去重
            sort_by_score:   是否按分数排序
            config:          额外配置
        """
        self.max_tokens = max_tokens
        self.max_chunks = max_chunks
        self.include_scores = include_scores
        self.include_sources = include_sources
        self.deduplicate = deduplicate
        self.sort_by_score = sort_by_score

    # ---- 核心接口 ----

    def build(self, results: List[RetrievalResult], **kwargs) -> Context:
        """
        构建 LLM 上下文。

        Args:
            results: 检索结果列表
            **kwargs:
                max_tokens: 覆盖最大 Token 数
                max_chunks: 覆盖最大 Chunk 数

        Returns:
            Context 对象
        """
        max_tokens = kwargs.get("max_tokens", self.max_tokens)
        max_chunks = kwargs.get("max_chunks", self.max_chunks)

        if not results:
            return Context(formatted_text="未找到相关内容。")

        logger.info(
            "ContextBuilder: 构建上下文 (%d results, max_tokens=%d)",
            len(results), max_tokens,
        )

        # Step 1: 去重
        if self.deduplicate:
            results = self._deduplicate(results)

        # Step 2: 排序
        if self.sort_by_score:
            results = sorted(results, key=lambda r: r.score, reverse=True)

        # Step 3: 截断 (按 token 限制)
        results = self._truncate(results, max_tokens, max_chunks)

        # Step 4: 格式化
        formatted = self._format(results)

        # Step 5: 构建引用文档
        documents = self._build_document_refs(results)

        total_chars = sum(len(r.content) for r in results)

        ctx = Context(
            formatted_text=formatted,
            documents=documents,
            total_chunks=len(results),
            total_tokens=self._estimate_tokens(total_chars),
            metadata={
                "avg_score": round(sum(r.score for r in results) / len(results), 4) if results else 0,
                "sources": list(set(r.metadata.get("source_type", "unknown") for r in results)),
                "total_chars": total_chars,
            },
        )

        logger.info("ContextBuilder: %d chunks, ~%d tokens", ctx.total_chunks, ctx.total_tokens)
        return ctx

    # ---- 内部方法 ----

    def _deduplicate(self, results: List[RetrievalResult]) -> List[RetrievalResult]:
        """基于内容的去重 (MD5 hash)"""
        seen = set()
        unique = []
        for r in results:
            h = hashlib.md5(r.content.encode()).hexdigest()
            if h not in seen:
                seen.add(h)
                unique.append(r)
        return unique

    def _truncate(
        self,
        results: List[RetrievalResult],
        max_tokens: int,
        max_chunks: int,
    ) -> List[RetrievalResult]:
        """按 Token 预算截断"""
        selected = []
        current_tokens = 0

        for r in results:
            if len(selected) >= max_chunks:
                break

            estimated = self._estimate_tokens(len(r.content))
            if current_tokens + estimated > max_tokens:
                # 最后一个 chunk 截断
                remaining = max_tokens - current_tokens
                if remaining > 100:  # 至少保留 100 tokens 的内容
                    trunc_chars = int(remaining * self.CHARS_PER_TOKEN_CN)
                    r.content = r.content[:trunc_chars] + "..."
                    selected.append(r)
                break

            selected.append(r)
            current_tokens += estimated

        return selected

    def _format(self, results: List[RetrievalResult]) -> str:
        """格式化上下文文本"""
        parts = []
        for i, r in enumerate(results, 1):
            header = f"[Document {i}]"

            if self.include_sources:
                source = r.metadata.get("title", r.document_id)
                page = r.metadata.get("page", r.page_index)
                header += f" (Source: {source}"
                if page:
                    header += f", Page: {page}"
                header += ")"

            if self.include_scores:
                header += f" [Score: {r.score:.3f}]"

            parts.append(f"{header}\n{r.content}\n")

        return "\n".join(parts)

    def _build_document_refs(self, results: List[RetrievalResult]) -> List[Dict[str, Any]]:
        """构建引用文档列表 (按 document_id 聚合)"""
        doc_map: Dict[str, dict] = {}

        for r in results:
            did = r.document_id or "unknown"
            if did not in doc_map:
                doc_map[did] = {
                    "document_id": did,
                    "title": r.metadata.get("title", did),
                    "chunks": [],
                    "max_score": 0.0,
                }
            doc_map[did]["chunks"].append({
                "chunk_id": r.chunk_id,
                "content_preview": r.preview,
                "score": round(r.score, 4),
            })
            doc_map[did]["max_score"] = max(doc_map[did]["max_score"], r.score)

        return sorted(
            doc_map.values(),
            key=lambda d: d["max_score"],
            reverse=True,
        )

    # ---- Token 估算 ----

    @staticmethod
    def _estimate_tokens(char_count: int) -> int:
        """
        估算 Token 数。

        中文: ~1.5 chars/token
        英文: ~4 chars/token
        混合: ~2.5 chars/token (保守估计)
        """
        return max(1, int(char_count / 2.5))
