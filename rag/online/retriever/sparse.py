"""
WisdomHub — Sparse Retriever

关键词/稀疏检索器。

实现:
- Memory BM25 (零依赖，开发/测试用)
- Elasticsearch (生产，未来实现)

BM25 算法:
    score(D,Q) = Σ IDF(qi) * (f(qi,D) * (k1+1)) / (f(qi,D) + k1 * (1-b + b*|D|/avgdl))

用法:
    retriever = SparseRetriever()

    # 添加文档
    retriever.add_documents(chunks)

    # 检索
    results = retriever.search("员工请假流程", top_k=10)
"""

from __future__ import annotations

import math
import re
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from rag.online.retriever.base import BaseOnlineRetriever
from rag.online.schemas.retrieval import RetrievalResult
from utils.logger import get_logger

logger = get_logger(__name__)


class SparseRetriever(BaseOnlineRetriever):
    """
    Sparse (BM25 关键词) 检索器。

    当前实现: Memory BM25 (纯 Python，零外部依赖)
    未来实现: Elasticsearch BM25

    特性:
    - 支持中文 (基于字符级 n-gram 分词)
    - 支持英文 (基于空格分词)
    - 增量添加/删除文档

    用法:
        retriever = SparseRetriever(k1=1.5, b=0.75)
        retriever.add_documents([
            {"id": "c1", "content": "员工请假流程说明"},
            {"id": "c2", "content": "假期管理制度"},
        ])
        results = retriever.search("请假怎么申请")
    """

    def __init__(
        self,
        k1: float = 1.5,
        b: float = 0.75,
        config: Optional[Any] = None,
    ):
        """
        Args:
            k1:     BM25 词频饱和参数 (默认 1.5)
            b:      BM25 文档长度归一化参数 (默认 0.75)
            config: 额外配置
        """
        super().__init__(config)
        self.k1 = k1
        self.b = b

        # 内部状态
        self._documents: Dict[str, dict] = {}       # {id: {content, metadata, ...}}
        self._doc_freqs: Dict[str, int] = defaultdict(int)  # 词 → 出现文档数
        self._doc_lengths: Dict[str, int] = {}       # id → 文档长度
        self._avg_doc_length: float = 0.0
        self._total_docs: int = 0

    # ---- 核心接口 ----

    def search(
        self,
        query: str,
        top_k: int = 10,
        **kwargs,
    ) -> List[RetrievalResult]:
        """
        BM25 关键词检索。

        Args:
            query:   查询文本
            top_k:   返回结果数
            **kwargs: 保留

        Returns:
            RetrievalResult 列表 (按 BM25 score 降序)
        """
        if not query or not query.strip():
            return []

        if not self._documents:
            logger.warning("SparseRetriever: 无索引文档")
            return []

        logger.info("SparseRetriever: search '%s' (top_k=%d, docs=%d)", query[:60], top_k, self._total_docs)

        # 查询分词
        query_terms = self._tokenize(query)

        if not query_terms:
            return []

        # 计算每个文档的 BM25 分数
        scores: List[Tuple[str, float]] = []

        for doc_id, doc in self._documents.items():
            score = self._bm25_score(query_terms, doc_id, doc.get("content", ""))
            if score > 0:
                scores.append((doc_id, score))

        # 排序
        scores.sort(key=lambda x: x[1], reverse=True)
        top_scores = scores[:top_k]

        # 转换为 RetrievalResult
        results = []
        for doc_id, score in top_scores:
            doc = self._documents[doc_id]
            results.append(
                RetrievalResult(
                    chunk_id=doc_id,
                    document_id=doc.get("document_id", ""),
                    content=doc.get("content", ""),
                    score=self._normalize_score(score, scores[0][1] if scores else 1.0),
                    source_type="sparse",
                    metadata=doc.get("metadata", {}),
                )
            )

        logger.info("SparseRetriever: 找到 %d 结果", len(results))
        return results

    # ---- 文档管理 ----

    def add_documents(self, documents: List[dict]) -> int:
        """
        批量添加文档到 BM25 索引。

        Args:
            documents: [{"id": str, "content": str, "document_id": str, "metadata": dict}, ...]

        Returns:
            成功添加的数量
        """
        count = 0
        for doc in documents:
            doc_id = doc.get("id", "")
            if not doc_id or not doc.get("content"):
                continue

            content = doc["content"]
            self._documents[doc_id] = {
                "content": content,
                "document_id": doc.get("document_id", ""),
                "metadata": doc.get("metadata", {}),
            }

            # 更新词频
            terms = set(self._tokenize(content))
            for term in terms:
                self._doc_freqs[term] += 1

            self._doc_lengths[doc_id] = len(self._tokenize(content))
            count += 1

        self._total_docs = len(self._documents)
        if self._doc_lengths:
            self._avg_doc_length = sum(self._doc_lengths.values()) / len(self._doc_lengths)

        logger.info("SparseRetriever: 添加 %d docs (total=%d)", count, self._total_docs)
        return count

    def remove_document(self, doc_id: str) -> bool:
        """从索引中删除文档"""
        if doc_id not in self._documents:
            return False

        # 更新词频
        content = self._documents[doc_id].get("content", "")
        terms = set(self._tokenize(content))
        for term in terms:
            self._doc_freqs[term] = max(0, self._doc_freqs[term] - 1)
            if self._doc_freqs[term] == 0:
                del self._doc_freqs[term]

        del self._documents[doc_id]
        self._doc_lengths.pop(doc_id, None)
        self._total_docs = len(self._documents)

        if self._doc_lengths:
            self._avg_doc_length = sum(self._doc_lengths.values()) / len(self._doc_lengths)
        return True

    # ---- BM25 计算 ----

    def _bm25_score(self, query_terms: List[str], doc_id: str, content: str) -> float:
        """
        计算 BM25 分数。

        score(D,Q) = Σ IDF(qi) * TF(qi,D)

        IDF(qi) = log((N - n(qi) + 0.5) / (n(qi) + 0.5) + 1)
        TF(qi,D) = (f(qi,D) * (k1 + 1)) / (f(qi,D) + k1 * (1 - b + b * |D| / avgdl))
        """
        doc_terms = self._tokenize(content)
        doc_len = len(doc_terms)
        score = 0.0

        # 统计文档中的词频
        term_freqs: Dict[str, int] = defaultdict(int)
        for t in doc_terms:
            term_freqs[t] += 1

        for term in set(query_terms):
            if term not in term_freqs:
                continue

            n = self._doc_freqs.get(term, 0)
            if n == 0:
                continue

            # IDF
            idf = math.log((self._total_docs - n + 0.5) / (n + 0.5) + 1.0)

            # TF
            f = term_freqs[term]
            numerator = f * (self.k1 + 1.0)
            denominator = f + self.k1 * (1.0 - self.b + self.b * doc_len / max(self._avg_doc_length, 1))
            tf = numerator / denominator if denominator > 0 else 0

            score += idf * tf

        return score

    # ---- 分词 ----

    def _tokenize(self, text: str) -> List[str]:
        """
        混合分词 (中英文)。

        - 英文: 按空格/标点分词 + 小写
        - 中文: bigram 字符级分词
        """
        if not text:
            return []

        tokens = []

        # 英文单词
        english_words = re.findall(r'[a-zA-Z]+', text.lower())
        tokens.extend(english_words)

        # 中文 bigram
        chinese_chars = re.findall(r'[一-鿿]', text)
        for i in range(len(chinese_chars)):
            tokens.append(chinese_chars[i])  # unigram
            if i < len(chinese_chars) - 1:
                tokens.append(chinese_chars[i] + chinese_chars[i + 1])  # bigram

        # 数字
        numbers = re.findall(r'\d+', text)
        tokens.extend(numbers)

        return tokens

    # ---- 工具 ----

    @staticmethod
    def _normalize_score(score: float, max_score: float) -> float:
        """归一化分数到 0-1"""
        if max_score <= 0:
            return 0.0
        return min(score / max_score, 1.0)

    @property
    def document_count(self) -> int:
        return self._total_docs

    def cleanup(self) -> None:
        self._documents.clear()
        self._doc_freqs.clear()
        self._doc_lengths.clear()
        self._total_docs = 0
