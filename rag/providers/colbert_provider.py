"""
WisdomHub — ColBERT Provider

适配旧的 retrieval.text_retrieval.ColbertRetrieval 到新的 BaseRetriever 接口。

设计原则:
1. 内部委托给旧的 ColbertRetrieval — 不重写检索逻辑
2. 实现 BaseRetriever 接口 — 统一 search/add_documents
3. 转换 Document → 旧数据格式 → ColbertRetrieval 调用
4. 旧 retrieval/ 代码保持不变
"""

import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from rag.interfaces.base_retriever import BaseRetriever
from rag.schemas.document import Document
from rag.schemas.chunk import SearchResult
from utils.logger import get_logger

logger = get_logger(__name__)


class ColBERTProvider(BaseRetriever):
    """
    ColBERT v2 文本检索 Provider。

    包装 retrieval.text_retrieval.ColbertRetrieval。

    注意: 当前适配层提供接口级兼容。完整功能（prepare/find_top_k）
    仍通过旧 scripts/retrieve.py 路径运行。本 Provider 为新代码提供
    标准化的 search() 接口。
    """

    def __init__(self, config: Optional[object] = None):
        super().__init__(config)
        self._retriever_name = "ColBERT(v2)"
        self._legacy_retriever = None  # 惰性初始化

    # ---- 核心接口 ----

    def search(
        self,
        query: str,
        top_k: int = 10,
        **kwargs,
    ) -> List[SearchResult]:
        """
        文本语义搜索。

        注意: 当前实现依赖已构建好的 ColBERT 索引。
        索引通过旧 scripts/retrieve.py 流程构建。

        Args:
            query: 查询文本
            top_k: 返回结果数
            **kwargs: 可传 sample (dict with r_text_index_key) 指定索引路径
                      page_id_key: 页面 ID 过滤 key
                      filter_page_ids: 限制搜索的页面 ID 列表

        Returns:
            SearchResult 列表
        """
        # 此方法提供接口级兼容。实际检索仍通过旧流程。
        # 在 Phase 4 (services) 中将实现完整的 search 桥接。
        logger.warning(
            "ColBERTProvider.search() 需要已构建的索引。"
            "请先通过旧流程运行 scripts/retrieve.py。"
        )

        # 如果提供了 sample 数据，尝试桥接旧检索
        sample = kwargs.pop("sample", None)
        if sample and self.config:
            return self._search_via_legacy(sample, query, top_k, **kwargs)

        return []

    def _search_via_legacy(
        self,
        sample: dict,
        query: str,
        top_k: int,
        **kwargs,
    ) -> List[SearchResult]:
        """通过旧 ColbertRetrieval 执行搜索"""
        try:
            from retrieval.text_retrieval import ColbertRetrieval

            legacy = ColbertRetrieval(self.config)
            page_id_key = kwargs.get("page_id_key", "")

            # 临时将 query 写入 sample
            sample_backup = sample.get("question")
            sample["question"] = query

            indices, scores = legacy.find_sample_top_k(sample, top_k, page_id_key)

            # 恢复
            if sample_backup:
                sample["question"] = sample_backup

            results = []
            for idx, score in zip(indices, scores):
                results.append(
                    SearchResult(
                        document_id=sample.get("doc_id", ""),
                        page_index=idx,
                        score=score,
                    )
                )
            return results
        except Exception as e:
            logger.error("ColBERT 搜索失败: %s", e)
            return []

    def add_documents(
        self,
        documents: List[Document],
        **kwargs,
    ) -> int:
        """
        索引文档。

        当前实现通过旧 ColbertRetrieval.prepare() 流程。
        未来迁移后将直接实现 Chunk → Embedding → 索引。
        """
        logger.info("ColBERTProvider.add_documents() — 请使用旧流程: scripts/retrieve.py")
        return 0

    def is_ready(self) -> bool:
        """检查 ragatouille 是否可用"""
        try:
            import ragatouille
            return True
        except ImportError:
            return False

    def cleanup(self) -> None:
        self._legacy_retriever = None
