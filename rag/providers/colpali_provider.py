"""
WisdomHub — ColPali Provider

适配旧的 retrieval.image_retrieval.ColpaliRetrieval 到新的 BaseRetriever 接口。

设计原则:
1. 内部委托给旧的 ColpaliRetrieval — 不重写视觉检索逻辑
2. 实现 BaseRetriever 接口 — 统一 search/add_documents
3. 视觉检索返回 SearchResult (含 image_path)
4. 旧 retrieval/ 代码保持不变

注意: ColPali 是视觉检索模型，不支持纯文本 search。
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


class ColPaliProvider(BaseRetriever):
    """
    ColPali 视觉检索 Provider。

    包装 retrieval.image_retrieval.ColpaliRetrieval。

    ColPali 直接对文档页面图像编码，不需要文本分块。
    每个"检索结果"对应一个页面图像。
    """

    def __init__(self, config: Optional[object] = None):
        super().__init__(config)
        self._retriever_name = "ColPali"
        self._legacy_retriever = None
        self._document_embeds: Dict[str, Any] = {}

    # ---- 核心接口 ----

    def search(
        self,
        query: str,
        top_k: int = 10,
        **kwargs,
    ) -> List[SearchResult]:
        """
        视觉语义搜索。

        需要已构建的图像 embeddings（通过旧流程 scripts/retrieve.py）。

        Args:
            query: 查询文本
            top_k: 返回结果数
            **kwargs: 可传 sample (dict with document_id) 和 document_embed

        Returns:
            SearchResult 列表 (含 image_path)
        """
        logger.warning(
            "ColPaliProvider.search() 需要预计算的图像 embeddings。"
            "请先通过旧流程运行 scripts/retrieve.py (retrieval: image)。"
        )

        sample = kwargs.pop("sample", None)
        doc_embed = kwargs.pop("document_embed", None)

        if sample and doc_embed is not None:
            return self._search_via_legacy(sample, doc_embed, query, top_k, **kwargs)

        return []

    def _search_via_legacy(
        self,
        sample: dict,
        document_embed: Any,
        query: str,
        top_k: int,
        **kwargs,
    ) -> List[SearchResult]:
        """通过旧 ColpaliRetrieval 执行视觉搜索"""
        try:
            from retrieval.image_retrieval import ColpaliRetrieval

            legacy = ColpaliRetrieval(self.config)
            page_id_key = kwargs.get("page_id_key", "")

            sample_backup = sample.get("question")
            sample["question"] = query

            indices, scores = legacy.find_sample_top_k(
                sample, document_embed, top_k, page_id_key
            )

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
            logger.error("ColPali 搜索失败: %s", e)
            return []

    def add_documents(
        self,
        documents: List[Document],
        **kwargs,
    ) -> int:
        """
        索引文档（视觉嵌入）。

        当前通过旧 ColpaliRetrieval.prepare() 流程。
        """
        logger.info("ColPaliProvider.add_documents() — 请使用旧流程: scripts/retrieve.py")
        return 0

    def is_ready(self) -> bool:
        """检查 colpali_engine 是否可用"""
        try:
            import colpali_engine
            return True
        except ImportError:
            return False

    def cleanup(self) -> None:
        self._legacy_retriever = None
        self._document_embeds.clear()
