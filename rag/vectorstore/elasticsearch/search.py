"""
WisdomHub — Elasticsearch BM25 Search

全文检索 (BM25)。

Query → ES BM25 → [{"id":..., "content":..., "score":...}]
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from utils.logger import get_logger

logger = get_logger(__name__)


class ESSearch:
    """
    Elasticsearch BM25 检索。

    用法:
        results = ESSearch.search(
            es_client, "knowledge_chunks", "员工请假流程", top_k=10,
        )
    """

    @classmethod
    def search(
        cls,
        client,
        index_name: str,
        query: str,
        top_k: int = 10,
        filter_fields: Optional[Dict[str, Any]] = None,
        **kwargs,
    ) -> List[Dict[str, Any]]:
        """
        BM25 全文检索。

        Args:
            client:        ESClient 实例
            index_name:    索引名称
            query:         查询文本
            top_k:         返回结果数
            filter_fields: 过滤条件 (如 {"document_id": "doc_001"})
            **kwargs:      额外参数

        Returns:
            [{"id":..., "content":..., "score":..., "metadata":...}, ...]
        """
        if not query or not query.strip():
            return []

        try:
            es = client.es
            if not es:
                return []

            # 构建查询 DSL
            body = cls._build_query(query, top_k, filter_fields)
            results = es.search(index=index_name, body=body)

            hits = results.get("hits", {}).get("hits", [])
            formatted = []
            max_score = results.get("hits", {}).get("max_score", 1.0) or 1.0

            for hit in hits:
                source = hit.get("_source", {})
                formatted.append({
                    "id": source.get("id", hit.get("_id", "")),
                    "document_id": source.get("document_id", ""),
                    "content": source.get("content", ""),
                    "score": cls._normalize_score(hit.get("_score", 0.0), max_score),
                    "metadata": source.get("metadata", {}),
                    "raw_score": hit.get("_score", 0.0),
                })

            logger.debug("ES Search: %d results (query='%s')", len(formatted), query[:50])
            return formatted

        except Exception as e:
            logger.error("ES 搜索失败: %s", e)
            return []

    @classmethod
    def _build_query(
        cls,
        query: str,
        top_k: int,
        filter_fields: Optional[Dict],
    ) -> Dict:
        """构建 ES Query DSL"""
        body = {
            "size": top_k,
            "query": {
                "bool": {
                    "must": [{
                        "match": {
                            "content": {
                                "query": query,
                                "operator": "or",
                            }
                        }
                    }],
                }
            },
        }

        # 添加过滤
        if filter_fields:
            filters = []
            for field, value in filter_fields.items():
                filters.append({"term": {field: value}})
            body["query"]["bool"]["filter"] = filters

        return body

    @staticmethod
    def _normalize_score(raw_score: float, max_score: float) -> float:
        """归一化分数到 0-1"""
        if max_score <= 0:
            return 0.0
        return min(raw_score / max_score, 1.0)
