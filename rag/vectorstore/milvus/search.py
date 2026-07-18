"""
WisdomHub — Milvus Search

向量相似检索。

封装 pymilvus Collection.search() 为标准返回格式。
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


class MilvusSearch:
    """
    Milvus 向量检索。

    封装底层 pymilvus 搜索 API。

    用法:
        results = MilvusSearch.search(
            collection_name="knowledge_chunks",
            query_vector=[0.1, 0.2, ...],
            top_k=10,
            filter_expr='document_id == "doc_001"',
        )
    """

    DEFAULT_OUTPUT_FIELDS = ["id", "document_id", "content", "metadata", "created_at"]
    DEFAULT_SEARCH_PARAMS = {
        "IVF_FLAT":  {"nprobe": 16},
        "IVF_SQ8":   {"nprobe": 16},
        "HNSW":      {"ef": 64},
    }

    @classmethod
    def search(
        cls,
        collection_name: str,
        query_vector: List[float],
        top_k: int = 10,
        filter_expr: Optional[str] = None,
        output_fields: Optional[List[str]] = None,
        metric_type: str = "COSINE",
        search_params: Optional[Dict] = None,
        **kwargs,
    ) -> List[Dict[str, Any]]:
        """
        执行向量相似搜索。

        Args:
            collection_name: Collection 名称
            query_vector:    查询向量
            top_k:           返回结果数
            filter_expr:     过滤表达式 (如 'document_id == "x"')
            output_fields:   返回字段列表
            metric_type:     距离度量
            search_params:   搜索参数覆盖

        Returns:
            [{"id": ..., "document_id": ..., "content": ..., "score": ..., "metadata": ...}, ...]
        """
        try:
            from pymilvus import Collection

            if not cls._check_collection(collection_name):
                return []

            col = Collection(name=collection_name)
            col.load()

            # 搜索参数
            sp = search_params or cls._get_search_params(metric_type)

            # 执行搜索
            results = col.search(
                data=[query_vector],
                anns_field="vector",
                param=sp,
                limit=top_k,
                expr=filter_expr,
                output_fields=output_fields or cls.DEFAULT_OUTPUT_FIELDS,
            )

            if not results or not results[0]:
                return []

            # 格式化输出
            formatted = []
            for hit in results[0]:
                formatted.append({
                    "id": str(hit.id),
                    "document_id": str(hit.entity.get("document_id", "")),
                    "content": str(hit.entity.get("content", "")),
                    "score": float(hit.score),
                    "metadata": cls._parse_metadata(hit.entity.get("metadata", {})),
                    "created_at": int(hit.entity.get("created_at", 0)),
                })

            logger.debug("MilvusSearch: %d results (top_k=%d)", len(formatted), top_k)
            return formatted

        except ImportError:
            logger.debug("pymilvus 未安装")
            return []
        except Exception as e:
            logger.error("Milvus 搜索失败: %s", e)
            return []

    # ---- 辅助 ----

    @classmethod
    def _check_collection(cls, name: str) -> bool:
        """检查 Collection 是否存在"""
        try:
            from pymilvus import utility
            return utility.has_collection(name)
        except Exception:
            return False

    @classmethod
    def _get_search_params(cls, metric_type: str) -> Dict:
        """获取默认搜索参数"""
        return {
            "metric_type": metric_type,
            "params": {"nprobe": 16},
        }

    @staticmethod
    def _parse_metadata(meta: Any) -> Dict[str, Any]:
        """解析 metadata 字段"""
        if isinstance(meta, dict):
            return meta
        if isinstance(meta, str):
            import json
            try:
                return json.loads(meta)
            except json.JSONDecodeError:
                return {"raw": meta}
        return {}
