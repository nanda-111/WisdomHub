"""
WisdomHub — Milvus Client

封装 pymilvus 连接和基础操作。

禁止业务代码直接调用 pymilvus。
所有 Milvus 交互必须通过此 Client。

用法:
    client = MilvusClient(host="localhost", port=19530)
    client.connect()
    print(client.health_check())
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


class MilvusClient:
    """
    Milvus 连接客户端。

    支持两种模式:
    - Standalone: host="localhost", port=19530
    - Lite:        uri="./data/milvus.db"

    用法:
        client = MilvusClient(host="localhost", port=19530)
        client.connect()

        if client.is_connected():
            client.create_collection("test", dimension=1024)
            client.insert("test", vectors, payloads)
            results = client.search("test", query_vector, top_k=10)
    """

    def __init__(
        self,
        host: str = "localhost",
        port: int = 19530,
        uri: Optional[str] = None,
        alias: str = "default",
        timeout: float = 30.0,
        config: Optional[Any] = None,
    ):
        """
        Args:
            host:    Milvus 服务地址
            port:    Milvus 服务端口
            uri:     Milvus Lite 本地路径 (覆盖 host:port)
            alias:   连接别名
            timeout: 连接超时 (秒)
            config:  额外配置
        """
        self.host = host
        self.port = port
        self.uri = uri
        self.alias = alias
        self.timeout = timeout
        self.config = config
        self._connected = False

    # ---- 连接管理 ----

    def connect(self, **kwargs) -> bool:
        """
        建立 Milvus 连接。

        Returns:
            True 如果连接成功
        """
        try:
            from pymilvus import connections

            connections.disconnect(self.alias)

            if self.uri:
                connections.connect(
                    alias=self.alias,
                    uri=self.uri,
                    timeout=kwargs.get("timeout", self.timeout),
                )
                logger.info("Milvus 已连接 (Lite): %s", self.uri)
            else:
                connections.connect(
                    alias=self.alias,
                    host=kwargs.get("host", self.host),
                    port=str(kwargs.get("port", self.port)),
                    timeout=kwargs.get("timeout", self.timeout),
                )
                logger.info("Milvus 已连接: %s:%s", self.host, self.port)

            self._connected = True
            return True

        except ImportError:
            logger.warning("pymilvus 未安装。pip install pymilvus")
            return False
        except Exception as e:
            logger.error("Milvus 连接失败: %s", e)
            self._connected = False
            return False

    def disconnect(self) -> None:
        """断开连接"""
        try:
            from pymilvus import connections
            connections.disconnect(self.alias)
        except Exception:
            pass
        self._connected = False

    def is_connected(self) -> bool:
        """是否已连接"""
        if not self._connected:
            return False
        try:
            _ = self.health_check()
            return True
        except Exception:
            return False

    def health_check(self) -> Dict[str, Any]:
        """
        健康检查。

        Returns:
            {"status": "healthy", "collections": [...], ...}
        """
        try:
            from pymilvus import utility

            collections = utility.list_collections()
            return {
                "status": "healthy",
                "host": f"{self.host}:{self.port}",
                "collections": collections,
                "collection_count": len(collections),
            }
        except Exception as e:
            return {"status": "unhealthy", "error": str(e)}

    # ---- Collection 管理 ----

    def create_collection(
        self,
        name: str,
        dimension: int,
        description: str = "",
        **kwargs,
    ) -> bool:
        """创建 Collection (委托给 MilvusCollection)"""
        from rag.vectorstore.milvus.collection import MilvusCollection
        return MilvusCollection.create(
            name=name,
            dimension=dimension,
            description=description,
            **kwargs,
        )

    def drop_collection(self, name: str) -> bool:
        """删除 Collection"""
        try:
            from pymilvus import Collection, utility

            if utility.has_collection(name):
                col = Collection(name)
                col.release()
                utility.drop_collection(name)
                logger.info("Collection 已删除: %s", name)
            return True
        except Exception as e:
            logger.error("删除 Collection 失败: %s (%s)", name, e)
            return False

    def collection_exists(self, name: str) -> bool:
        """检查 Collection 是否存在"""
        try:
            from pymilvus import utility
            return utility.has_collection(name)
        except Exception:
            return False

    # ---- 数据操作 ----

    def insert(
        self,
        collection_name: str,
        vectors: List[List[float]],
        payloads: List[Dict[str, Any]],
        ids: Optional[List[str]] = None,
        **kwargs,
    ) -> List[str]:
        """
        插入向量 + 元数据。

        Args:
            collection_name: Collection 名称
            vectors:         向量列表
            payloads:        元数据列表 (与 vectors 一一对应)
            ids:             自定义 ID 列表 (None=自动生成)
            **kwargs:        插入参数

        Returns:
            插入的 ID 列表
        """
        import uuid

        if not ids:
            ids = [f"vec_{uuid.uuid4().hex[:16]}" for _ in vectors]

        if len(vectors) != len(payloads) or len(vectors) != len(ids):
            raise ValueError(
                f"长度不匹配: vectors={len(vectors)}, payloads={len(payloads)}, ids={len(ids)}"
            )

        try:
            from pymilvus import Collection

            col = Collection(name=collection_name)

            data = self._build_insert_data(vectors, payloads, ids)
            col.insert(data)
            col.flush()

            logger.info("Milvus: 插入 %d vectors → %s", len(ids), collection_name)
            return ids

        except Exception as e:
            logger.error("Milvus 插入失败: %s", e)
            raise

    def delete(
        self,
        collection_name: str,
        ids: List[str],
        **kwargs,
    ) -> int:
        """按 ID 删除"""
        try:
            from pymilvus import Collection

            col = Collection(name=collection_name)
            expr = f'id in {ids}'
            col.delete(expr)
            logger.info("Milvus: 删除 %d vectors → %s", len(ids), collection_name)
            return len(ids)
        except Exception as e:
            logger.error("Milvus 删除失败: %s", e)
            return 0

    def delete_by_filter(
        self,
        collection_name: str,
        filter_expr: str,
        **kwargs,
    ) -> int:
        """按条件删除"""
        try:
            from pymilvus import Collection

            col = Collection(name=collection_name)
            # 先查询计数
            results = col.query(expr=filter_expr, output_fields=["id"])
            count = len(results)
            if count > 0:
                col.delete(filter_expr)
            logger.info("Milvus: 删除 %d docs → %s (filter=%s)", count, collection_name, filter_expr)
            return count
        except Exception as e:
            logger.error("Milvus 条件删除失败: %s", e)
            return 0

    # ---- 搜索 ----

    def search(
        self,
        collection_name: str,
        query_vector: List[float],
        top_k: int = 10,
        filter_expr: Optional[str] = None,
        output_fields: Optional[List[str]] = None,
        **kwargs,
    ) -> List[Dict[str, Any]]:
        """向量搜索 (委托给 MilvusSearch)"""
        from rag.vectorstore.milvus.search import MilvusSearch
        return MilvusSearch.search(
            collection_name=collection_name,
            query_vector=query_vector,
            top_k=top_k,
            filter_expr=filter_expr,
            output_fields=output_fields,
            **kwargs,
        )

    # ---- 内部 ----

    @staticmethod
    def _build_insert_data(
        vectors: List[List[float]],
        payloads: List[Dict[str, Any]],
        ids: List[str],
    ) -> Dict[str, list]:
        """构建插入数据结构"""
        import json
        import time

        return {
            "id": ids,
            "vector": vectors,
            "content": [p.get("content", "")[:65535] for p in payloads],
            "document_id": [p.get("document_id", "") for p in payloads],
            "metadata": [
                json.dumps(p.get("metadata", {}), ensure_ascii=False)
                for p in payloads
            ],
            "created_at": [int(time.time())] * len(ids),
        }
