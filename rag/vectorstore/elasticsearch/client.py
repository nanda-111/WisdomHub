"""
WisdomHub — Elasticsearch Client

封装 elasticsearch-py 连接管理。

支持:
- ES 7.x / 8.x
- 降级模式 (ES 不可用不崩溃)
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


class ESClient:
    """
    Elasticsearch 客户端。

    封装 elasticsearch-py 连接。

    用法:
        client = ESClient(host="localhost", port=9200)
        client.connect()
        print(client.health_check())
        client.disconnect()
    """

    def __init__(
        self,
        host: str = "localhost",
        port: int = 9200,
        scheme: str = "http",
        username: str = "",
        password: str = "",
        timeout: float = 30.0,
        config: Optional[Any] = None,
    ):
        self.host = host
        self.port = port
        self.scheme = scheme
        self.username = username
        self.password = password
        self.timeout = timeout
        self.config = config
        self._es = None
        self._connected = False

    def connect(self, **kwargs) -> bool:
        """建立 ES 连接"""
        try:
            from elasticsearch import Elasticsearch

            hosts = [{
                "host": kwargs.get("host", self.host),
                "port": kwargs.get("port", self.port),
                "scheme": kwargs.get("scheme", self.scheme),
            }]

            es_kwargs = {
                "hosts": hosts,
                "request_timeout": kwargs.get("timeout", self.timeout),
            }

            user = kwargs.get("username", self.username)
            pwd = kwargs.get("password", self.password)
            if user and pwd:
                es_kwargs["basic_auth"] = (user, pwd)

            self._es = Elasticsearch(**es_kwargs)
            self._connected = self._es.ping()

            if self._connected:
                logger.info("ES 已连接: %s:%s", self.host, self.port)
            else:
                logger.warning("ES ping 失败: %s:%s", self.host, self.port)

            return self._connected

        except ImportError:
            logger.warning("elasticsearch 未安装。pip install elasticsearch")
            return False
        except Exception as e:
            logger.error("ES 连接失败: %s", e)
            self._connected = False
            return False

    def disconnect(self) -> None:
        """断开连接"""
        if self._es:
            try:
                self._es.close()
            except Exception:
                pass
        self._es = None
        self._connected = False

    @property
    def es(self):
        """获取 ES 客户端实例"""
        if not self._es:
            self.connect()
        return self._es

    def is_connected(self) -> bool:
        return self._connected

    def health_check(self) -> Dict[str, Any]:
        """健康检查"""
        if not self._es:
            self.connect()

        if not self._es:
            return {"status": "unavailable", "error": "ES client not initialized"}

        try:
            health = self._es.cluster.health()
            return {
                "status": health.get("status", "unknown"),
                "cluster": health.get("cluster_name", ""),
                "nodes": health.get("number_of_nodes", 0),
            }
        except Exception as e:
            return {"status": "unhealthy", "error": str(e)}
