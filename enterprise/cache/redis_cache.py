"""
WisdomHub — Redis Cache System

缓存策略:
- Query Cache:  相同查询直接返回缓存结果
- Embedding Cache: 相同文本复用 Embedding
- Session Cache: 对话状态持久化

TTL:
- Query:     300s (5 分钟)
- Embedding: 86400s (24 小时，不变)
- Session:   3600s (1 小时)

Fallback: Redis 不可用 → 内存 dict (降级)
"""

from __future__ import annotations

import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, Optional

_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from utils.logger import get_logger

logger = get_logger(__name__)


class CacheBackend:
    """缓存后端抽象"""

    def get(self, key: str) -> Optional[Any]: ...
    def set(self, key: str, value: Any, ttl: int = 300) -> None: ...
    def delete(self, key: str) -> None: ...
    def exists(self, key: str) -> bool: ...


class MemoryCache(CacheBackend):
    """内存缓存 (降级模式)"""

    def __init__(self):
        self._store: Dict[str, tuple] = {}

    def get(self, key: str) -> Optional[Any]:
        entry = self._store.get(key)
        if entry:
            value, expires = entry
            if time.time() < expires:
                return value
            del self._store[key]
        return None

    def set(self, key: str, value: Any, ttl: int = 300) -> None:
        self._store[key] = (value, time.time() + ttl)

    def delete(self, key: str) -> None:
        self._store.pop(key, None)

    def exists(self, key: str) -> bool:
        return self.get(key) is not None


class RedisCache(CacheBackend):
    """Redis 缓存"""

    def __init__(self, redis_url: str = "redis://localhost:6379/0"):
        self.redis_url = redis_url
        self._redis = None

    def _connect(self):
        if self._redis: return self._redis
        try:
            import redis
            self._redis = redis.from_url(self.redis_url)
            self._redis.ping()
        except Exception as e:
            logger.debug("Redis 不可用: %s", e)
            self._redis = None
        return self._redis

    def get(self, key: str) -> Optional[Any]:
        r = self._connect()
        if not r: return None
        try:
            val = r.get(key)
            return json.loads(val) if val else None
        except Exception:
            return None

    def set(self, key: str, value: Any, ttl: int = 300) -> None:
        r = self._connect()
        if r:
            try:
                r.setex(key, ttl, json.dumps(value, ensure_ascii=False))
            except Exception:
                pass

    def delete(self, key: str) -> None:
        r = self._connect()
        if r: r.delete(key)

    def exists(self, key: str) -> bool:
        r = self._connect()
        return bool(r and r.exists(key))


class CacheService:
    """
    统一缓存服务。

    自动选择 Redis → Memory fallback。

    用法:
        cache = CacheService()

        # Query Cache
        cached = cache.get_query("what is AI?")
        if cached:
            return cached
        result = do_search("what is AI?")
        cache.set_query("what is AI?", result)

        # Embedding Cache
        vec = cache.get_embedding("hello world")
        if not vec:
            vec = embedding.encode("hello world")
            cache.set_embedding("hello world", vec)
    """

    # 缓存前缀
    PREFIX_QUERY = "wh:query:"
    PREFIX_EMBEDDING = "wh:emb:"
    PREFIX_SESSION = "wh:session:"

    # TTL
    TTL_QUERY = 300
    TTL_EMBEDDING = 86400
    TTL_SESSION = 3600

    def __init__(self, redis_url: str = "redis://localhost:6379/0"):
        redis_cache = RedisCache(redis_url)
        # 简单检测: Redis 可用则用 Redis
        self._backend: CacheBackend = redis_cache if redis_cache._connect() else MemoryCache()
        logger.info("CacheService: 使用 %s", type(self._backend).__name__)

    # ── Query Cache ──

    def get_query(self, query: str, tenant_id: str = "") -> Optional[Any]:
        key = self._query_key(query, tenant_id)
        return self._backend.get(key)

    def set_query(self, query: str, result: Any, tenant_id: str = "") -> None:
        key = self._query_key(query, tenant_id)
        self._backend.set(key, result, self.TTL_QUERY)

    # ── Embedding Cache ──

    def get_embedding(self, text: str) -> Optional[Any]:
        key = self._emb_key(text)
        return self._backend.get(key)

    def set_embedding(self, text: str, vector: Any) -> None:
        key = self._emb_key(text)
        self._backend.set(key, vector, self.TTL_EMBEDDING)

    # ── Session Cache ──

    def get_session(self, session_id: str) -> Optional[dict]:
        return self._backend.get(f"{self.PREFIX_SESSION}{session_id}")

    def set_session(self, session_id: str, data: dict) -> None:
        self._backend.set(f"{self.PREFIX_SESSION}{session_id}", data, self.TTL_SESSION)

    # ── Hash Keys ──

    @staticmethod
    def _query_key(query: str, tenant_id: str = "") -> str:
        h = hashlib.md5(f"{tenant_id}:{query.strip().lower()}".encode()).hexdigest()[:16]
        return f"{CacheService.PREFIX_QUERY}{h}"

    @staticmethod
    def _emb_key(text: str) -> str:
        h = hashlib.md5(text.strip().encode()).hexdigest()[:16]
        return f"{CacheService.PREFIX_EMBEDDING}{h}"
