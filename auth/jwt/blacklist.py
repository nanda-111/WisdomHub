"""
WisdomHub — Token Blacklist (logout support)
"""

import hashlib, sys, time
from pathlib import Path
from typing import Set

_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from utils.logger import get_logger
logger = get_logger(__name__)


class TokenBlacklist:
    """内存 Token 黑名单 (生产环境用 Redis)"""

    def __init__(self):
        self._blacklist: Set[str] = set()
        self._expiry: dict[str, float] = {}

    def add(self, token: str, ttl: int = 604800):
        """加入黑名单"""
        token_hash = hashlib.sha256(token.encode()).hexdigest()[:16]
        self._blacklist.add(token_hash)
        self._expiry[token_hash] = time.time() + ttl

    def is_revoked(self, token: str) -> bool:
        """检查是否已撤销"""
        token_hash = hashlib.sha256(token.encode()).hexdigest()[:16]
        if token_hash in self._blacklist:
            if time.time() < self._expiry.get(token_hash, 0):
                return True
            self._blacklist.discard(token_hash)
        return False

    def cleanup(self):
        """清理过期条目"""
        now = time.time()
        expired = [h for h, exp in self._expiry.items() if now >= exp]
        for h in expired:
            self._blacklist.discard(h)
            del self._expiry[h]


_blacklist = TokenBlacklist()


def revoke_token(token: str):
    _blacklist.add(token)


def is_token_revoked(token: str) -> bool:
    return _blacklist.is_revoked(token)
