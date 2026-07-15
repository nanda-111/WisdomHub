"""
WisdomHub — JWT Authentication Handler

用法:
    token = create_token(user_id="user_1", role="admin")
    payload = verify_token(token)
"""

import hashlib
import hmac
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, Optional

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from utils.logger import get_logger

logger = get_logger(__name__)

# 默认密钥（生产环境应从环境变量读取）
import os
_DEFAULT_JWT_SECRET = "wisdomhub-dev-change-in-production"
DEFAULT_SECRET = os.environ.get("WISDOMHUB_JWT_SECRET", _DEFAULT_JWT_SECRET)
DEFAULT_EXPIRY = 3600 * 24  # 24 小时


class JWTHandler:
    """
    简化 JWT 处理器（HMAC-SHA256 签名）。

    不依赖 PyJWT 库 — 纯标准库实现。
    未来可切换为 python-jose 或 PyJWT。
    """

    @staticmethod
    def _b64_encode(data: bytes) -> str:
        import base64
        return base64.urlsafe_b64encode(data).rstrip(b"=").decode()

    @staticmethod
    def _b64_decode(data: str) -> bytes:
        import base64
        padding = 4 - len(data) % 4
        if padding != 4:
            data += "=" * padding
        return base64.urlsafe_b64decode(data)

    @staticmethod
    def create_token(
        user_id: str,
        role: str = "user",
        secret: str = DEFAULT_SECRET,
        expiry: int = DEFAULT_EXPIRY,
        extra_claims: Optional[Dict[str, Any]] = None,
    ) -> str:
        """
        创建 JWT Token。

        Args:
            user_id: 用户 ID
            role:    角色 (user/admin)
            secret:  签名密钥
            expiry:  过期时间（秒）
            extra_claims: 额外声明

        Returns:
            JWT token 字符串
        """
        header = {"alg": "HS256", "typ": "JWT"}
        payload = {
            "sub": user_id,
            "role": role,
            "iat": int(time.time()),
            "exp": int(time.time()) + expiry,
        }
        if extra_claims:
            payload.update(extra_claims)

        header_b64 = JWTHandler._b64_encode(json.dumps(header).encode())
        payload_b64 = JWTHandler._b64_encode(json.dumps(payload).encode())

        signing_input = f"{header_b64}.{payload_b64}"
        signature = hmac.new(
            secret.encode(), signing_input.encode(), hashlib.sha256
        ).digest()
        sig_b64 = JWTHandler._b64_encode(signature)

        return f"{signing_input}.{sig_b64}"

    @staticmethod
    def verify_token(token: str, secret: str = DEFAULT_SECRET) -> Optional[Dict[str, Any]]:
        """
        验证 JWT Token。

        Args:
            token:  JWT 字符串
            secret: 签名密钥

        Returns:
            payload dict 或 None（验证失败）
        """
        try:
            parts = token.split(".")
            if len(parts) != 3:
                return None

            header_b64, payload_b64, sig_b64 = parts

            # 验证签名
            signing_input = f"{header_b64}.{payload_b64}"
            expected_sig = hmac.new(
                secret.encode(), signing_input.encode(), hashlib.sha256
            ).digest()
            actual_sig = JWTHandler._b64_decode(sig_b64)

            if not hmac.compare_digest(expected_sig, actual_sig):
                logger.warning("JWT 签名验证失败")
                return None

            # 解析 payload
            payload = json.loads(JWTHandler._b64_decode(payload_b64))

            # 检查过期
            if payload.get("exp", 0) < time.time():
                logger.warning("JWT 已过期")
                return None

            return payload

        except Exception as e:
            logger.error("JWT 验证异常: %s", e)
            return None


# ---- Convenience functions ----

def create_token(user_id: str, **kwargs) -> str:
    return JWTHandler.create_token(user_id, **kwargs)


def verify_token(token: str) -> Optional[Dict[str, Any]]:
    return JWTHandler.verify_token(token)


def get_current_user(token: str) -> Optional[Dict[str, Any]]:
    """从 token 获取当前用户信息"""
    return JWTHandler.verify_token(token)
