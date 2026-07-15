"""
WisdomHub — Refresh Token (7 day expiry)
"""

import json, os, sys, time
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from utils.logger import get_logger
logger = get_logger(__name__)

from auth.jwt_handler import DEFAULT_SECRET as JWT_SECRET
REFRESH_EXPIRY = int(os.environ.get("WISDOMHUB_REFRESH_EXPIRY", "604800"))  # 7 days


def create_refresh_token(user_id: str, role: str = "user") -> str:
    """创建 Refresh Token"""
    from auth.jwt_handler import JWTHandler
    return JWTHandler.create_token(
        user_id=user_id, role=role, secret=JWT_SECRET,
        expiry=REFRESH_EXPIRY, extra_claims={"token_type": "refresh"},
    )


def verify_refresh_token(token: str) -> dict | None:
    """验证 Refresh Token"""
    from auth.jwt_handler import JWTHandler
    payload = JWTHandler.verify_token(token, secret=JWT_SECRET)
    if payload and payload.get("token_type") == "refresh":
        # Check blacklist
        from auth.jwt.blacklist import is_token_revoked
        if is_token_revoked(token):
            logger.warning("Refresh token is revoked")
            return None
        return payload
    return None


def refresh_access_token(refresh_token: str) -> str | None:
    """用 Refresh Token 换取新的 Access Token"""
    payload = verify_refresh_token(refresh_token)
    if not payload:
        return None
    from auth.jwt.access import create_access_token
    return create_access_token(
        user_id=payload["sub"], role=payload.get("role", "user"),
    )
