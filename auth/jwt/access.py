"""
WisdomHub — Access Token (15 min expiry)
"""

import hashlib, hmac, json, os, sys, time
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from utils.logger import get_logger
logger = get_logger(__name__)

from auth.jwt_handler import DEFAULT_SECRET as JWT_SECRET
ACCESS_EXPIRY = int(os.environ.get("WISDOMHUB_ACCESS_EXPIRY", "900"))  # 15 min


def create_access_token(user_id: str, role: str = "user", **extra) -> str:
    """创建 Access Token"""
    from auth.jwt_handler import JWTHandler
    return JWTHandler.create_token(
        user_id=user_id, role=role, secret=JWT_SECRET,
        expiry=ACCESS_EXPIRY, extra_claims={"token_type": "access", **extra},
    )


def verify_access_token(token: str) -> dict | None:
    """验证 Access Token"""
    from auth.jwt_handler import JWTHandler
    payload = JWTHandler.verify_token(token, secret=JWT_SECRET)
    if payload and payload.get("token_type") == "access":
        return payload
    return None
