"""
WisdomHub — Password Hashing (bcrypt)

如果 bcrypt 不可用 → fallback to hashlib PBKDF2
"""

import hashlib, os, secrets, sys
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from utils.logger import get_logger
logger = get_logger(__name__)

# Try bcrypt first
try:
    import bcrypt
    BCRYPT_AVAILABLE = True
except ImportError:
    BCRYPT_AVAILABLE = False
    logger.info("bcrypt not installed, using PBKDF2 fallback")


def hash_password(password: str) -> str:
    """Hash a password"""
    if BCRYPT_AVAILABLE:
        return bcrypt.hashpw(password.encode(), bcrypt.gensalt()).decode()
    # PBKDF2 fallback
    salt = secrets.token_hex(16)
    dk = hashlib.pbkdf2_hmac("sha256", password.encode(), salt.encode(), 100000)
    return f"pbkdf2:sha256:100000${salt}${dk.hex()}"


def verify_password(password: str, password_hash: str) -> bool:
    """Verify a password against its hash"""
    if password_hash.startswith("pbkdf2:"):
        _, _, iterations, rest = password_hash.split("$", 3)
        salt, stored = rest.split("$")
        dk = hashlib.pbkdf2_hmac("sha256", password.encode(), salt.encode(), int(iterations))
        return hmac.compare_digest(dk.hex().encode(), stored.encode())
    if BCRYPT_AVAILABLE:
        return bcrypt.checkpw(password.encode(), password_hash.encode())
    logger.error("No password hashing backend available")
    return False
