"""
WisdomHub — Security Configuration
"""

import os
from dataclasses import dataclass, field


@dataclass
class SecurityConfig:
    jwt_secret: str = field(default_factory=lambda: os.environ.get("WISDOMHUB_JWT_SECRET", "wisdomhub-dev-change-in-production"))
    access_token_expiry: int = int(os.environ.get("WISDOMHUB_ACCESS_EXPIRY", "900"))
    refresh_token_expiry: int = int(os.environ.get("WISDOMHUB_REFRESH_EXPIRY", "604800"))
    bcrypt_rounds: int = 12
    cors_origins: list = field(default_factory=lambda: os.environ.get("CORS_ORIGINS", "*").split(","))


@dataclass
class DatabaseConfig:
    url: str = field(default_factory=lambda: os.environ.get("DATABASE_URL", "sqlite:///./data/wisdomhub.db"))
    echo: bool = os.environ.get("SQL_ECHO", "").lower() == "true"
    pool_size: int = int(os.environ.get("DB_POOL_SIZE", "5"))


@dataclass
class LLMConfig:
    openai_api_key: str = field(default_factory=lambda: os.environ.get("WISDOMHUB_OPENAI_API_KEY", ""))
    openai_model: str = field(default_factory=lambda: os.environ.get("WISDOMHUB_OPENAI_MODEL", "gpt-4o"))
    default_provider: str = field(default_factory=lambda: os.environ.get("MODEL_PROVIDER", "openai"))
    max_tokens: int = 256
    temperature: float = 0.0
