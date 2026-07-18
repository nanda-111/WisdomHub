"""
WisdomHub — Multi-Tenant Service

多租户架构: 数据隔离 + 权限隔离。

所有核心数据增加 tenant_id:
- User / Document / Chunk / Conversation / AgentTrace

检索时自动过滤 tenant_id，禁止跨租户查询。
"""

from __future__ import annotations

import sys
import uuid
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from pathlib import Path
from typing import Any, Dict, List, Optional

_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from utils.logger import get_logger

logger = get_logger(__name__)


class TenantStatus(str, Enum):
    ACTIVE = "active"
    SUSPENDED = "suspended"
    DELETED = "deleted"


@dataclass
class Tenant:
    """租户模型"""
    id: str = field(default_factory=lambda: f"tenant_{uuid.uuid4().hex[:12]}")
    name: str = ""
    status: TenantStatus = TenantStatus.ACTIVE
    owner_id: str = ""
    max_users: int = 100
    max_documents: int = 10000
    max_storage_gb: float = 10.0
    created_at: str = field(default_factory=lambda: datetime.now().isoformat())
    metadata: Dict[str, Any] = field(default_factory=dict)

    def is_active(self) -> bool:
        return self.status == TenantStatus.ACTIVE

    def to_dict(self) -> dict:
        return {
            "id": self.id, "name": self.name, "status": self.status.value,
            "owner_id": self.owner_id, "max_users": self.max_users,
            "created_at": self.created_at,
        }


class TenantService:
    """
    多租户服务。

    职责:
    - 租户 CRUD
    - 租户状态管理
    - 数据隔离过滤

    用法:
        service = TenantService()
        tenant = service.create_tenant(name="Acme Corp", owner_id="user_1")
        filter_expr = service.build_filter(tenant.id)
        # → 'tenant_id == "tenant_xxx"'
    """

    def __init__(self):
        self._tenants: Dict[str, Tenant] = {}

    def create_tenant(self, name: str, owner_id: str, **kwargs) -> Tenant:
        tenant = Tenant(name=name, owner_id=owner_id, **kwargs)
        self._tenants[tenant.id] = tenant
        logger.info("Tenant 已创建: %s (%s)", name, tenant.id)
        return tenant

    def get_tenant(self, tenant_id: str) -> Optional[Tenant]:
        return self._tenants.get(tenant_id)

    def suspend_tenant(self, tenant_id: str) -> bool:
        t = self._tenants.get(tenant_id)
        if t:
            t.status = TenantStatus.SUSPENDED
            return True
        return False

    def build_filter(self, tenant_id: str) -> str:
        """
        构建 Milvus/ES 过滤表达式。

        Args:
            tenant_id: 租户 ID

        Returns:
            过滤表达式 (如 'tenant_id == "xxx"')
        """
        return f'tenant_id == "{tenant_id}"'

    def annotate_payload(self, payload: dict, tenant_id: str) -> dict:
        """为数据添加 tenant_id"""
        payload["tenant_id"] = tenant_id
        return payload

    def filter_documents(self, documents: List[dict], tenant_id: str) -> List[dict]:
        """过滤文档列表 (只保留本租户数据)"""
        return [d for d in documents if d.get("tenant_id") == tenant_id]
