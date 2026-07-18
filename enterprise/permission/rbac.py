"""
WisdomHub — RBAC Permission System

Role-Based Access Control.

Model:
    User → UserRole → Role → RolePermission → Permission → Resource

预定义角色:
- admin:           全部权限
- knowledge_admin: 知识库管理 (上传/索引/删除文档)
- editor:          编辑权限 (问答 + 文档上传)
- viewer:          只读权限 (问答)
"""

from __future__ import annotations

import sys
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Dict, List, Optional, Set

_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))


class Permission(str, Enum):
    """权限点"""
    # 对话
    CHAT_SEND = "chat:send"
    CHAT_HISTORY = "chat:history"

    # 文档
    DOCUMENT_UPLOAD = "document:upload"
    DOCUMENT_DELETE = "document:delete"
    DOCUMENT_INDEX = "document:index"

    # 知识库
    KB_CREATE = "kb:create"
    KB_DELETE = "kb:delete"
    KB_MANAGE = "kb:manage"

    # 任务
    TASK_READ = "task:read"
    TASK_CREATE = "task:create"
    TASK_CANCEL = "task:cancel"

    # 管理
    ADMIN_USERS = "admin:users"
    ADMIN_SYSTEM = "admin:system"
    ADMIN_METRICS = "admin:metrics"


class Role(str, Enum):
    """预定义角色"""
    ADMIN = "admin"
    KNOWLEDGE_ADMIN = "knowledge_admin"
    EDITOR = "editor"
    VIEWER = "viewer"


# 角色→权限 映射
ROLE_PERMISSIONS: Dict[Role, Set[Permission]] = {
    Role.ADMIN: {
        Permission.CHAT_SEND, Permission.CHAT_HISTORY,
        Permission.DOCUMENT_UPLOAD, Permission.DOCUMENT_DELETE, Permission.DOCUMENT_INDEX,
        Permission.KB_CREATE, Permission.KB_DELETE, Permission.KB_MANAGE,
        Permission.TASK_READ, Permission.TASK_CREATE, Permission.TASK_CANCEL,
        Permission.ADMIN_USERS, Permission.ADMIN_SYSTEM, Permission.ADMIN_METRICS,
    },
    Role.KNOWLEDGE_ADMIN: {
        Permission.CHAT_SEND, Permission.CHAT_HISTORY,
        Permission.DOCUMENT_UPLOAD, Permission.DOCUMENT_DELETE, Permission.DOCUMENT_INDEX,
        Permission.KB_CREATE, Permission.KB_DELETE, Permission.KB_MANAGE,
        Permission.TASK_READ, Permission.TASK_CREATE,
    },
    Role.EDITOR: {
        Permission.CHAT_SEND, Permission.CHAT_HISTORY,
        Permission.DOCUMENT_UPLOAD, Permission.DOCUMENT_INDEX,
        Permission.TASK_READ, Permission.TASK_CREATE,
    },
    Role.VIEWER: {
        Permission.CHAT_SEND,
        Permission.TASK_READ,
    },
}


@dataclass
class User:
    """用户模型 (权限增强)"""
    user_id: str
    username: str = ""
    tenant_id: str = ""
    role: Role = Role.VIEWER
    extra_permissions: Set[Permission] = field(default_factory=set)
    is_active: bool = True
    metadata: Dict[str, Any] = field(default_factory=dict)

    def has_permission(self, permission: Permission) -> bool:
        if permission in self.extra_permissions:
            return True
        return permission in ROLE_PERMISSIONS.get(self.role, set())

    def has_any_permission(self, *permissions: Permission) -> bool:
        return any(self.has_permission(p) for p in permissions)

    def has_all_permissions(self, *permissions: Permission) -> bool:
        return all(self.has_permission(p) for p in permissions)

    def is_admin(self) -> bool:
        return self.role == Role.ADMIN

    def get_all_permissions(self) -> Set[Permission]:
        return ROLE_PERMISSIONS.get(self.role, set()) | self.extra_permissions


class RBACService:
    """
    RBAC 权限服务。

    用法:
        rbac = RBACService()
        user = User(user_id="u1", role=Role.EDITOR, tenant_id="t1")
        if rbac.can(user, Permission.DOCUMENT_UPLOAD):
            # 允许上传
            pass
    """

    def can(self, user: User, permission: Permission, resource_tenant_id: str = "") -> bool:
        """
        检查用户权限。

        Args:
            user:               用户
            permission:         权限点
            resource_tenant_id: 资源租户 (跨租户拒绝)

        Returns:
            True 如果有权限
        """
        if not user.is_active:
            return False
        if not user.has_permission(permission):
            return False
        # 租户隔离: 只能访问自己租户的资源
        if resource_tenant_id and resource_tenant_id != user.tenant_id:
            return False
        return True

    def can_access_document(self, user: User, document: dict) -> bool:
        """检查文档访问权限"""
        doc_tenant = document.get("tenant_id", "")
        doc_kb = document.get("knowledge_base_id", "")
        return self.can(user, Permission.CHAT_SEND, doc_tenant)

    def require(self, user: User, permission: Permission):
        """断言权限 (无权限抛异常)"""
        if not self.can(user, permission):
            raise PermissionError(
                f"User '{user.user_id}' lacks permission: {permission.value}"
            )
