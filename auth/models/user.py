"""
WisdomHub — RBAC Models (User / Role / Permission)
"""

from dataclasses import dataclass, field
from enum import Enum
from typing import List, Set


class Permission(str, Enum):
    """权限枚举"""
    CHAT_SEND = "chat:send"
    DOCUMENT_UPLOAD = "document:upload"
    DOCUMENT_INDEX = "document:index"
    TASK_READ = "task:read"
    TASK_CREATE = "task:create"
    ADMIN_MANAGE_USERS = "admin:manage_users"
    ADMIN_VIEW_METRICS = "admin:view_metrics"


class Role(str, Enum):
    """预定义角色"""
    ADMIN = "admin"
    USER = "user"
    VIEWER = "viewer"


# 角色 → 权限映射
ROLE_PERMISSIONS: dict = {
    Role.ADMIN: {
        Permission.CHAT_SEND, Permission.DOCUMENT_UPLOAD, Permission.DOCUMENT_INDEX,
        Permission.TASK_READ, Permission.TASK_CREATE,
        Permission.ADMIN_MANAGE_USERS, Permission.ADMIN_VIEW_METRICS,
    },
    Role.USER: {
        Permission.CHAT_SEND, Permission.DOCUMENT_UPLOAD, Permission.DOCUMENT_INDEX,
        Permission.TASK_READ, Permission.TASK_CREATE,
    },
    Role.VIEWER: {
        Permission.TASK_READ,
    },
}


@dataclass
class User:
    """用户模型"""
    user_id: str
    username: str = ""
    role: Role = Role.USER
    extra_permissions: Set[Permission] = field(default_factory=set)
    metadata: dict = field(default_factory=dict)

    def has_permission(self, permission: Permission) -> bool:
        """检查用户是否有某个权限"""
        if permission in self.extra_permissions:
            return True
        role_perms = ROLE_PERMISSIONS.get(self.role, set())
        return permission in role_perms

    def has_role(self, role: Role) -> bool:
        return self.role == role

    def is_admin(self) -> bool:
        return self.role == Role.ADMIN

    def to_dict(self) -> dict:
        return {
            "user_id": self.user_id,
            "username": self.username,
            "role": self.role.value,
            "permissions": [p.value for p in self.get_all_permissions()],
        }

    def get_all_permissions(self) -> Set[Permission]:
        role_perms = ROLE_PERMISSIONS.get(self.role, set())
        return role_perms | self.extra_permissions

    @classmethod
    def from_token_payload(cls, payload: dict) -> "User":
        return cls(
            user_id=payload.get("sub", ""),
            username=payload.get("username", ""),
            role=Role(payload.get("role", "user")),
        )
