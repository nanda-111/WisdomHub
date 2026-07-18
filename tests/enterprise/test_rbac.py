"""
测试: RBAC + Tenant
"""

import sys
from pathlib import Path
_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_PROJECT_ROOT) not in sys.path: sys.path.insert(0, str(_PROJECT_ROOT))


class TestRBAC:
    def test_admin_all_permissions(self):
        from enterprise.permission.rbac import User, Role, Permission, RBACService
        user = User(user_id="u1", role=Role.ADMIN, tenant_id="t1")
        rbac = RBACService()
        assert rbac.can(user, Permission.ADMIN_USERS)
        assert rbac.can(user, Permission.DOCUMENT_DELETE)
        assert rbac.can(user, Permission.CHAT_SEND)

    def test_viewer_limited(self):
        from enterprise.permission.rbac import User, Role, Permission, RBACService
        user = User(user_id="u2", role=Role.VIEWER, tenant_id="t1")
        rbac = RBACService()
        assert rbac.can(user, Permission.CHAT_SEND)
        assert rbac.can(user, Permission.TASK_READ)
        assert not rbac.can(user, Permission.DOCUMENT_DELETE)
        assert not rbac.can(user, Permission.ADMIN_USERS)

    def test_cross_tenant_blocked(self):
        from enterprise.permission.rbac import User, Role, Permission, RBACService
        from enterprise.permission.rbac import Permission as P
        user = User(user_id="u3", role=Role.EDITOR, tenant_id="t1")
        rbac = RBACService()
        # 同租户可以
        assert rbac.can(user, P.CHAT_SEND, resource_tenant_id="t1")
        # 跨租户拒绝
        assert not rbac.can(user, P.CHAT_SEND, resource_tenant_id="t2")

    def test_inactive_user(self):
        from enterprise.permission.rbac import User, Role, Permission, RBACService
        user = User(user_id="u4", role=Role.ADMIN, tenant_id="t1", is_active=False)
        rbac = RBACService()
        assert not rbac.can(user, Permission.CHAT_SEND)

    def test_require_permission(self):
        from enterprise.permission.rbac import User, Role, Permission, RBACService
        import pytest
        user = User(user_id="u5", role=Role.VIEWER, tenant_id="t1")
        rbac = RBACService()
        with pytest.raises(PermissionError):
            rbac.require(user, Permission.ADMIN_USERS)

    def test_role_permissions_complete(self):
        from enterprise.permission.rbac import Role, ROLE_PERMISSIONS
        for role in Role:
            assert len(ROLE_PERMISSIONS[role]) > 0

    def test_editor_permissions(self):
        from enterprise.permission.rbac import User, Role, Permission, RBACService
        user = User(user_id="u6", role=Role.EDITOR, tenant_id="t1")
        rbac = RBACService()
        assert rbac.can(user, Permission.CHAT_SEND)
        assert rbac.can(user, Permission.DOCUMENT_UPLOAD)
        assert not rbac.can(user, Permission.DOCUMENT_DELETE)

    def test_knowledge_admin(self):
        from enterprise.permission.rbac import User, Role, Permission, RBACService
        user = User(user_id="u7", role=Role.KNOWLEDGE_ADMIN, tenant_id="t1")
        rbac = RBACService()
        assert rbac.can(user, Permission.KB_CREATE)
        assert rbac.can(user, Permission.DOCUMENT_DELETE)
        assert not rbac.can(user, Permission.ADMIN_USERS)


class TestTenant:
    def test_create_tenant(self):
        from enterprise.tenant.tenant_service import TenantService
        svc = TenantService()
        t = svc.create_tenant("Acme Corp", "owner_1")
        assert t.name == "Acme Corp"
        assert t.is_active()

    def test_build_filter(self):
        from enterprise.tenant.tenant_service import TenantService
        svc = TenantService()
        expr = svc.build_filter("tenant_abc")
        assert "tenant_abc" in expr

    def test_suspend_tenant(self):
        from enterprise.tenant.tenant_service import TenantService
        svc = TenantService()
        t = svc.create_tenant("Test", "u1")
        svc.suspend_tenant(t.id)
        assert not t.is_active()

    def test_filter_documents(self):
        from enterprise.tenant.tenant_service import TenantService
        svc = TenantService()
        docs = [
            {"id": "1", "tenant_id": "t1"},
            {"id": "2", "tenant_id": "t2"},
            {"id": "3", "tenant_id": "t1"},
        ]
        filtered = svc.filter_documents(docs, "t1")
        assert len(filtered) == 2
