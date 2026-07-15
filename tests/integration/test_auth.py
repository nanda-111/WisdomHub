"""
Integration: Auth Pipeline (JWT Access/Refresh/Blacklist + Password)
"""

import sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from auth.jwt.access import create_access_token, verify_access_token
from auth.jwt.refresh import create_refresh_token, verify_refresh_token, refresh_access_token
from auth.jwt.blacklist import revoke_token, is_token_revoked
from auth.password import hash_password, verify_password
from auth.models.user import User, Role, Permission


class TestAuthIntegration:
    def test_access_refresh_flow(self):
        # 1. Login → access + refresh
        access = create_access_token("user_x", role="admin")
        refresh = create_refresh_token("user_x", role="admin")
        assert verify_access_token(access) is not None
        assert verify_refresh_token(refresh) is not None

        # 2. Refresh access
        new_access = refresh_access_token(refresh)
        assert new_access is not None
        assert verify_access_token(new_access) is not None

        # 3. Logout → revoke refresh
        revoke_token(refresh)
        assert is_token_revoked(refresh)
        assert verify_refresh_token(refresh) is None  # rejected

    def test_password_flow(self):
        pw = "SecureP@ss123!"
        hashed = hash_password(pw)
        assert hashed != pw
        assert verify_password(pw, hashed)
        assert not verify_password("WrongPassword", hashed)

    def test_rbac_integration(self):
        u = User(user_id="u1", username="alice", role=Role.ADMIN)
        assert u.has_permission(Permission.CHAT_SEND)
        assert u.has_permission(Permission.ADMIN_MANAGE_USERS)

        v = User(user_id="v1", role=Role.VIEWER)
        assert not v.has_permission(Permission.CHAT_SEND)
        assert v.has_permission(Permission.TASK_READ)


def run():
    t = TestAuthIntegration()
    tests = [("access_refresh_flow", t.test_access_refresh_flow), ("password_flow", t.test_password_flow), ("rbac", t.test_rbac_integration)]
    passed = 0
    for name, fn in tests:
        try: fn(); print(f"  [OK] {name}"); passed += 1
        except Exception as e: print(f"  [FAIL] {name}: {e}")
    print(f"  Total: {passed}/{len(tests)}")
    return passed == len(tests)


if __name__ == "__main__":
    exit(0 if run() else 1)
