"""
测试 auth/ — JWT Handler
"""

import sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent.parent))

from auth.jwt_handler import JWTHandler, create_token, verify_token


class TestJWTHandler:
    def test_create_and_verify(self):
        token = create_token("user_1", role="admin")
        assert token.count(".") == 2
        payload = verify_token(token)
        assert payload is not None
        assert payload["sub"] == "user_1"
        assert payload["role"] == "admin"

    def test_invalid_token(self):
        assert verify_token("invalid.token.here") is None
        assert verify_token("") is None
        assert verify_token("a.b") is None

    def test_expired_token(self):
        token = JWTHandler.create_token("u1", expiry=-1)  # 立即过期
        payload = verify_token(token)
        assert payload is None

    def test_wrong_secret(self):
        token = JWTHandler.create_token("u1", secret="secret-a")
        payload = JWTHandler.verify_token(token, secret="secret-b")
        assert payload is None

    def test_extra_claims(self):
        token = JWTHandler.create_token("u1", extra_claims={"org": "acme", "tier": "pro"})
        payload = verify_token(token)
        assert payload["org"] == "acme"
        assert payload["tier"] == "pro"


def run_tests():
    tester = TestJWTHandler()
    tests = [(n, getattr(tester, n)) for n in dir(tester) if n.startswith("test_")]
    passed = 0
    for name, func in tests:
        try:
            func()
            print(f"  [OK] {name}")
            passed += 1
        except Exception as e:
            print(f"  [FAIL] {name}: {e}")
    print(f"\n  Total: {passed}/{len(tests)}")
    return passed == len(tests)


if __name__ == "__main__":
    ok = run_tests()
    exit(0 if ok else 1)
