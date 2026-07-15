"""
测试 utils.logger — 统一日志系统
"""

import logging
import os
import sys
import tempfile
from pathlib import Path

# 确保项目根目录在 sys.path 中
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from utils.logger import get_logger, configure_logging


class TestLogger:
    """测试日志模块"""

    def test_get_logger_returns_logger(self):
        """get_logger 应返回 logging.Logger 实例"""
        logger = get_logger("test.module")
        assert isinstance(logger, logging.Logger)
        assert logger.name == "test.module"

    def test_logger_levels(self):
        """Logger 应支持 INFO/WARNING/ERROR 级别"""
        logger = get_logger("test.levels")
        logger.info("info test")
        logger.warning("warning test")
        logger.error("error test")
        # 不抛异常即可

    def test_configure_logging_to_file(self):
        """configure_logging 应支持写入文件"""
        import logging

        # 使用确定性路径而非 NamedTemporaryFile（避免 Windows 文件锁问题）
        log_path = os.path.join(tempfile.gettempdir(), f"wisdomhub_test_{os.getpid()}.log")

        try:
            configure_logging(log_level="DEBUG", log_file=log_path)
            logger = get_logger("test.file")
            logger.info("文件日志测试")

            # 关闭所有 handler 以释放文件锁
            root = logging.getLogger()
            for h in root.handlers[:]:
                h.close()
                root.removeHandler(h)

            # 验证文件中有内容
            with open(log_path, "r", encoding="utf-8") as f:
                content = f.read()
            assert "文件日志测试" in content, f"日志文件应包含测试消息，实际内容: {content}"
        finally:
            os.unlink(log_path)

    def test_get_logger_multiple_calls_same_instance(self):
        """同一名称多次调用 get_logger 应返回同一实例"""
        a = get_logger("test.same")
        b = get_logger("test.same")
        assert a is b

    def test_get_logger_different_names(self):
        """不同名称的 logger 应有层级关系"""
        parent = get_logger("test")
        child = get_logger("test.child")
        assert child.parent is parent


def run_tests():
    """运行所有测试"""
    tester = TestLogger()
    tests = [
        ("get_logger 返回 Logger 实例", tester.test_get_logger_returns_logger),
        ("支持 INFO/WARNING/ERROR", tester.test_logger_levels),
        ("configure_logging 写入文件", tester.test_configure_logging_to_file),
        ("同一名称返回同一实例", tester.test_get_logger_multiple_calls_same_instance),
        ("logger 层级关系", tester.test_get_logger_different_names),
    ]

    passed = 0
    for name, test_func in tests:
        try:
            test_func()
            print(f"  [OK] {name}")
            passed += 1
        except Exception as e:
            print(f"  [FAIL] {name}: {e}")

    print(f"\n  通过: {passed}/{len(tests)}")
    return passed == len(tests)


if __name__ == "__main__":
    success = run_tests()
    exit(0 if success else 1)
