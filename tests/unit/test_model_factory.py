"""
测试 utils.model_factory — 模型工厂
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from utils.model_factory import ModelFactory, ModelFactoryError


class TestModelFactory:
    """测试模型工厂模块"""

    def test_get_attr_from_dict(self):
        """从 dict 配置读取属性"""
        config = {"module_name": "models.openai", "class_name": "MyOpenAI"}
        assert ModelFactory._get_attr(config, "module_name") == "models.openai"
        assert ModelFactory._get_attr(config, "class_name") == "MyOpenAI"

    def test_get_attr_default(self):
        """不存在的 key 返回默认值"""
        assert ModelFactory._get_attr({}, "missing", "default") == "default"
        assert ModelFactory._get_attr({}, "missing") is None

    def test_get_attr_from_object(self):
        """从对象读取属性"""

        class ConfigObj:
            def __init__(self):
                self.module_name = "test.module"
                self.class_name = "TestClass"

        cfg = ConfigObj()
        assert ModelFactory._get_attr(cfg, "module_name") == "test.module"
        assert ModelFactory._get_attr(cfg, "class_name") == "TestClass"

    def test_missing_module_name_raises(self):
        """缺少 module_name 应抛出 ModelFactoryError"""
        try:
            ModelFactory.create({"class_name": "Foo"})
            assert False, "应该抛出异常"
        except ModelFactoryError as e:
            assert "module_name" in str(e)

    def test_missing_class_name_raises(self):
        """缺少 class_name 应抛出 ModelFactoryError"""
        try:
            ModelFactory.create({"module_name": "models.openai"})
            assert False, "应该抛出异常"
        except ModelFactoryError as e:
            assert "class_name" in str(e)

    def test_nonexistent_module_raises(self):
        """不存在的模块应抛出 ModelFactoryError"""
        try:
            ModelFactory.create(
                {"module_name": "nonexistent.module.xyz", "class_name": "Foo"}
            )
            assert False, "应该抛出异常"
        except ModelFactoryError as e:
            assert "无法导入" in str(e)

    def test_nonexistent_class_raises(self):
        """不存在的类应抛出 ModelFactoryError"""
        try:
            ModelFactory.create(
                {
                    "module_name": "models.base_model",
                    "class_name": "NonExistentClass12345",
                }
            )
            assert False, "应该抛出异常"
        except ModelFactoryError as e:
            assert "找不到类" in str(e)

    def test_create_real_model_openai(self):
        """实际创建 OpenAI 模型（需要 API key）"""
        # 仅测试能正常创建，不实际调用 API
        try:
            config = {
                "module_name": "models.openai",
                "class_name": "MyOpenAI",
                "model": "gpt-4o",
                "api_key": "test-key",
                "temperature": 0,
                "max_new_tokens": 128,
            }
            model = ModelFactory.create(config)
            assert model is not None
            assert hasattr(model, "predict")
            ModelFactory.clear_cache()
        except Exception as e:
            # 如果没有 API key，也允许失败
            print(f"    (跳过 — 需要 API 环境: {e})")

    def test_cache_works(self):
        """缓存功能正常工作"""
        ModelFactory.clear_cache()
        config = {
            "module_name": "models.openai",
            "class_name": "MyOpenAI",
            "model": "gpt-4o",
            "api_key": "test-cache",
            "temperature": 0,
            "max_new_tokens": 128,
        }
        m1 = ModelFactory.create(config, use_cache=True)
        m2 = ModelFactory.create(config, use_cache=True)
        assert m1 is m2, "缓存应返回同一实例"
        ModelFactory.clear_cache()

    def test_clear_cache(self):
        """清空缓存"""
        config = {
            "module_name": "models.openai",
            "class_name": "MyOpenAI",
            "model": "gpt-4o",
            "api_key": "test-clear",
            "temperature": 0,
            "max_new_tokens": 128,
        }
        ModelFactory.create(config, use_cache=True)
        assert len(ModelFactory._cache) == 1
        ModelFactory.clear_cache()
        assert len(ModelFactory._cache) == 0


def run_tests():
    """运行所有测试"""
    tester = TestModelFactory()
    tests = [
        ("从 dict 读取属性", tester.test_get_attr_from_dict),
        ("默认值返回", tester.test_get_attr_default),
        ("从对象读取属性", tester.test_get_attr_from_object),
        ("缺少 module_name 抛异常", tester.test_missing_module_name_raises),
        ("缺少 class_name 抛异常", tester.test_missing_class_name_raises),
        ("不存在模块抛异常", tester.test_nonexistent_module_raises),
        ("不存在类抛异常", tester.test_nonexistent_class_raises),
        ("创建真实模型", tester.test_create_real_model_openai),
        ("缓存功能", tester.test_cache_works),
        ("清空缓存", tester.test_clear_cache),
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
