"""
测试 models/providers/ — Provider 初始化和接口契约

禁止: 真实 API 调用 / 加载大模型
策略: Mock 底层模型调用，只测试 Provider 适配层逻辑
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent.parent))

from models.interfaces.base_model import BaseLLMProvider
from models.interfaces.model_response import ModelResponse
from models.providers.openai_provider import OpenAIProvider
from models.providers.qwen_provider import QwenProvider
from models.providers.llama_provider import LlamaProvider


# ============================================================
# 测试配置对象
# ============================================================

class MockConfig:
    """模拟 OmegaConf 风格配置对象"""

    def __init__(self, **kwargs):
        for k, v in kwargs.items():
            setattr(self, k, v)


def make_openai_config():
    return MockConfig(
        module_name="models.openai",
        class_name="MyOpenAI",
        model="gpt-4o",
        api_key="sk-test-mock",
        temperature=0,
        max_new_tokens=256,
    )


def make_qwen_config():
    return MockConfig(
        module_name="models.qwen",
        class_name="Qwen2VL",
        model_id="Qwen/Qwen2-VL-7B-Instruct",
        max_new_tokens=256,
        temperature=0,
    )


def make_llama_config():
    return MockConfig(
        module_name="models.llama",
        class_name="Llama3",
        model_id="meta-llama/Meta-Llama-3.1-8B-Instruct",
        max_new_tokens=256,
    )


# ============================================================
# 测试
# ============================================================

class TestProviderTypes:
    """测试 Provider 继承关系"""

    def test_openai_is_base_provider(self):
        """OpenAIProvider 是 BaseLLMProvider 的子类"""
        assert issubclass(OpenAIProvider, BaseLLMProvider)

    def test_qwen_is_base_provider(self):
        assert issubclass(QwenProvider, BaseLLMProvider)

    def test_llama_is_base_provider(self):
        assert issubclass(LlamaProvider, BaseLLMProvider)


class TestProviderInit:
    """测试 Provider 初始化（不加载真实模型）"""

    def test_openai_init_no_model_load(self):
        """OpenAIProvider 初始化不自动加载模型（惰性）"""
        cfg = make_openai_config()
        p = OpenAIProvider(cfg)
        assert p._legacy_model is None  # 惰性初始化
        assert "gpt-4o" in p.model_name

    def test_qwen_init_no_model_load(self):
        cfg = make_qwen_config()
        p = QwenProvider(cfg)
        assert p._legacy_model is None
        assert "Qwen2-VL-7B-Instruct" in p.model_name

    def test_llama_init_no_model_load(self):
        cfg = make_llama_config()
        p = LlamaProvider(cfg)
        assert p._legacy_model is None
        assert "Meta-Llama" in p.model_name

    def test_provider_model_name(self):
        """每个 Provider 有描述性名称"""
        assert "OpenAI" in OpenAIProvider(make_openai_config()).model_name
        assert "Qwen" in QwenProvider(make_qwen_config()).model_name
        assert "Llama" in LlamaProvider(make_llama_config()).model_name


class TestProviderCfgAccess:
    """测试 Provider 的配置访问兼容性"""

    def test_get_cfg_from_omegaconf_style(self):
        """OmegaConf 属性访问风格"""
        cfg = make_openai_config()
        p = OpenAIProvider(cfg)
        assert p._get_cfg("model") == "gpt-4o"
        assert p._get_cfg("api_key") == "sk-test-mock"
        assert p._get_cfg("nonexistent", "default") == "default"

    def test_get_cfg_from_dict(self):
        """dict 风格配置"""
        p = OpenAIProvider({"model": "gpt-4o-mini", "api_key": "sk-dict-test"})
        assert p._get_cfg("model") == "gpt-4o-mini"
        assert p._get_cfg("api_key") == "sk-dict-test"


class TestProviderInterfaceContract:
    """测试 Provider 接口契约"""

    def test_all_providers_have_generate(self):
        """所有 Provider 都有 generate 方法"""
        for cls in [OpenAIProvider, QwenProvider, LlamaProvider]:
            assert hasattr(cls, "generate"), f"{cls.__name__} 缺少 generate"

    def test_all_providers_have_is_available(self):
        for cls in [OpenAIProvider, QwenProvider, LlamaProvider]:
            assert hasattr(cls, "is_available"), f"{cls.__name__} 缺少 is_available"

    def test_all_providers_have_cleanup(self):
        for cls in [OpenAIProvider, QwenProvider, LlamaProvider]:
            assert hasattr(cls, "cleanup"), f"{cls.__name__} 缺少 cleanup"

    def test_qwen_has_generate_with_image(self):
        """QwenProvider (Vision) 有 generate_with_image"""
        assert hasattr(QwenProvider, "generate_with_image")

    def test_llama_no_generate_with_image(self):
        """LlamaProvider 使用基类的 generate_with_image (抛 NotImplementedError)"""
        assert LlamaProvider.generate_with_image == BaseLLMProvider.generate_with_image


class TestProviderCleanup:
    """测试资源清理"""

    def test_cleanup_safe_before_model_loaded(self):
        """未加载模型时清理也不应报错"""
        p = OpenAIProvider(make_openai_config())
        p.cleanup()  # 不应抛异常

        p2 = QwenProvider(make_qwen_config())
        p2.cleanup()

        p3 = LlamaProvider(make_llama_config())
        p3.cleanup()


# ============================================================
# 运行
# ============================================================

def run_tests():
    test_classes = [
        TestProviderTypes(),
        TestProviderInit(),
        TestProviderCfgAccess(),
        TestProviderInterfaceContract(),
        TestProviderCleanup(),
    ]

    all_tests = []
    for obj in test_classes:
        for name in dir(obj):
            if name.startswith("test_"):
                all_tests.append((f"{obj.__class__.__name__}.{name}", getattr(obj, name)))

    passed = 0
    for name, func in all_tests:
        try:
            func()
            print(f"  [OK] {name}")
            passed += 1
        except Exception as e:
            print(f"  [FAIL] {name}: {e}")
            import traceback
            traceback.print_exc()

    print(f"\n  Total: {passed}/{len(all_tests)}")
    return passed == len(all_tests)


if __name__ == "__main__":
    ok = run_tests()
    exit(0 if ok else 1)
