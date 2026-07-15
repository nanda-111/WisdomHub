"""
测试 models/interfaces/ — BaseLLMProvider + ModelResponse

禁止: 真实 API 调用 / 加载大模型
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent.parent))

from models.interfaces.base_model import BaseLLMProvider
from models.interfaces.model_response import ModelResponse


# ============================================================
# 测试用 Mock Provider
# ============================================================

class MockTextProvider(BaseLLMProvider):
    """Mock 纯文本 Provider（仅实现 generate）"""

    def generate(self, messages, **kwargs):
        return ModelResponse(
            content=f"Mock reply to: {messages[-1].get('content', '')[:30]}",
            model_name=self.model_name,
            finish_reason="stop",
        )

    def is_available(self):
        return True


class MockVisionProvider(BaseLLMProvider):
    """Mock Vision Provider（实现 generate + generate_with_image）"""

    def generate(self, messages, **kwargs):
        return ModelResponse(content="Mock text reply", model_name=self.model_name)

    def generate_with_image(self, messages, images, **kwargs):
        return ModelResponse(
            content=f"Mock vision reply for {len(images)} image(s)",
            model_name=self.model_name,
        )

    def is_available(self):
        return True


class MockEmbeddingProvider(BaseLLMProvider):
    """Mock Embedding Provider（实现 embed）"""

    def generate(self, messages, **kwargs):
        return ModelResponse(content="mock", model_name=self.model_name)

    def embed(self, texts, **kwargs):
        if isinstance(texts, str):
            return [[0.1, 0.2, 0.3]]
        return [[0.1, 0.2, 0.3] for _ in texts]

    def is_available(self):
        return True


# ============================================================
# 测试: BaseLLMProvider 抽象类
# ============================================================

class TestBaseLLMProvider:
    """测试抽象基类契约"""

    def test_cannot_instantiate_abstract(self):
        """不能直接实例化 BaseLLMProvider"""
        try:
            BaseLLMProvider({})
            assert False, "应抛出 TypeError"
        except TypeError:
            pass  # 预期行为：抽象类不可实例化

    def test_concrete_provider_instantiable(self):
        """实现抽象方法的子类可以实例化"""
        p = MockTextProvider({})
        assert p is not None
        assert p.model_name == "MockTextProvider"

    def test_generate_returns_model_response(self):
        """generate() 返回 ModelResponse"""
        p = MockTextProvider({})
        resp = p.generate([{"role": "user", "content": "Hello"}])
        assert isinstance(resp, ModelResponse)
        assert "Mock reply" in resp.content

    def test_text_provider_rejects_images(self):
        """纯文本 Provider 的 generate_with_image 抛出 NotImplementedError"""
        p = MockTextProvider({})
        try:
            p.generate_with_image([{"role": "user", "content": "Q"}], ["img.png"])
            assert False, "应抛出 NotImplementedError"
        except NotImplementedError:
            pass

    def test_text_provider_rejects_embed(self):
        """纯文本 Provider 的 embed 抛出 NotImplementedError"""
        p = MockTextProvider({})
        try:
            p.embed(["test"])
            assert False, "应抛出 NotImplementedError"
        except NotImplementedError:
            pass

    def test_vision_provider_accepts_images(self):
        """Vision Provider 支持 generate_with_image"""
        p = MockVisionProvider({})
        resp = p.generate_with_image(
            [{"role": "user", "content": "Describe"}],
            ["img1.png", "img2.png"],
        )
        assert "2 image" in resp.content

    def test_embedding_provider_embeds(self):
        """Embedding Provider 支持 embed"""
        p = MockEmbeddingProvider({})
        vecs = p.embed(["text1", "text2"])
        assert len(vecs) == 2
        assert len(vecs[0]) == 3

    def test_is_available(self):
        """is_available 检查"""
        p = MockTextProvider({})
        assert p.is_available() is True

    def test_cleanup_default_noop(self):
        """cleanup 默认无操作"""
        p = MockTextProvider({})
        p.cleanup()  # 不应抛异常


# ============================================================
# 测试: ModelResponse
# ============================================================

class TestModelResponse:
    """测试统一响应对象"""

    def test_create_basic(self):
        resp = ModelResponse(content="Hello World")
        assert resp.content == "Hello World"
        assert resp.text == "Hello World"
        assert resp.model_name == "unknown"
        assert resp.finish_reason == "stop"

    def test_create_full(self):
        resp = ModelResponse(
            content="Answer",
            model_name="gpt-4o",
            finish_reason="stop",
            usage={"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
            messages=[{"role": "user", "content": "Q"}, {"role": "assistant", "content": "A"}],
        )
        assert resp.model_name == "gpt-4o"
        assert resp.usage["total_tokens"] == 15
        assert len(resp.messages) == 2

    def test_from_legacy_tuple(self):
        """从旧 (str, list) 元组创建"""
        resp = ModelResponse.from_legacy(
            ("answer text", [{"role": "user", "content": "q"}]),
            model_name="test-model",
        )
        assert resp.content == "answer text"
        assert resp.messages is not None
        assert len(resp.messages) == 1

    def test_from_legacy_non_tuple(self):
        """非元组输入也能处理"""
        resp = ModelResponse.from_legacy("plain string")
        assert resp.content == "plain string"

    def test_error_response(self):
        resp = ModelResponse.error("GPU OOM", "qwen")
        assert resp.is_error()
        assert resp.metadata["error"] == "GPU OOM"
        assert not resp  # bool() 返回 False

    def test_is_empty(self):
        assert ModelResponse(content="").is_empty()
        assert not ModelResponse(content="Hi").is_empty()

    def test_immutable(self):
        """ModelResponse 是不可变的"""
        resp = ModelResponse(content="test")
        try:
            resp.content = "modified"
            assert False, "frozen dataclass 不可修改"
        except Exception:
            pass

    def test_to_dict(self):
        d = ModelResponse(content="test", model_name="m1").to_dict()
        assert d["content"] == "test"
        assert d["model_name"] == "m1"

    def test_str_and_repr(self):
        resp = ModelResponse(content="short", model_name="m1")
        assert str(resp) == "short"
        assert "m1" in repr(resp)


# ============================================================
# 运行
# ============================================================

def run_tests():
    providers = TestBaseLLMProvider()
    responses = TestModelResponse()

    tests = [
        # BaseLLMProvider
        ("不能直接实例化抽象类", providers.test_cannot_instantiate_abstract),
        ("子类可以实例化", providers.test_concrete_provider_instantiable),
        ("generate 返回 ModelResponse", providers.test_generate_returns_model_response),
        ("纯文本 Provider 拒绝图片", providers.test_text_provider_rejects_images),
        ("纯文本 Provider 拒绝嵌入", providers.test_text_provider_rejects_embed),
        ("Vision Provider 支持图片", providers.test_vision_provider_accepts_images),
        ("Embedding Provider 支持嵌入", providers.test_embedding_provider_embeds),
        ("is_available 检查", providers.test_is_available),
        ("cleanup 默认无操作", providers.test_cleanup_default_noop),
        # ModelResponse
        ("基本创建", responses.test_create_basic),
        ("完整创建", responses.test_create_full),
        ("从旧元组创建", responses.test_from_legacy_tuple),
        ("非元组输入", responses.test_from_legacy_non_tuple),
        ("错误响应", responses.test_error_response),
        ("空响应检测", responses.test_is_empty),
        ("不可变性", responses.test_immutable),
        ("导出字典", responses.test_to_dict),
        ("str/repr", responses.test_str_and_repr),
    ]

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
