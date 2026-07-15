"""
测试 rag/providers/ — ColBERTProvider / ColPaliProvider

禁止: 加载真实模型 / 运行完整数据集
策略: 验证接口实现 + 配置访问
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent.parent))

from rag.interfaces.base_retriever import BaseRetriever
from rag.providers.colbert_provider import ColBERTProvider
from rag.providers.colpali_provider import ColPaliProvider


class MockConfig:
    """模拟 OmegaConf 配置"""

    def __init__(self, **kwargs):
        for k, v in kwargs.items():
            setattr(self, k, v)


class TestColBERTProvider:
    """测试 ColBERT Provider"""

    def test_is_base_retriever(self):
        assert issubclass(ColBERTProvider, BaseRetriever)

    def test_init_no_model_load(self):
        p = ColBERTProvider()
        assert p.name == "ColBERT(v2)"
        assert p._legacy_retriever is None

    def test_search_empty_no_index(self):
        p = ColBERTProvider(MockConfig(top_k=10))
        results = p.search("test query")
        assert isinstance(results, list)
        # 无 sample 时返回空列表（无索引）
        assert results == []

    def test_search_with_sample_mock(self):
        """有 sample 时尝试桥接旧检索（不加载真实模型，仅测接口）"""
        p = ColBERTProvider(MockConfig(
            top_k=5,
            r_text_index_key="text_index_path",
            text_question_key="question",
        ))

        # 提供一个不存在的索引路径 — 应优雅失败
        sample = {
            "doc_id": "test_doc",
            "question": "What is this?",
            "text_index_path": "/nonexistent/index/path",
        }

        results = p.search("test", top_k=3, sample=sample)
        # 应优雅返回空列表（索引路径不存在）
        assert isinstance(results, list)

    def test_add_documents_returns_zero(self):
        """当前 add_documents 返回 0（引导使用旧流程）"""
        p = ColBERTProvider()
        from rag.schemas.document import Document
        count = p.add_documents([Document(id="test")])
        assert count == 0

    def test_is_ready(self):
        p = ColBERTProvider()
        ready = p.is_ready()
        # 取决于 ragatouille 是否安装
        assert isinstance(ready, bool)

    def test_cleanup(self):
        p = ColBERTProvider()
        p.cleanup()
        assert p._legacy_retriever is None


class TestColPaliProvider:
    """测试 ColPali Provider"""

    def test_is_base_retriever(self):
        assert issubclass(ColPaliProvider, BaseRetriever)

    def test_init_no_model_load(self):
        p = ColPaliProvider()
        assert p.name == "ColPali"
        assert p._legacy_retriever is None

    def test_search_empty_no_embeddings(self):
        p = ColPaliProvider(MockConfig(top_k=10))
        results = p.search("test query")
        assert isinstance(results, list)
        assert results == []

    def test_search_with_sample_mock(self):
        p = ColPaliProvider(MockConfig(top_k=5))
        sample = {"doc_id": "test_doc", "question": "q"}
        results = p.search("q", top_k=3, sample=sample, document_embed=None)
        # document_embed=None → 不进入 legacy 搜索
        assert isinstance(results, list)

    def test_add_documents_returns_zero(self):
        p = ColPaliProvider()
        from rag.schemas.document import Document
        count = p.add_documents([Document(id="test")])
        assert count == 0

    def test_is_ready(self):
        p = ColPaliProvider()
        ready = p.is_ready()
        assert isinstance(ready, bool)

    def test_cleanup(self):
        p = ColPaliProvider()
        p._document_embeds["test"] = "mock_data"
        p.cleanup()
        assert p._legacy_retriever is None
        assert len(p._document_embeds) == 0


def run_tests():
    colbert = TestColBERTProvider()
    colpali = TestColPaliProvider()

    tests = [
        ("ColBERT is BaseRetriever", colbert.test_is_base_retriever),
        ("ColBERT init no load", colbert.test_init_no_model_load),
        ("ColBERT search empty", colbert.test_search_empty_no_index),
        ("ColBERT search with sample", colbert.test_search_with_sample_mock),
        ("ColBERT add_documents=0", colbert.test_add_documents_returns_zero),
        ("ColBERT is_ready", colbert.test_is_ready),
        ("ColBERT cleanup", colbert.test_cleanup),
        ("ColPali is BaseRetriever", colpali.test_is_base_retriever),
        ("ColPali init no load", colpali.test_init_no_model_load),
        ("ColPali search empty", colpali.test_search_empty_no_embeddings),
        ("ColPali search with sample", colpali.test_search_with_sample_mock),
        ("ColPali add_documents=0", colpali.test_add_documents_returns_zero),
        ("ColPali is_ready", colpali.test_is_ready),
        ("ColPali cleanup", colpali.test_cleanup),
    ]

    passed = 0
    for name, func in tests:
        try:
            func()
            print(f"  [OK] {name}")
            passed += 1
        except Exception as e:
            print(f"  [FAIL] {name}: {e}")
            import traceback
            traceback.print_exc()

    print(f"\n  Total: {passed}/{len(tests)}")
    return passed == len(tests)


if __name__ == "__main__":
    ok = run_tests()
    exit(0 if ok else 1)
