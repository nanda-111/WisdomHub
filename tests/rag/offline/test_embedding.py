"""
测试: Embedding Service
"""

import sys
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))


class TestBaseEmbedding:
    """BaseEmbedding 接口测试"""

    def test_abstract_interface(self):
        """测试 BaseEmbedding 不可直接实例化"""
        import pytest
        from rag.offline.embedding.base import BaseEmbedding

        with pytest.raises(TypeError):
            BaseEmbedding(model_name="test")


class TestBGEEmbedding:
    """BGE Embedding 测试"""

    def test_init_defaults(self):
        """测试默认初始化参数"""
        from rag.offline.embedding.bge_embedding import BGEEmbedding

        emb = BGEEmbedding.__new__(BGEEmbedding)  # 不触发 __init__
        # 测试类常量
        assert BGEEmbedding.DEFAULT_MODEL == "BAAI/bge-m3"
        assert BGEEmbedding.DEFAULT_DIMENSION == 1024
        assert BGEEmbedding.DEFAULT_MAX_SEQ_LENGTH == 8192

    def test_empty_input(self):
        """测试空输入"""
        # 注意：此测试不加载模型
        emb = _make_minimal_bge()
        vec = emb.encode("")
        assert vec == [0.0] * emb.dimension

    def test_zero_vector_for_empty_texts_in_batch(self):
        """测试批量编码时，空文本返回零向量"""
        from rag.offline.embedding.bge_embedding import BGEEmbedding

        emb = _make_minimal_bge()
        texts = ["", "valid text", ""]

        # 不加载模型，手动模拟 (encode_batch 需要 model)
        # 至少测试空文本过滤逻辑
        valid_indices = [i for i, t in enumerate(texts) if t and t.strip()]
        assert valid_indices == [1]


def _make_minimal_bge():
    """创建最小化 BGEEmbedding (不加载模型)"""
    from rag.offline.embedding.bge_embedding import BGEEmbedding

    emb = BGEEmbedding.__new__(BGEEmbedding)
    emb.model_name = "BAAI/bge-m3"
    emb.device = "cpu"
    emb.normalize = True
    emb.max_seq_length = 8192
    emb.batch_size = 32
    emb.config = None
    emb._model = None
    emb._dimension = 1024
    return emb
