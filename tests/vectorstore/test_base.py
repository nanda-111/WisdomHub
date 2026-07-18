"""
测试: Vector Store 抽象 + ES Provider
"""

import sys
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))


class TestBaseVectorStore:
    def test_abstract(self):
        import pytest
        from rag.vectorstore.base import BaseVectorStore, BaseSparseStore

        with pytest.raises(TypeError):
            BaseVectorStore()
        with pytest.raises(TypeError):
            BaseSparseStore()


class TestMilvusCollectionSchema:
    def test_schema_fields(self):
        from rag.vectorstore.milvus.collection import MilvusCollection
        fields = MilvusCollection.SCHEMA_FIELDS
        field_names = [f[0] for f in fields]
        assert "id" in field_names
        assert "document_id" in field_names
        assert "content" in field_names
        assert "vector" in field_names
        assert "metadata" in field_names
        assert "created_at" in field_names

    def test_create_no_milvus(self):
        """测试 Milvus 不可用时的降级"""
        from rag.vectorstore.milvus.client import MilvusClient
        client = MilvusClient(host="nonexistent-host", port=99999)
        assert not client.connect()


class TestMilvusSearchFormat:
    def test_empty_results(self):
        from rag.vectorstore.milvus.search import MilvusSearch
        results = MilvusSearch.search(
            collection_name="nonexistent",
            query_vector=[0.1] * 1024,
            top_k=10,
        )
        assert results == []

    def test_parse_metadata(self):
        from rag.vectorstore.milvus.search import MilvusSearch
        assert MilvusSearch._parse_metadata({"key": "val"}) == {"key": "val"}
        assert MilvusSearch._parse_metadata('{"k":"v"}') == {"k": "v"}
        assert MilvusSearch._parse_metadata(None) == {}


class TestESClient:
    def test_no_es_available(self):
        from rag.vectorstore.elasticsearch.client import ESClient
        client = ESClient(host="nonexistent-host", port=99999)
        assert not client.connect()

    def test_health_check_offline(self):
        from rag.vectorstore.elasticsearch.client import ESClient
        client = ESClient()
        health = client.health_check()
        assert "status" in health


class TestESSearch:
    def test_empty_query(self):
        from rag.vectorstore.elasticsearch.search import ESSearch
        results = ESSearch.search(None, "test", "")
        assert results == []

    def test_es_not_available(self):
        from rag.vectorstore.elasticsearch.client import ESClient
        from rag.vectorstore.elasticsearch.search import ESSearch
        client = ESClient()
        results = ESSearch.search(client, "test", "hello world", top_k=5)
        assert results == []
