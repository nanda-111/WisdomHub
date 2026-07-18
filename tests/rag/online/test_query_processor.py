"""
测试: Query Processor + Query Rewrite + Query Classifier
"""

import sys
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))


class TestQueryProcessor:
    def test_clean_query(self):
        from rag.online.query.processor import QueryProcessor
        p = QueryProcessor()
        assert p.clean("  你好  ") == "你好"
        assert p.clean("????") == ""  # 纯标点无有效内容 → 空字符串
        assert p.clean("") == ""

    def test_classify_knowledge(self):
        from rag.online.query.processor import QueryProcessor
        from rag.online.schemas.retrieval import QueryType
        p = QueryProcessor()
        assert p.classify("员工请假怎么办") == QueryType.KNOWLEDGE
        assert p.classify("how to apply leave") == QueryType.KNOWLEDGE
        assert p.classify("这是什么东西") == QueryType.KNOWLEDGE

    def test_classify_general(self):
        from rag.online.query.processor import QueryProcessor
        from rag.online.schemas.retrieval import QueryType
        p = QueryProcessor()
        assert p.classify("你好") == QueryType.GENERAL

    def test_process_full(self):
        from rag.online.query.processor import QueryProcessor
        from rag.online.schemas.retrieval import QueryType
        p = QueryProcessor()
        req = p.process("  员工请假怎么办？？  ", user_id="user1")
        assert req.query == "员工请假怎么办？"
        assert req.query_type == QueryType.KNOWLEDGE
        assert req.user_id == "user1"

    def test_extract_keywords(self):
        from rag.online.query.processor import QueryProcessor
        kws = QueryProcessor.extract_keywords("员工请假流程和审批制度")
        assert len(kws) > 0
        assert "员工请假流程和审批制度" in kws or any("员工" in k for k in kws)


class TestQueryClassifier:
    def test_classify(self):
        from rag.online.query.classifier import QueryClassifier
        from rag.online.schemas.retrieval import QueryType
        c = QueryClassifier()
        assert c.classify("员工请假流程是什么") == QueryType.KNOWLEDGE
        assert c.classify("查询所有请假记录") == QueryType.DATABASE

    def test_classify_with_confidence(self):
        from rag.online.query.classifier import QueryClassifier
        c = QueryClassifier()
        result = c.classify_with_confidence("员工请假怎么办")
        assert "type" in result
        assert "confidence" in result
        assert "scores" in result
        assert result["confidence"] > 0


class TestQueryRewrite:
    def test_rule_rewrite(self):
        from rag.online.query.rewrite import QueryRewriteService
        s = QueryRewriteService(mode="rule")
        rewrites = s.rewrite("员工请假怎么办？")
        assert len(rewrites) >= 1
        assert any("请假" in r for r in rewrites)

    def test_rule_rewrite_another(self):
        from rag.online.query.rewrite import QueryRewriteService
        s = QueryRewriteService(mode="rule")
        rewrites = s.rewrite("Python是什么")
        assert len(rewrites) >= 1

    def test_empty_query(self):
        from rag.online.query.rewrite import QueryRewriteService
        s = QueryRewriteService()
        assert s.rewrite("") == []
        assert s.rewrite("   ") == []

    def test_deduplication(self):
        from rag.online.query.rewrite import QueryRewriteService
        s = QueryRewriteService(mode="rule")
        rewrites = s.rewrite("员工请假怎么办？")
        # 不应该有重复
        assert len(rewrites) == len(set(r.lower() for r in rewrites))

    def test_llm_mode_fallback(self):
        from rag.online.query.rewrite import QueryRewriteService
        s = QueryRewriteService(mode="llm")  # 无 provider → 回退 rule
        rewrites = s.rewrite("请假流程")
        assert len(rewrites) >= 1

    def test_extract_topic(self):
        from rag.online.query.rewrite import QueryRewriteService
        assert QueryRewriteService._extract_topic("什么是Python?") == "Python"
        assert len(QueryRewriteService._extract_topic("员工请假怎么办？")) >= 2
