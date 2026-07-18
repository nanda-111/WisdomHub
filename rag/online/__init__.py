"""
WisdomHub — Online Retrieval Pipeline

在线检索管道:

    QueryProcessor → QueryRewrite → HybridRetriever → RRF Fusion → Reranker → ContextBuilder → LLM

模块结构:
    schemas/    — RetrievalResult / RetrievalRequest 数据模型
    query/      — 查询处理 + 改写 + 分类
    retriever/  — Dense / Sparse / Hybrid 检索器
    fusion/     — RRF 融合算法
    rerank/     — Reranker 接口
    context/    — Context Builder

用法:
    from rag.online import HybridRetriever, QueryProcessor, ContextBuilder

    processor = QueryProcessor()
    q = processor.process("员工请假怎么办？")

    retriever = HybridRetriever(dense_retriever, sparse_retriever)
    results = retriever.search(q.query, top_k=20)

    builder = ContextBuilder(max_tokens=4000)
    ctx = builder.build(results)
"""
