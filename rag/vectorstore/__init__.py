"""
WisdomHub — Vector Store Abstraction Layer

统一向量存储抽象层。

支持:
- Milvus (Dense 向量检索)
- Elasticsearch (Sparse BM25 + Dense 向量)
- FAISS (本地开发备选)
- Chroma (轻量级备选)

设计原则:
- 业务代码通过 Provider 接口调用，不直接依赖具体实现
- 通过配置切换后端 (vector.database)
- 统一异常处理

模块结构:
    base.py          — BaseVectorStore / BaseSparseStore 抽象
    milvus/          — Milvus 向量存储
    elasticsearch/   — ES BM25 + 向量存储
"""
