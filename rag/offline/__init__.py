"""
WisdomHub — Offline Index Pipeline

离线知识索引管道:

    Loader → Parser → Cleaner → Splitter → Embedding → Indexer

模块结构:
    models/     — 统一 Document / Chunk 数据模型
    loaders/    — 多格式文档加载器 (PDF/Word/Excel/Image)
    parser/     — 文档内容解析器
    cleaner/    — 文本清洗器
    splitter/   — 智能分块器 (Recursive Character Splitter)
    embedding/  — Embedding 服务 (BGE-M3)
    indexer/    — 向量索引器 (Milvus)

用法:
    from rag.offline import (
        PDFLoader, DocumentParser, TextCleaner,
        RecursiveSplitter, BGEEmbedding, MilvusIndexer,
    )

    loader = PDFLoader()
    doc = loader.load("document.pdf")
    parsed = DocumentParser().parse(doc)
    cleaned = TextCleaner().clean(parsed)
    chunks = RecursiveSplitter(chunk_size=800, chunk_overlap=100).split(cleaned)
    embeddings = BGEEmbedding().encode_batch([c.content for c in chunks])
"""
