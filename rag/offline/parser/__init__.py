"""
WisdomHub — Document Parser

文档内容解析层。负责将 Loader 输出的原始 Document 进行结构化解析。

注意:
- Parser 不负责文件 I/O (由 Loader 负责)
- Parser 不负责 Embedding (由 Embedding 服务负责)
"""
from rag.offline.parser.base import BaseParser
from rag.offline.parser.document_parser import DocumentParser

__all__ = ["BaseParser", "DocumentParser"]
