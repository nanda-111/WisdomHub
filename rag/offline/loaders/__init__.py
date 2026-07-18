"""
WisdomHub — Document Loaders

多格式文档加载器，将各种文件格式统一转换为 Document 对象。

禁止在 Loader 中执行:
- Embedding 向量化
- 向量数据库存储
- LLM 调用
"""
from rag.offline.loaders.base import BaseLoader
from rag.offline.loaders.pdf_loader import PDFLoader
from rag.offline.loaders.word_loader import WordLoader
from rag.offline.loaders.excel_loader import ExcelLoader
from rag.offline.loaders.image_loader import ImageLoader

__all__ = ["BaseLoader", "PDFLoader", "WordLoader", "ExcelLoader", "ImageLoader"]
