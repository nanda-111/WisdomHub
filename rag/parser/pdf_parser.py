"""
WisdomHub — PDF 解析器

负责: PDF 文件 → Document

从 mydatasets/base_dataset.py:_extract_content() 的逻辑提取而来。

旧位置: mydatasets/base_dataset.py:151-178  _extract_content()
新位置: rag/parser/pdf_parser.py  PDFParser

支持:
- PyMuPDF (pymupdf) 后端
- 每页提取为 PageContent (text + image)
- DPI 可配置
"""

import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from rag.schemas.document import Document, PageContent
from utils.logger import get_logger

logger = get_logger(__name__)


class PDFParser:
    """
    PDF 文档解析器。

    将 PDF 文件的每一页提取为 PageContent:
    - page.get_pixmap(dpi) → 保存为 PNG 图片
    - page.get_text("text") → 提取纯文本

    用法:
        parser = PDFParser(output_dir="./tmp/extracted")
        doc = parser.parse("/path/to/doc.pdf", doc_id="my_doc")
        print(f"Parsed {doc.page_count} pages")
    """

    def __init__(
        self,
        output_dir: str = "./tmp/parsed",
        image_dpi: int = 144,
        max_pages: int = 1000,
        max_chars_per_page: int = 100000,
    ):
        """
        Args:
            output_dir:        提取图像和文本的输出目录
            image_dpi:         页面渲染 DPI
            max_pages:         最大解析页数
            max_chars_per_page: 每页最大字符数（截断）
        """
        self.output_dir = Path(output_dir)
        self.image_dpi = image_dpi
        self.max_pages = max_pages
        self.max_chars_per_page = max_chars_per_page
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def parse(
        self,
        pdf_path: str,
        doc_id: Optional[str] = None,
        skip_existing: bool = True,
    ) -> Document:
        """
        解析 PDF 文件为 Document。

        Args:
            pdf_path:      PDF 文件路径
            doc_id:        文档 ID（默认用文件名）
            skip_existing: 如果图片和文本已存在则跳过提取

        Returns:
            Document 实例

        Raises:
            FileNotFoundError: PDF 文件不存在
            ImportError:       PyMuPDF 未安装
        """
        pdf_path_obj = Path(pdf_path)
        if not pdf_path_obj.exists():
            raise FileNotFoundError(f"PDF 文件不存在: {pdf_path}")

        if doc_id is None:
            doc_id = pdf_path_obj.stem  # 文件名不含扩展名

        logger.info("解析 PDF: %s → %s", pdf_path, self.output_dir)

        try:
            import pymupdf
        except ImportError:
            raise ImportError(
                "PyMuPDF 未安装。请运行: pip install pymupdf"
            )

        doc_output_dir = self.output_dir / doc_id
        doc_output_dir.mkdir(parents=True, exist_ok=True)

        pages: List[PageContent] = []
        metadata: Dict[str, Any] = {
            "file_size": pdf_path_obj.stat().st_size,
            "format": "pdf",
        }

        try:
            with pymupdf.open(str(pdf_path_obj)) as pdf:
                metadata["page_count"] = len(pdf)
                metadata["title"] = pdf.metadata.get("title", "")
                metadata["author"] = pdf.metadata.get("author", "")

                actual_pages = min(len(pdf), self.max_pages)
                for page_idx in range(actual_pages):
                    page = pdf[page_idx]

                    # 提取页面图像
                    image_path = doc_output_dir / f"{doc_id}_{page_idx}.png"
                    if not skip_existing or not image_path.exists():
                        pix = page.get_pixmap(dpi=self.image_dpi)
                        pix.save(str(image_path))

                    # 提取页面文本
                    text_path = doc_output_dir / f"{doc_id}_{page_idx}.txt"
                    page_text = ""
                    if not skip_existing or not text_path.exists():
                        page_text = page.get_text("text")
                        with open(text_path, "w", encoding="utf-8") as f:
                            f.write(page_text)
                    else:
                        try:
                            with open(text_path, "r", encoding="utf-8") as f:
                                page_text = f.read()
                        except Exception:
                            page_text = page.get_text("text")

                    # 截断文本
                    page_text = page_text.replace("\r\n", " ").replace("\r", " ").replace("\n", " ")
                    page_text = page_text[:self.max_chars_per_page]

                    pages.append(
                        PageContent(
                            page_index=page_idx,
                            text=page_text,
                            image_path=str(image_path),
                        )
                    )

                # 全文拼接
                full_text = "\n".join(p.text for p in pages)

        except Exception as e:
            logger.error("PDF 解析失败: %s (%s)", pdf_path, e)
            raise

        document = Document(
            id=doc_id,
            content=full_text,
            pages=pages,
            metadata=metadata,
            source=str(pdf_path_obj.absolute()),
        )

        logger.info("PDF 解析完成: %s (%d 页)", doc_id, len(pages))
        return document

    def parse_batch(
        self,
        pdf_paths: List[str],
        **kwargs,
    ) -> List[Document]:
        """
        批量解析 PDF 文件。

        Args:
            pdf_paths: PDF 文件路径列表
            **kwargs:  传递给 parse() 的参数

        Returns:
            Document 列表（解析失败的返回 None）
        """
        documents = []
        for path in pdf_paths:
            try:
                doc = self.parse(path, **kwargs)
                documents.append(doc)
            except Exception as e:
                logger.error("跳过 %s: %s", path, e)
        return documents
