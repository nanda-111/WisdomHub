"""
WisdomHub — PDF Visual Loader

PDF 视觉解析: 文本 + 图像 + 布局分析。

流程:
    PDF → 逐页提取:
        ├── 文本 (PyMuPDF get_text)
        ├── 图像 (PyMuPDF get_pixmap → PNG)
        └── 布局区域 (blocks/tables/images)

输出: List[MultimodalDocument]

保留: 页码 / 坐标 / 图片区域 / 文本区域
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from rag.multimodal.models import (
    MultimodalDocument, ModalType, LayoutRegion, BoundingBox,
)
from utils.logger import get_logger

logger = get_logger(__name__)


class PDFVisualLoader:
    """
    PDF 视觉解析加载器。

    逐页提取:
    - 文本 (结构化提取)
    - 页面截图 (PNG)
    - 布局分析 (blocks/tables/images 区域)

    用法:
        loader = PDFVisualLoader(output_dir="./tmp/visual")
        docs = loader.load("document.pdf")
        for doc in docs:
            print(f"Page {doc.page_number}: {len(doc.layout)} regions")
    """

    def __init__(
        self,
        output_dir: str = "./tmp/visual",
        image_dpi: int = 200,
        max_pages: int = 1000,
        extract_layout: bool = True,
        config: Optional[Any] = None,
    ):
        self.output_dir = Path(output_dir)
        self.image_dpi = image_dpi
        self.max_pages = max_pages
        self.extract_layout = extract_layout
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def load(
        self,
        pdf_path: str,
        doc_id: Optional[str] = None,
        **kwargs,
    ) -> List[MultimodalDocument]:
        """
        加载 PDF 并解析每一页。

        Args:
            pdf_path: PDF 文件路径
            doc_id:   文档 ID

        Returns:
            MultimodalDocument 列表 (每页一个)
        """
        pdf_path_obj = Path(pdf_path)
        if not pdf_path_obj.exists():
            raise FileNotFoundError(f"PDF 文件不存在: {pdf_path}")

        if doc_id is None:
            doc_id = pdf_path_obj.stem

        try:
            import pymupdf
        except ImportError:
            raise ImportError("PyMuPDF 未安装。pip install pymupdf")

        doc_output_dir = self.output_dir / doc_id
        doc_output_dir.mkdir(parents=True, exist_ok=True)

        documents: List[MultimodalDocument] = []

        with pymupdf.open(str(pdf_path_obj)) as pdf:
            actual_pages = min(len(pdf), self.max_pages)

            for page_idx in range(actual_pages):
                page = pdf[page_idx]

                # 1. 提取文本
                page_text = page.get_text("text")
                page_text = page_text.replace("\r\n", "\n").strip()

                # 2. 渲染页面图像
                image_path = str(doc_output_dir / f"{doc_id}_p{page_idx}.png")
                if not Path(image_path).exists():
                    pix = page.get_pixmap(dpi=self.image_dpi)
                    pix.save(image_path)

                # 3. 布局分析
                layout = []
                if self.extract_layout:
                    layout = self._extract_layout(page)

                # 创建 MultimodalDocument
                doc = MultimodalDocument(
                    id=f"{doc_id}_p{page_idx}",
                    modal_type=ModalType.PDF_PAGE,
                    content=page_text,
                    text_content=page_text,
                    image_path=image_path,
                    page_number=page_idx,
                    layout=layout,
                    metadata={
                        "document_id": doc_id,
                        "source": str(pdf_path_obj.absolute()),
                        "page_index": page_idx,
                        "page_number": page_idx + 1,  # 1-based
                        "image_dpi": self.image_dpi,
                        "width": page.rect.width,
                        "height": page.rect.height,
                    },
                )
                documents.append(doc)

        logger.info(
            "PDFVisualLoader: %s → %d pages (with layout=%s)",
            doc_id, len(documents), self.extract_layout,
        )
        return documents

    def _extract_layout(self, page) -> List[LayoutRegion]:
        """
        提取页面布局区域。

        使用 PyMuPDF 的 get_text("dict") 获取结构化信息。
        """
        regions = []

        try:
            text_dict = page.get_text("dict")

            for block in text_dict.get("blocks", []):
                block_type = block.get("type", 0)

                if block_type == 0:  # 文本块
                    for line in block.get("lines", []):
                        text = "".join(
                            span.get("text", "")
                            for span in line.get("spans", [])
                        )
                        bbox = line.get("bbox", [0, 0, 0, 0])
                        if text.strip():
                            regions.append(LayoutRegion(
                                region_type="text",
                                bbox=BoundingBox(
                                    x=bbox[0], y=bbox[1],
                                    width=bbox[2] - bbox[0],
                                    height=bbox[3] - bbox[1],
                                ),
                                content=text.strip(),
                            ))

                elif block_type == 1:  # 图片块
                    bbox = block.get("bbox", [0, 0, 0, 0])
                    regions.append(LayoutRegion(
                        region_type="image",
                        bbox=BoundingBox(
                            x=bbox[0], y=bbox[1],
                            width=bbox[2] - bbox[0],
                            height=bbox[3] - bbox[1],
                        ),
                    ))

            # 提取表格
            tables = page.find_tables()
            if tables:
                for table in tables:
                    bbox = table.bbox
                    regions.append(LayoutRegion(
                        region_type="table",
                        bbox=BoundingBox(
                            x=bbox[0], y=bbox[1],
                            width=bbox[2] - bbox[0],
                            height=bbox[3] - bbox[1],
                        ),
                        content="[Table detected]",
                    ))

        except Exception as e:
            logger.debug("Layout 分析部分失败: %s", e)

        return regions
