"""
WisdomHub — Excel Loader

支持 .xlsx / .xls 格式 (基于 openpyxl / xlrd)。

加载流程:
    Excel 文件 → 逐 Sheet 提取 → 结构化文本 → Document

特性:
- 保留 Sheet 名称
- 保留表头行
- 每个 Sheet 作为一个 Section
- 可配置最大行数
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, List, Optional

_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from rag.offline.loaders.base import BaseLoader
from rag.offline.models.document import Document, DocumentMetadata, Section, SourceType
from utils.logger import get_logger

logger = get_logger(__name__)


class ExcelLoader(BaseLoader):
    """
    Excel 表格加载器。

    支持: .xlsx (openpyxl) / .xls (xlrd)

    用法:
        loader = ExcelLoader(max_rows=50000)
        doc = loader.load("/path/to/spreadsheet.xlsx")
        print(f"Loaded {len(doc.sections)} sheets")
    """

    _SUPPORTED_FORMATS = {".xlsx", ".xls", ".XLSX", ".XLS"}

    def __init__(
        self,
        max_rows: int = 50000,
        include_empty_sheets: bool = False,
        config: Optional[Any] = None,
    ):
        """
        Args:
            max_rows:             每个 Sheet 最大读取行数
            include_empty_sheets: 是否包含空表
            config:               额外配置
        """
        super().__init__(config)
        self.max_rows = max_rows
        self.include_empty_sheets = include_empty_sheets

    def supported_formats(self) -> set:
        return self._SUPPORTED_FORMATS

    # ---- 核心接口 ----

    def load(self, source: str, **kwargs) -> Document:
        """
        加载 Excel 文档。

        Args:
            source: Excel 文件路径
            **kwargs:
                doc_id:   自定义文档 ID
                sheet_name: 指定 Sheet 名称 (None = 全部)

        Returns:
            Document 实例

        Raises:
            FileNotFoundError: 文件不存在
            ImportError: openpyxl/xlrd 未安装
        """
        file_path = Path(source)
        if not file_path.exists():
            raise FileNotFoundError(f"Excel 文件不存在: {source}")

        doc_id = kwargs.get("doc_id", file_path.stem)
        target_sheet = kwargs.get("sheet_name", None)

        logger.info("ExcelLoader: 加载 %s", source)

        ext = file_path.suffix.lower()

        if ext == ".xlsx":
            try:
                import openpyxl
                workbook = openpyxl.load_workbook(str(file_path), read_only=True, data_only=True)
            except ImportError:
                raise ImportError("openpyxl 未安装。请运行: pip install openpyxl")
        elif ext == ".xls":
            try:
                import xlrd
                workbook = xlrd.open_workbook(str(file_path))
            except ImportError:
                raise ImportError("xlrd 未安装。请运行: pip install xlrd")
        else:
            raise ValueError(f"不支持的 Excel 格式: {ext}")

        try:
            sections: List[Section] = []
            text_parts: List[str] = []
            total_rows = 0

            sheet_names = [target_sheet] if target_sheet else workbook.sheetnames

            for sheet_name in sheet_names:
                if ext == ".xlsx":
                    sheet = workbook[sheet_name]
                    rows_iter = sheet.iter_rows(values_only=True)
                else:
                    sheet = workbook.sheet_by_name(sheet_name)
                    rows_iter = (sheet.row_values(r) for r in range(sheet.nrows))

                lines: List[str] = []
                lines.append(f"[Sheet: {sheet_name}]")
                row_count = 0

                for row_idx, row in enumerate(rows_iter):
                    if row_idx >= self.max_rows:
                        lines.append(f"... (truncated, {self.max_rows} rows max)")
                        break

                    # 过滤全空行并格式化
                    values = [str(cell) if cell is not None else "" for cell in row]
                    if all(v == "" for v in values):
                        continue

                    lines.append(" | ".join(values))
                    row_count += 1

                if row_count == 0 and not self.include_empty_sheets:
                    continue

                sheet_text = "\n".join(lines)

                sections.append(
                    Section(
                        index=len(sections),
                        text=sheet_text,
                        title=sheet_name,
                        metadata={
                            "sheet_name": sheet_name,
                            "row_count": row_count,
                            "is_table": True,
                        },
                    )
                )
                text_parts.append(sheet_text)
                total_rows += row_count

            full_text = "\n\n".join(text_parts)

            metadata = DocumentMetadata(
                title=file_path.stem,
                source_type=SourceType.EXCEL,
                source_path=str(file_path.absolute()),
                file_size=file_path.stat().st_size,
                page_count=len(sections),
                extra={
                    "sheet_count": len(sections),
                    "total_rows": total_rows,
                    "format": ext.lstrip("."),
                },
            )

            document = Document(
                id=doc_id,
                content=full_text,
                title=file_path.stem,
                source=str(file_path.absolute()),
                source_type=SourceType.EXCEL,
                metadata=metadata,
                sections=sections,
            )

            logger.info("ExcelLoader: 完成 %s (%d sheets, %d rows)", doc_id, len(sections), total_rows)
            return document

        finally:
            if ext == ".xlsx":
                workbook.close()
