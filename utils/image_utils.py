"""
WisdomHub — 图片处理工具

提供图片编码、元数据提取等公共图片处理能力。

当前项目中的图片编码逻辑散落在:
- models/openai.py: encode_image() — base64 编码
- models/qwen.py:   图片路径作为 message content
- mydatasets/base_dataset.py: load_image() — PIL 图片加载

本模块为新代码提供统一入口。原有代码保持不变。

用法:
    from utils.image_utils import encode_image, load_image, extract_image_metadata

    base64_str = encode_image("/path/to/image.png")
    pil_image = load_image("/path/to/image.png")
    metadata = extract_image_metadata("/path/to/image.png")
"""

import base64
import os
import sys
from pathlib import Path
from typing import Optional, Union

# Ensure project root is on sys.path for direct script execution
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from utils.logger import get_logger

logger = get_logger(__name__)

# ============================================================
# 图片编码
# ============================================================

# 支持的图片格式及其 MIME 类型映射
IMAGE_MIME_TYPES = {
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".png": "image/png",
    ".gif": "image/gif",
    ".webp": "image/webp",
    ".bmp": "image/bmp",
}


def _get_mime_type(image_path: str) -> str:
    """根据文件扩展名获取 MIME 类型"""
    ext = Path(image_path).suffix.lower()
    return IMAGE_MIME_TYPES.get(ext, "image/jpeg")


def encode_image(image_path: str) -> str:
    """
    将图片文件编码为 base64 字符串。

    Args:
        image_path: 图片文件路径

    Returns:
        base64 编码字符串

    Raises:
        FileNotFoundError: 图片文件不存在
        OSError: 文件读取失败

    Examples:
        >>> b64 = encode_image("/path/to/chart.png")
        >>> url = f"data:image/png;base64,{b64}"
    """
    path = Path(image_path)
    if not path.exists():
        raise FileNotFoundError(f"图片文件不存在: {image_path}")

    try:
        with open(image_path, "rb") as f:
            return base64.b64encode(f.read()).decode("utf-8")
    except OSError as e:
        logger.error("读取图片失败: %s (%s)", image_path, e)
        raise


def encode_image_as_data_url(image_path: str) -> str:
    """
    将图片文件编码为 data URL 格式。

    适用于 OpenAI Vision API 的 image_url 字段。

    Args:
        image_path: 图片文件路径

    Returns:
        data URL 字符串，如 "data:image/png;base64,iVBORw0..."

    Examples:
        >>> url = encode_image_as_data_url("/path/to/chart.png")
        >>> message = {"type": "image_url", "image_url": {"url": url}}
    """
    mime = _get_mime_type(image_path)
    base64_str = encode_image(image_path)
    return f"data:{mime};base64,{base64_str}"


# ============================================================
# 图片加载
# ============================================================

def load_image(image_path: str) -> "Image.Image":
    """
    使用 PIL 加载图片。

    Args:
        image_path: 图片文件路径

    Returns:
        PIL.Image 实例

    Raises:
        FileNotFoundError: 文件不存在
        ImportError: PIL 未安装

    Examples:
        >>> img = load_image("/path/to/image.png")
        >>> print(img.size)
    """
    try:
        from PIL import Image
    except ImportError as e:
        raise ImportError(
            "PIL/Pillow 未安装。请运行: pip install Pillow"
        ) from e

    path = Path(image_path)
    if not path.exists():
        raise FileNotFoundError(f"图片文件不存在: {image_path}")

    return Image.open(image_path)


# ============================================================
# 元数据提取
# ============================================================

def extract_image_metadata(image_path: str) -> dict:
    """
    提取图片元数据。

    Args:
        image_path: 图片文件路径

    Returns:
        字典包含以下字段:
        - path: 文件路径
        - size_bytes: 文件大小
        - format: 图片格式
        - width: 图片宽度
        - height: 图片高度
        - mode: 颜色模式

    Examples:
        >>> meta = extract_image_metadata("/path/to/image.png")
        >>> print(meta["width"], "x", meta["height"])
    """
    path = Path(image_path)
    if not path.exists():
        raise FileNotFoundError(f"图片文件不存在: {image_path}")

    file_stat = path.stat()
    metadata: dict = {
        "path": str(path.absolute()),
        "filename": path.name,
        "size_bytes": file_stat.st_size,
        "size_mb": round(file_stat.st_size / (1024 * 1024), 2),
        "format": path.suffix.upper().lstrip("."),
    }

    # 尝试用 PIL 获取更多信息
    try:
        img = load_image(image_path)
        metadata.update(
            {
                "width": img.width,
                "height": img.height,
                "mode": img.mode,
                "is_animated": getattr(img, "is_animated", False),
            }
        )
    except Exception as e:
        logger.warning("无法读取图片尺寸: %s (%s)", image_path, e)
        metadata.update({"width": None, "height": None, "mode": None})

    return metadata


# ============================================================
# 路径工具
# ============================================================

def resolve_image_path(
    image_path: Union[str, Path],
    base_dir: Optional[str] = None,
) -> Path:
    """
    解析图片路径（支持相对路径转绝对路径）。

    Args:
        image_path: 原始图片路径
        base_dir:   基础目录（默认为当前工作目录）

    Returns:
        绝对路径

    Examples:
        >>> path = resolve_image_path("data/images/chart.png", base_dir="/project")
        >>> print(path)  # /project/data/images/chart.png
    """
    p = Path(image_path)
    if not p.is_absolute() and base_dir:
        p = Path(base_dir) / p
    return p.resolve()


# ============================================================
# 模块自测试
# ============================================================

if __name__ == "__main__":
    print("=== image_utils.py 自测试 ===\n")

    # 测试 MIME 类型
    assert _get_mime_type("test.png") == "image/png"
    assert _get_mime_type("test.jpg") == "image/jpeg"
    assert _get_mime_type("test.unknown") == "image/jpeg"  # 默认
    print("1. MIME 类型识别 [OK]")

    # 测试路径解析 (跨平台兼容)
    import platform
    if platform.system() == "Windows":
        resolved = resolve_image_path("test/image.png", base_dir="C:/workspace")
        expected = Path("C:/workspace/test/image.png")
    else:
        resolved = resolve_image_path("test/image.png", base_dir="/workspace")
        expected = Path("/workspace/test/image.png")
    assert resolved == expected, f"{resolved} != {expected}"
    print("2. 路径解析 [OK]")

    # 测试文件不存在异常
    try:
        encode_image("nonexistent_file_12345.png")
        assert False, "应该抛出异常"
    except FileNotFoundError:
        print("3. 异常处理 [OK]")

    print("\n[OK] image_utils.py 自测试通过")
