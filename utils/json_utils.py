"""
WisdomHub — JSON 安全解析工具

提供防御性 JSON 处理能力，替代散落在各处的 try-except JSON 解析。

当前项目中的 JSON 解析散落在:
- agents/base_agent.py: extract_evaluation_metrics() — 手写 JSON 提取
- agents/mdoc_agent.py:  inline JSON 解析 (critical_info)
- agents/multi_agent_system.py: sum() 中的 extract_final_answer()

本模块为新代码提供统一入口。原有代码保持不变。

用法:
    from utils.json_utils import safe_json_load, safe_json_dump, extract_json_content

    data = safe_json_load('{"key": "value"}')
    text = extract_json_content('前缀 {"key": "val"} 后缀')
"""

import json
import os
import sys
from pathlib import Path
from typing import Any, Optional, Union

# Ensure project root is on sys.path for direct script execution
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from utils.logger import get_logger

logger = get_logger(__name__)


# ============================================================
# 文件级别操作
# ============================================================

def safe_json_load(
    file_path: Union[str, Path],
    default: Any = None,
    encoding: str = "utf-8",
) -> Any:
    """
    安全地从文件加载 JSON。

    与 json.load 不同的是：
    - 文件不存在时返回 default 而不是崩溃
    - JSON 格式错误时记录日志并返回 default
    - 编码错误时也安全处理

    Args:
        file_path: JSON 文件路径
        default:   解析失败时的默认返回值
        encoding:  文件编码

    Returns:
        解析后的 Python 对象，或 default

    Examples:
        >>> config = safe_json_load("config.json", default={})
        >>> if config:
        ...     print(config.get("key"))
    """
    path = Path(file_path)
    if not path.exists():
        logger.warning("JSON 文件不存在: %s", file_path)
        return default

    try:
        with open(path, "r", encoding=encoding) as f:
            return json.load(f)
    except json.JSONDecodeError as e:
        logger.error("JSON 格式错误: %s (行 %d, 列 %d)", file_path, e.lineno, e.colno)
        return default
    except UnicodeDecodeError as e:
        logger.error("文件编码错误: %s (%s)", file_path, e)
        return default
    except OSError as e:
        logger.error("读取文件失败: %s (%s)", file_path, e)
        return default


def safe_json_dump(
    data: Any,
    file_path: Union[str, Path],
    indent: int = 2,
    ensure_ascii: bool = False,
    encoding: str = "utf-8",
) -> bool:
    """
    安全地将数据写入 JSON 文件。

    自动创建父目录。

    Args:
        data:          要写入的数据
        file_path:     目标文件路径
        indent:        缩进空格数
        ensure_ascii:  是否转义非 ASCII 字符
        encoding:      文件编码

    Returns:
        写入成功返回 True，失败返回 False

    Examples:
        >>> ok = safe_json_dump({"key": "value"}, "output.json")
        >>> print("写入成功" if ok else "写入失败")
    """
    path = Path(file_path)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding=encoding) as f:
            json.dump(data, f, indent=indent, ensure_ascii=ensure_ascii)
        return True
    except (TypeError, OSError) as e:
        logger.error("写入 JSON 失败: %s (%s)", file_path, e)
        return False


# ============================================================
# 字符串级别操作
# ============================================================

def safe_json_parse(
    json_str: str,
    default: Any = None,
) -> Any:
    """
    安全地解析 JSON 字符串。

    Args:
        json_str: JSON 字符串
        default:  解析失败时的默认返回值

    Returns:
        解析后的 Python 对象，或 default

    Examples:
        >>> data = safe_json_parse('{"key": "value"}')
        >>> data = safe_json_parse('invalid', default={})
    """
    if not json_str or not isinstance(json_str, str):
        return default

    try:
        return json.loads(json_str)
    except (json.JSONDecodeError, TypeError) as e:
        logger.warning("JSON 字符串解析失败: %s", str(e)[:100])
        return default


def extract_json_content(
    text: str,
    default: Any = None,
) -> Any:
    """
    从包含非 JSON 内容的文本中提取并解析 JSON。

    适用场景：LLM 返回的回复中，JSON 被包裹在文字里。

    策略:
    1. 查找第一个 '{' 和最后一个 '}'
    2. 提取中间部分
    3. 尝试解析为 JSON
    4. 如果失败，尝试匹配 Markdown 代码块中的 JSON

    Args:
        text:    包含 JSON 的混合文本
        default: 解析失败时的默认返回值

    Returns:
        解析后的 Python 对象，或 default

    Examples:
        >>> text = '这是结果: {"binary_correctness": 1} 谢谢'
        >>> result = extract_json_content(text)
        >>> print(result)  # {"binary_correctness": 1}

        >>> # Markdown 代码块中的 JSON
        >>> text = '```json\\n{"answer": 42}\\n```'
        >>> result = extract_json_content(text)
        >>> print(result)  # {"answer": 42}
    """
    if not text or not isinstance(text, str):
        return default

    # 策略1: 匹配花括号包裹的 JSON
    start_idx = text.find("{")
    end_idx = text.rfind("}")

    if start_idx != -1 and end_idx != -1 and end_idx >= start_idx:
        candidate = text[start_idx : end_idx + 1]
        result = safe_json_parse(candidate)
        if result is not None:
            return result

    # 策略2: 匹配 Markdown 代码块 ```json ... ```
    import re

    md_match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL)
    if md_match:
        result = safe_json_parse(md_match.group(1))
        if result is not None:
            return result

    # 策略3: 匹配数组 JSON
    start_idx = text.find("[")
    end_idx = text.rfind("]")
    if start_idx != -1 and end_idx != -1 and end_idx >= start_idx:
        candidate = text[start_idx : end_idx + 1]
        result = safe_json_parse(candidate)
        if result is not None:
            return result

    logger.warning("无法从文本中提取有效 JSON: %s...", text[:100])
    return default


def extract_value(
    json_str_or_text: str,
    key: str,
    default: Any = None,
) -> Any:
    """
    从 JSON 字符串或混合文本中提取指定 key 的值。

    Args:
        json_str_or_text: JSON 字符串或混合文本
        key:              要提取的 key
        default:          未找到时的默认值

    Returns:
        key 对应的值，或 default

    Examples:
        >>> text = '{"text": "关键文本", "image": "关键图像"}'
        >>> text_info = extract_value(text, "text")
        >>> print(text_info)  # "关键文本"
    """
    data = extract_json_content(json_str_or_text)
    if isinstance(data, dict):
        return data.get(key, default)
    return default


# ============================================================
# 模块自测试
# ============================================================

if __name__ == "__main__":
    print("=== json_utils.py 自测试 ===\n")

    # 测试1: extract_json_content
    print("1. 测试 JSON 提取...")
    text = '这是前缀 {"binary_correctness": 1} 这是后缀'
    result = extract_json_content(text)
    assert result == {"binary_correctness": 1}, f"期望 {{'binary_correctness': 1}}，得到 {result}"
    print("   [OK] 混合文本中提取 JSON")

    # 测试2: Markdown 代码块
    text_md = '```json\n{"answer": 42}\n```'
    result_md = extract_json_content(text_md)
    assert result_md == {"answer": 42}, f"期望 {{'answer': 42}}，得到 {result_md}"
    print("   [OK] Markdown 代码块中提取 JSON")

    # 测试3: 无效文本
    assert extract_json_content("这不是 JSON") is None
    print("   [OK] 无效文本返回 None")

    # 测试4: extract_value
    text_critical = '{"text": "关键文本信息", "image": "关键图像信息"}'
    assert extract_value(text_critical, "text") == "关键文本信息"
    assert extract_value(text_critical, "nonexistent", "默认") == "默认"
    print("   [OK] 提取指定 key 的值")

    # 测试5: safe_json_parse
    assert safe_json_parse("not json", default={}) == {}
    assert safe_json_parse("", default=[]) == []
    print("   [OK] 安全解析容错")

    # 测试6: safe_json_load/safe_json_dump
    import tempfile
    import os

    with tempfile.NamedTemporaryFile(
        mode="w", suffix=".json", delete=False, encoding="utf-8"
    ) as f:
        f.write('{"test": 123}')
        tmp_path = f.name

    loaded = safe_json_load(tmp_path)
    assert loaded == {"test": 123}
    print("   [OK] 文件级安全加载")

    ok = safe_json_dump({"hello": "world"}, tmp_path)
    assert ok
    print("   [OK] 文件级安全写入")

    os.unlink(tmp_path)  # 清理

    # 测试7: 不存在的文件
    assert safe_json_load("__nonexistent_file__.json", default=None) is None
    print("   [OK] 文件不存在时返回 default")

    print("\n[OK] json_utils.py 自测试通过")
