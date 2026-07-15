"""
测试 utils.json_utils — JSON 安全解析
"""

import json
import os
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from utils.json_utils import (
    safe_json_load,
    safe_json_dump,
    safe_json_parse,
    extract_json_content,
    extract_value,
)


class TestJsonUtils:
    """测试 JSON 工具模块"""

    # ---- safe_json_parse ----

    def test_parse_valid(self):
        result = safe_json_parse('{"key": "value"}')
        assert result == {"key": "value"}

    def test_parse_invalid_returns_default(self):
        assert safe_json_parse("not json") is None
        assert safe_json_parse("not json", default={}) == {}
        assert safe_json_parse("", default=[]) == []

    def test_parse_none_input(self):
        assert safe_json_parse(None) is None  # type: ignore[arg-type]
        assert safe_json_parse(None, default="fallback") == "fallback"  # type: ignore[arg-type]

    def test_parse_complex(self):
        data = '{"nested": {"a": 1}, "list": [1, 2, 3]}'
        result = safe_json_parse(data)
        assert result == {"nested": {"a": 1}, "list": [1, 2, 3]}

    # ---- extract_json_content ----

    def test_extract_from_mixed_text(self):
        text = '前缀文本 {"binary_correctness": 1, "score": 0.95} 后缀文本'
        result = extract_json_content(text)
        assert result == {"binary_correctness": 1, "score": 0.95}

    def test_extract_from_markdown(self):
        text = '```json\n{"answer": 42}\n```'
        result = extract_json_content(text)
        assert result == {"answer": 42}

    def test_extract_array(self):
        text = '结果: [1, 2, 3, 4]'
        result = extract_json_content(text)
        assert result == [1, 2, 3, 4]

    def test_extract_no_json(self):
        assert extract_json_content("没有 JSON") is None

    def test_extract_critical_info_format(self):
        """模拟 MDocAgent 中 critical_info 格式"""
        text = '{"text": "关键文本信息", "image": "关键图像信息"}'
        result = extract_json_content(text)
        assert result == {"text": "关键文本信息", "image": "关键图像信息"}

    # ---- extract_value ----

    def test_extract_value_existing(self):
        data = '{"text": "文字线索", "image": "图片线索"}'
        assert extract_value(data, "text") == "文字线索"
        assert extract_value(data, "image") == "图片线索"

    def test_extract_value_missing(self):
        data = '{"text": "仅有文本"}'
        assert extract_value(data, "image", "默认") == "默认"

    # ---- safe_json_load / safe_json_dump ----

    def test_load_and_dump(self):
        data = {"test": 123, "nested": {"a": "b"}}

        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".json", delete=False, encoding="utf-8"
        ) as f:
            tmp_path = f.name

        try:
            # 写入
            assert safe_json_dump(data, tmp_path)

            # 读取
            loaded = safe_json_load(tmp_path)
            assert loaded == data
        finally:
            os.unlink(tmp_path)

    def test_load_nonexistent(self):
        assert safe_json_load("/nonexistent/path/file.json") is None
        assert safe_json_load("/nonexistent/file.json", default=[]) == []

    def test_load_invalid_json(self):
        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".json", delete=False, encoding="utf-8"
        ) as f:
            f.write("这不是 JSON {{{")
            tmp_path = f.name

        try:
            result = safe_json_load(tmp_path, default={})
            assert result == {}
        finally:
            os.unlink(tmp_path)

    def test_dump_creates_parent_dir(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            nested_path = os.path.join(tmpdir, "a", "b", "c", "test.json")
            assert safe_json_dump({"ok": True}, nested_path)
            loaded = safe_json_load(nested_path)
            assert loaded == {"ok": True}


def run_tests():
    tester = TestJsonUtils()
    tests = [
        ("解析合法 JSON", tester.test_parse_valid),
        ("非法 JSON 返回默认值", tester.test_parse_invalid_returns_default),
        ("None 输入处理", tester.test_parse_none_input),
        ("解析复杂 JSON", tester.test_parse_complex),
        ("从混合文本提取 JSON", tester.test_extract_from_mixed_text),
        ("从 Markdown 提取 JSON", tester.test_extract_from_markdown),
        ("提取 JSON 数组", tester.test_extract_array),
        ("无 JSON 返回 None", tester.test_extract_no_json),
        ("类似 critical_info 格式", tester.test_extract_critical_info_format),
        ("提取指定 key 值", tester.test_extract_value_existing),
        ("缺失 key 返回默认值", tester.test_extract_value_missing),
        ("文件读写往返", tester.test_load_and_dump),
        ("文件不存在容错", tester.test_load_nonexistent),
        ("非法 JSON 文件容错", tester.test_load_invalid_json),
        ("自动创建父目录", tester.test_dump_creates_parent_dir),
    ]

    passed = 0
    for name, test_func in tests:
        try:
            test_func()
            print(f"  [OK] {name}")
            passed += 1
        except Exception as e:
            print(f"  [FAIL] {name}: {e}")

    print(f"\n  通过: {passed}/{len(tests)}")
    return passed == len(tests)


if __name__ == "__main__":
    success = run_tests()
    exit(0 if success else 1)
