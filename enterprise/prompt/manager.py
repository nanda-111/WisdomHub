"""
WisdomHub — Prompt Manager

集中 Prompt 管理。

特性:
- YAML 文件存储
- 版本管理
- 动态加载
- 变量替换

禁止 Prompt 硬编码在 Python。

用法:
    mgr = PromptManager()
    prompt = mgr.get("planner", version="v1")
    filled = mgr.fill("reasoning", query="xxx", context="yyy")
"""

from __future__ import annotations

import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from utils.logger import get_logger

logger = get_logger(__name__)


class PromptManager:
    """
    Prompt 管理器。

    目录结构:
        prompts/
        ├── planner.yaml
        ├── rag.yaml
        ├── reasoning.yaml
        ├── report.yaml
        └── vision.yaml

    用法:
        mgr = PromptManager(prompts_dir="prompts")
        prompt = mgr.get("planner")

        filled = mgr.fill("reasoning",
            question="请假怎么办？",
            context="员工手册...",
        )
    """

    def __init__(self, prompts_dir: str = "prompts"):
        self.prompts_dir = Path(prompts_dir)
        self._cache: Dict[str, Dict[str, Any]] = {}
        self._load_all()

    def _load_all(self) -> None:
        """加载所有 Prompt 文件"""
        if not self.prompts_dir.exists():
            logger.warning("Prompts 目录不存在: %s", self.prompts_dir)
            return

        try:
            import yaml
        except ImportError:
            logger.warning("pyyaml 未安装")
            return

        for yaml_file in self.prompts_dir.glob("*.yaml"):
            try:
                with open(yaml_file, "r", encoding="utf-8") as f:
                    data = yaml.safe_load(f)
                    name = yaml_file.stem
                    self._cache[name] = data or {}
            except Exception as e:
                logger.warning("加载 Prompt 失败: %s (%s)", yaml_file, e)

        logger.info("PromptManager: 加载 %d prompts", len(self._cache))

    def get(self, name: str, version: str = "default") -> Optional[str]:
        """
        获取 Prompt 文本。

        Args:
            name:    Prompt 名称 (如 "planner", "reasoning")
            version: 版本号 (默认读取 system_prompt 字段)

        Returns:
            Prompt 文本
        """
        entry = self._cache.get(name, {})
        if isinstance(entry, dict):
            return entry.get("system_prompt") or entry.get(name, {}).get("system_prompt", "")
        return str(entry) if entry else ""

    def fill(self, name: str, **variables) -> str:
        """
        获取 Prompt 并填充变量。

        Args:
            name:       Prompt 名称
            **variables: 变量键值对

        Returns:
            填充后的 Prompt 文本
        """
        template = self.get(name)
        if not template:
            logger.warning("Prompt 未找到: %s", name)
            return ""

        try:
            return template.format(**variables)
        except KeyError as e:
            logger.warning("Prompt 变量缺失: %s in %s", e, name)
            return template
        except Exception as e:
            logger.error("Prompt 填充失败: %s", e)
            return template

    def list_names(self) -> List[str]:
        return list(self._cache.keys())

    def reload(self) -> None:
        """重新加载所有 Prompt"""
        self._cache.clear()
        self._load_all()
        logger.info("PromptManager: 已重新加载")

    def get_all(self) -> Dict[str, Any]:
        """获取所有 Prompt (用于审核)"""
        return {
            name: self.get(name)[:200] + "..."
            for name in self._cache
        }
