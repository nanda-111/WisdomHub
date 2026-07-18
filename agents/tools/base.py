"""
WisdomHub — BaseTool (Tool System)

Agent 只能通过 Tool 调用外部能力。

设计原则:
1. Tool 封装外部能力 (数据库/API/计算)
2. Agent 通过 Tool 间接调用，不直接访问
3. Tool 返回统一 ToolResult
4. 支持 Tool Registry 动态注册

用法:
    @register_tool("calculator")
    class CalculatorTool(BaseTool):
        def execute(self, **params) -> ToolResult:
            ...
"""

from __future__ import annotations

import sys
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, Optional

_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from utils.logger import get_logger

logger = get_logger(__name__)


@dataclass
class ToolResult:
    """工具执行结果"""
    success: bool = True
    data: Any = None
    error: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "success": self.success,
            "data": str(self.data)[:500] if self.data else None,
            "error": self.error,
        }


class BaseTool(ABC):
    """
    Tool 抽象基类。

    子类必须实现:
    - name: 工具名称
    - description: 工具描述 (LLM 可见)
    - parameters: 参数 Schema (JSON Schema 格式)
    - execute(): 执行逻辑
    """

    name: str = "base_tool"
    description: str = "Base tool"
    parameters: Dict[str, Any] = {}

    def __init__(self):
        pass

    @abstractmethod
    def execute(self, **params: Any) -> ToolResult:
        """
        执行工具。

        Args:
            **params: 工具参数

        Returns:
            ToolResult
        """
        ...

    def validate_params(self, params: dict) -> bool:
        """验证参数"""
        required = self.parameters.get("required", [])
        for key in required:
            if key not in params:
                logger.warning("Tool %s: 缺少必需参数 %s", self.name, key)
                return False
        return True

    def to_llm_description(self) -> dict:
        """生成 LLM 可用的工具描述 (OpenAI Function Calling 格式)"""
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }

    def __repr__(self) -> str:
        return f"<Tool:{self.name}>"


# ── Tool Registry ──

class ToolRegistry:
    """工具注册表"""

    def __init__(self):
        self._tools: Dict[str, BaseTool] = {}

    def register(self, tool: BaseTool) -> None:
        self._tools[tool.name] = tool
        logger.info("Tool 已注册: %s", tool.name)

    def get(self, name: str) -> Optional[BaseTool]:
        return self._tools.get(name)

    def list_names(self) -> list:
        return list(self._tools.keys())

    def execute(self, name: str, **params) -> ToolResult:
        tool = self.get(name)
        if not tool:
            return ToolResult(success=False, error=f"Tool '{name}' not found")
        try:
            return tool.execute(**params)
        except Exception as e:
            return ToolResult(success=False, error=str(e))

    def to_llm_functions(self) -> list:
        return [t.to_llm_description() for t in self._tools.values()]


# 全局注册表
_tool_registry = ToolRegistry()


def get_tool_registry() -> ToolRegistry:
    return _tool_registry


def register_tool(name: str) -> Callable:
    """装饰器: 注册 Tool"""
    def decorator(cls):
        cls.name = name
        _tool_registry.register(cls())
        return cls
    return decorator
