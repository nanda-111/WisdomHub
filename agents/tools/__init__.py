"""
WisdomHub — Tool System

Agent 工具调用系统。

Agent 只能通过 Tool 调用外部能力:
- 数据库查询
- API 调用
- 计算工具
- 文件操作
"""
from agents.tools.base import BaseTool, ToolResult

__all__ = ["BaseTool", "ToolResult"]
