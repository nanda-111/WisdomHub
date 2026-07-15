"""
WisdomHub — 统一模型响应

提供标准化的模型输出格式，替代旧代码中的 (response, messages) 元组。

设计原则:
1. 不可变 — 使用 @dataclass(frozen=True)
2. 可选字段 — messages/history 仅在需要对话历史时填充
3. 元数据 — 包含模型名、token 用量、耗时等
"""

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


@dataclass(frozen=True)
class ModelResponse:
    """
    统一的模型响应对象。

    替代旧代码中的 (str, list) 元组。
    所有 Provider.generate() / generate_with_image() 必须返回此对象。

    Attributes:
        content:    生成的文本内容（核心字段）
        messages:   完整的对话历史（可选，用于多轮对话）
        model_name: 模型名称
        finish_reason: 结束原因（stop/length/error）
        usage:      token 用量信息
        metadata:   额外的模型特定元数据
    """

    content: str
    """模型生成的文本内容"""

    messages: Optional[List[Dict[str, Any]]] = None
    """完整的对话历史（包含用户消息和助手回复）"""

    model_name: str = "unknown"
    """产生此响应的模型名称"""

    finish_reason: str = "stop"
    """结束原因: 'stop' | 'length' | 'error'"""

    usage: Optional[Dict[str, int]] = None
    """Token 用量: {"prompt_tokens": N, "completion_tokens": M, "total_tokens": T}"""

    metadata: Dict[str, Any] = field(default_factory=dict)
    """额外的模型特定元数据"""

    @property
    def text(self) -> str:
        """content 的别名（兼容性）"""
        return self.content

    def is_empty(self) -> bool:
        """检查响应是否为空"""
        return not self.content or len(self.content.strip()) == 0

    def is_error(self) -> bool:
        """检查是否为错误响应"""
        return self.finish_reason == "error"

    def to_dict(self) -> Dict[str, Any]:
        """导出为字典（用于 JSON 序列化）"""
        return {
            "content": self.content,
            "model_name": self.model_name,
            "finish_reason": self.finish_reason,
            "usage": self.usage,
            "metadata": self.metadata,
        }

    @classmethod
    def from_legacy(
        cls,
        result: tuple,
        model_name: str = "unknown",
    ) -> "ModelResponse":
        """
        从旧代码的 (response_str, messages_list) 元组创建 ModelResponse。

        用于 Provider 适配层 — 将旧模型输出转换为新格式。

        Args:
            result:     (str, list) 元组
            model_name: 模型名称

        Returns:
            ModelResponse 实例
        """
        if isinstance(result, tuple) and len(result) >= 2:
            return cls(
                content=str(result[0]) if result[0] else "",
                messages=result[1] if isinstance(result[1], list) else None,
                model_name=model_name,
            )
        # 兼容非元组返回值
        return cls(
            content=str(result),
            model_name=model_name,
        )

    @classmethod
    def error(cls, error_message: str, model_name: str = "unknown") -> "ModelResponse":
        """创建错误响应"""
        return cls(
            content="",
            model_name=model_name,
            finish_reason="error",
            metadata={"error": error_message},
        )

    def __bool__(self) -> bool:
        """bool 检查：非空且非错误时为 True"""
        return not self.is_empty() and not self.is_error()

    def __str__(self) -> str:
        return self.content

    def __repr__(self) -> str:
        preview = self.content[:50] + "..." if len(self.content) > 50 else self.content
        return (
            f"ModelResponse(model={self.model_name}, "
            f"finish={self.finish_reason}, "
            f"content='{preview}')"
        )
