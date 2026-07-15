"""
WisdomHub — BaseAgent 抽象基类

与旧 agents/base_agent.py 的区别:
- 旧: Agent 创建 Model + 包含 eval + importlib 动态加载
- 新: BaseAgent 通过依赖注入接收 Provider/Retriever/Processor
- 旧: predict(question, texts, images) → (str, list)
- 新: run(input: AgentInput) → AgentOutput

设计原则:
1. Agent 不创建 Model — 通过构造函数注入
2. Agent 不操作配置 — 由外部管理
3. Agent 不管理消息 — 由调用方维护
4. 单一职责 — 每个 Agent 只做一件事
"""

import sys
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from utils.logger import get_logger

logger = get_logger(__name__)


@dataclass
class AgentInput:
    """
    Agent 标准输入。

    替代旧代码中的 question + texts + images 分散参数。
    """

    query: str
    """用户问题/任务描述"""

    context: List[str] = field(default_factory=list)
    """检索到的文本上下文 (每段一条)"""

    images: List[str] = field(default_factory=list)
    """图片文件路径列表"""

    metadata: Dict[str, Any] = field(default_factory=dict)
    """额外元数据 (文档ID, 页面索引, 语言等)"""

    @property
    def has_context(self) -> bool:
        return len(self.context) > 0

    @property
    def has_images(self) -> bool:
        return len(self.images) > 0

    @classmethod
    def from_legacy(
        cls,
        question: str,
        texts: Optional[List[str]] = None,
        images: Optional[List[str]] = None,
        **metadata,
    ) -> "AgentInput":
        """从旧格式创建 AgentInput (兼容迁移)"""
        return cls(
            query=question,
            context=texts or [],
            images=images or [],
            metadata=metadata,
        )


@dataclass
class AgentOutput:
    """
    Agent 标准输出。

    替代旧代码中的 (response_str, messages_list) 元组。
    """

    content: str
    """Agent 输出的主要内容"""

    agent_name: str = "unknown"
    """产生此输出的 Agent 名称"""

    confidence: float = 1.0
    """置信度 (0-1)"""

    metadata: Dict[str, Any] = field(default_factory=dict)
    """额外元数据 (中间推理步骤、token 用量等)"""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "content": self.content[:200] if len(self.content) > 200 else self.content,
            "agent_name": self.agent_name,
            "confidence": self.confidence,
            "metadata": self.metadata,
        }

    def __repr__(self) -> str:
        preview = self.content[:40] + "..." if len(self.content) > 40 else self.content
        return f"AgentOutput(agent='{self.agent_name}', content='{preview}')"


class BaseAgent(ABC):
    """
    Agent 抽象基类。

    所有新 Agent 必须:
    1. 实现 run() 方法
    2. 通过构造函数接收依赖
    3. 不自己创建 Model / Retriever / Processor

    用法:
        class MyAgent(BaseAgent):
            def __init__(self, model_provider):
                self.model = model_provider

            def run(self, input: AgentInput) -> AgentOutput:
                response = self.model.generate([...])
                return AgentOutput(content=response.content, agent_name=self.name)
    """

    def __init__(self, name: Optional[str] = None):
        self._name = name or self.__class__.__name__

    @property
    def name(self) -> str:
        """Agent 名称"""
        return self._name

    @abstractmethod
    def run(self, input_data: AgentInput, **kwargs) -> AgentOutput:
        """
        执行 Agent 核心逻辑。

        Args:
            input_data: 标准化输入
            **kwargs:   Agent 特定参数

        Returns:
            AgentOutput
        """
        ...

    def validate(self, input_data: AgentInput) -> bool:
        """
        验证输入是否满足 Agent 运行条件。

        基类默认: query 不为空即可。

        Args:
            input_data: 待验证的输入

        Returns:
            True 如果输入有效
        """
        return bool(input_data.query.strip())

    def cleanup(self) -> None:
        """清理 Agent 资源"""
        pass

    def __repr__(self) -> str:
        return f"<{self.name}>"
