"""
WisdomHub — BaseAgent (Phase 4)

统一 Agent 抽象基类。

与 Phase 1 旧 BaseAgent 的区别:
- 旧: run(AgentInput) → AgentOutput (单一输入输出)
- 新: execute(AgentState) → AgentState (State 驱动)
- 新: Agent 只负责任务理解/流程控制/能力调用
- 新: Agent 禁止直接访问数据库/向量库/Embedding 模型

设计原则:
1. State 驱动 — 所有通信通过 AgentState
2. 依赖注入 — Model/Retriever/Processor 通过构造函数注入
3. 单一职责 — 一个 Agent 只做一件事
4. 可组合 — Agent 可以组合成 Workflow DAG
"""

from __future__ import annotations

import sys
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Optional

_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from agents.core.state import AgentState, AgentRole, AgentStatus
from utils.logger import get_logger

logger = get_logger(__name__)


class BaseAgent(ABC):
    """
    Agent 抽象基类 (Phase 4)。

    所有 Agent 必须:
    1. 实现 execute(state: AgentState) → AgentState
    2. 通过构造函数接收依赖 (Provider/Retriever/Processor)
    3. 不自己创建 Model/Retriever/Processor
    4. 不直接访问数据库/向量库

    用法:
        class MyAgent(BaseAgent):
            role = AgentRole.RAG

            def execute(self, state: AgentState) -> AgentState:
                # 读取 state
                query = state.query
                # 执行逻辑 (委托给注入的 Provider)
                result = self.provider.do_something(query)
                # 更新 state
                state.retrieved_docs = result
                return state
    """

    role: AgentRole = AgentRole.PLANNER
    """Agent 角色 (子类覆盖)"""

    def __init__(self, name: Optional[str] = None):
        self._name = name or self.__class__.__name__

    @property
    def name(self) -> str:
        return self._name

    @abstractmethod
    def execute(self, state: AgentState) -> AgentState:
        """
        执行 Agent 核心逻辑。

        Args:
            state: 当前 AgentState

        Returns:
            更新后的 AgentState

        Raises:
            ValueError: 输入无效
        """
        ...

    def validate(self, state: AgentState) -> bool:
        """
        验证输入是否满足执行条件。

        基类默认: query 不为空。

        Args:
            state: 当前状态

        Returns:
            True 如果可以执行
        """
        return state.is_ready()

    def pre_execute(self, state: AgentState) -> AgentState:
        """执行前 Hook (子类可覆盖)"""
        state.status = AgentStatus.RUNNING
        state.current_step = self.role.value
        logger.info("[%s] 开始执行", self.name)
        return state

    def post_execute(self, state: AgentState, success: bool = True) -> AgentState:
        """执行后 Hook (子类可覆盖)"""
        if success and state.status != AgentStatus.FAILED:
            state.status = AgentStatus.COMPLETED
        state.add_to_history(self.role.value, str(state.to_summary()))
        logger.info("[%s] 执行完成 (status=%s)", self.name, state.status.value)
        return state

    def cleanup(self) -> None:
        """清理资源"""
        pass

    def __repr__(self) -> str:
        return f"<{self.role.value}:{self.name}>"
