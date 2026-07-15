"""
WisdomHub — Agent Registry

替代旧代码中的 self.agents[0]/self.agents[1]/self.agents[-1] 数组索引访问。

支持:
- 按名称注册/查找 Agent
- 按类型过滤 Agent
- 运行时动态添加/移除

用法:
    from agents.registry import AgentRegistry

    registry = AgentRegistry()
    registry.register("retrieval", retrieval_agent)
    registry.register("vision", vision_agent)

    agent = registry.get("retrieval")
    result = agent.run(input_data)
"""

import sys
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Type

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from agents.core.base_agent import BaseAgent
from utils.logger import get_logger

logger = get_logger(__name__)


class AgentRegistryError(Exception):
    """Agent 注册/查找异常"""
    pass


class AgentRegistry:
    """
    Agent 注册表 — 按名称管理 Agent 实例。

    替代 MultiAgentSystem 中的 self.agents: List[Agent] 列表模式。

    特性:
    - 按名称查找 (而非索引)
    - 类型安全
    - 支持迭代和批量操作
    """

    def __init__(self):
        self._agents: Dict[str, BaseAgent] = {}

    # ---- 注册 ----

    def register(self, name: str, agent: BaseAgent) -> None:
        """
        注册 Agent。

        Args:
            name:  Agent 名称 (如 "retrieval", "vision", "reasoning")
            agent: BaseAgent 实例

        Raises:
            AgentRegistryError: 名称已被注册
        """
        if name in self._agents:
            logger.warning("Agent '%s' 已注册，将被覆盖", name)
        self._agents[name] = agent
        logger.info("Agent 已注册: %s → %s", name, agent.name)

    def unregister(self, name: str) -> Optional[BaseAgent]:
        """移除 Agent。返回被移除的 Agent 或 None。"""
        return self._agents.pop(name, None)

    # ---- 查找 ----

    def get(self, name: str) -> BaseAgent:
        """
        按名称获取 Agent。

        Args:
            name: Agent 名称

        Returns:
            BaseAgent 实例

        Raises:
            AgentRegistryError: Agent 未注册
        """
        if name not in self._agents:
            available = list(self._agents.keys())
            raise AgentRegistryError(
                f"Agent '{name}' 未注册。可用: {available if available else '(空)'}"
            )
        return self._agents[name]

    def get_all(self) -> List[BaseAgent]:
        """获取所有已注册的 Agent"""
        return list(self._agents.values())

    def get_names(self) -> List[str]:
        """获取所有已注册 Agent 的名称"""
        return list(self._agents.keys())

    def has(self, name: str) -> bool:
        """检查 Agent 是否已注册"""
        return name in self._agents

    # ---- 批量操作 ----

    def run_all(
        self,
        input_data: Any,
        agent_names: Optional[List[str]] = None,
        **kwargs,
    ) -> Dict[str, Any]:
        """
        按顺序运行指定 Agent 并收集结果。

        Args:
            input_data:   AgentInput 实例
            agent_names:  要运行的 Agent 名称列表 (None = 所有)
            **kwargs:     传递给每个 Agent.run() 的参数

        Returns:
            {agent_name: AgentOutput} 字典
        """
        names = agent_names or self.get_names()
        results = {}
        for name in names:
            agent = self.get(name)
            try:
                results[name] = agent.run(input_data, **kwargs)
            except Exception as e:
                logger.error("Agent '%s' 运行失败: %s", name, e)
                from agents.core.base_agent import AgentOutput
                results[name] = AgentOutput(
                    content="",
                    agent_name=name,
                    confidence=0.0,
                    metadata={"error": str(e)},
                )
        return results

    def cleanup_all(self) -> None:
        """清理所有 Agent 资源"""
        for agent in self._agents.values():
            try:
                agent.cleanup()
            except Exception as e:
                logger.warning("Agent '%s' 清理失败: %s", agent.name, e)

    @property
    def count(self) -> int:
        return len(self._agents)

    def __contains__(self, name: str) -> bool:
        return self.has(name)

    def __len__(self) -> int:
        return len(self._agents)

    def __iter__(self) -> Iterator[str]:
        return iter(self._agents)

    def __repr__(self) -> str:
        agents_str = ", ".join(f"'{n}': {a.name}" for n, a in self._agents.items())
        return f"AgentRegistry({agents_str})"
