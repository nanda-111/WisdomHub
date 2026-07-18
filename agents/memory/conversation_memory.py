"""
WisdomHub — Conversation Memory (Phase 4)

对话记忆管理。

支持:
- 短期记忆: 当前对话窗口 (最近 N 轮)
- 长期记忆: 用户历史摘要 (Redis 预留)

接口:
- add_message(): 添加一轮对话
- get_context(): 获取格式化的历史上下文
- summarize(): 调用 LLM 生成摘要

存储:
- 当前: 内存 (开发)
- 未来: Redis (生产)
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from utils.logger import get_logger

logger = get_logger(__name__)


class ConversationMemory:
    """
    对话记忆。

    用法:
        memory = ConversationMemory(max_turns=10)
        memory.add("user", "请假怎么办？")
        memory.add("assistant", "请假需要提前三天...")
        context = memory.get_context()  # 格式化历史
    """

    def __init__(
        self,
        max_turns: int = 10,
        model_provider: Optional[Any] = None,
        config: Optional[Any] = None,
    ):
        """
        Args:
            max_turns:      最大保留对话轮数
            model_provider: LLM Provider (用于摘要)
            config:         额外配置
        """
        self.max_turns = max_turns
        self.model = model_provider
        self.config = config
        self._messages: List[Dict[str, str]] = []
        self._summary: str = ""

    # ── 公共接口 ──

    def add(self, role: str, content: str) -> None:
        """
        添加一条消息。

        Args:
            role:    角色 (user / assistant / system)
            content: 消息内容
        """
        self._messages.append({
            "role": role,
            "content": content[:2000],  # 限制单条长度
        })

        # 超过最大轮数 → 生成摘要
        if len(self._messages) > self.max_turns * 2:
            self._compress()

    def get_context(self, max_tokens: int = 2000) -> str:
        """
        获取格式化的对话历史上下文。

        Args:
            max_tokens: 最大 token 数 (估算)

        Returns:
            格式化的历史文本
        """
        if not self._messages:
            return ""

        parts = []
        if self._summary:
            parts.append(f"[Conversation Summary]: {self._summary}\n")

        # 最近的消息
        recent = self._messages[-(self.max_turns * 2):]
        for msg in recent:
            role_label = "User" if msg["role"] == "user" else "Assistant"
            parts.append(f"{role_label}: {msg['content']}")

        return "\n".join(parts)

    def summarize(self, query: str = "") -> str:
        """
        生成对话摘要。

        Args:
            query: 当前查询 (用于上下文化摘要)

        Returns:
            摘要文本
        """
        if not self._messages:
            return ""

        if self.model:
            return self._llm_summarize(query)

        return self._simple_summarize()

    def clear(self) -> None:
        """清除记忆"""
        self._messages.clear()
        self._summary = ""

    @property
    def message_count(self) -> int:
        return len(self._messages)

    # ── 内部方法 ──

    def _compress(self) -> None:
        """压缩历史 → 摘要"""
        older = self._messages[:-self.max_turns * 2]
        if older:
            self._summary = self.summarize()
            self._messages = self._messages[-self.max_turns * 2:]
            logger.info("Memory: 压缩 %d 条消息 → 摘要", len(older))

    def _simple_summarize(self) -> str:
        """简单摘要: 提取用户问题"""
        user_msgs = [m["content"] for m in self._messages if m["role"] == "user"]
        if not user_msgs:
            return ""
        topics = "; ".join(m[:80] for m in user_msgs[-5:])
        return f"Previous topics: {topics}"

    def _llm_summarize(self, query: str) -> str:
        """LLM 摘要"""
        context = "\n".join(
            f"{m['role']}: {m['content'][:300]}"
            for m in self._messages[-20:]
        )
        prompt = (
            f"Summarize the following conversation history in 2-3 sentences. "
            f"Focus on topics relevant to the current query: '{query}'\n\n"
            f"Conversation:\n{context}\n\nSummary:"
        )
        try:
            messages = [{"role": "user", "content": prompt}]
            response = self.model.generate(messages)
            return response.content.strip()
        except Exception as e:
            logger.warning("LLM 摘要失败: %s", e)
            return self._simple_summarize()
