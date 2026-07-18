"""
WisdomHub — LLM Token Manager

Token 统计 + 模型路由 + 成本估算。

特性:
- 记录每次 LLM 调用的 token 用量
- 简单问题 → 小模型 (节省成本)
- 复杂推理 → 大模型 (保证质量)
- 成本追踪

用法:
    mgr = TokenManager()
    model = mgr.route_query("hello")
    # → "gpt-4o-mini" (简单)

    with mgr.track("gpt-4o") as ctx:
        response = llm.generate(...)
        ctx.set_usage(100, 50)  # prompt_tokens, completion_tokens

    print(mgr.report())
    # → {"total_calls": 42, "total_cost": 0.15, ...}
"""

from __future__ import annotations

import sys
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from utils.logger import get_logger

logger = get_logger(__name__)

# 价格表 ($/1M tokens)
PRICING = {
    "gpt-4o":          {"input": 2.50, "output": 10.00},
    "gpt-4o-mini":     {"input": 0.15, "output": 0.60},
    "gpt-4":           {"input": 30.00, "output": 60.00},
    "qwen-max":        {"input": 2.80, "output": 11.20},
    "bge-m3":          {"input": 0.0, "output": 0.0},
    "default":         {"input": 1.00, "output": 2.00},
}

@dataclass
class LLMUsage:
    """单次 LLM 调用用量"""
    model: str = ""
    prompt_tokens: int = 0
    completion_tokens: int = 0
    latency_ms: float = 0.0
    cost: float = 0.0
    timestamp: str = ""

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens


class TokenManager:
    """
    Token 管理器。

    功能:
    - 模型路由 (简单→小模型, 复杂→大模型)
    - Token 统计
    - 成本估算
    """

    # 简单问题关键词 (触发小模型)
    SIMPLE_KEYWORDS = ["你好", "hi", "hello", "谢谢", "thanks", "是什么", "what is"]

    # 复杂问题关键词 (触发大模型)
    COMPLEX_KEYWORDS = [
        "分析", "评估", "对比", "总结", "建议", "原因", "为什么",
        "analyze", "evaluate", "compare", "summarize", "recommend",
        "风险", "预测", "优化", "设计", "架构", "方案",
    ]

    def __init__(
        self,
        small_model: str = "gpt-4o-mini",
        large_model: str = "gpt-4o",
    ):
        self.small_model = small_model
        self.large_model = large_model
        self._usages: List[LLMUsage] = []

    def route_query(self, query: str) -> str:
        """
        根据查询复杂度路由模型。

        Args:
            query: 用户查询

        Returns:
            模型名称
        """
        query_lower = query.lower()

        # 简单关键词 → 小模型
        if any(kw in query_lower for kw in self.SIMPLE_KEYWORDS) and len(query) < 20:
            return self.small_model

        # 复杂关键词 → 大模型
        if any(kw in query_lower for kw in self.COMPLEX_KEYWORDS):
            return self.large_model

        # 默认: 中等长度→小模型, 长查询→大模型
        return self.large_model if len(query) > 100 else self.small_model

    @contextmanager
    def track(self, model: str = "unknown"):
        """追踪一次 LLM 调用"""
        t_start = time.perf_counter()
        usage = LLMUsage(model=model, timestamp=datetime.now().isoformat())
        ctx = {"usage": usage}

        try:
            yield ctx
        finally:
            usage.latency_ms = (time.perf_counter() - t_start) * 1000
            usage.prompt_tokens = ctx.get("prompt_tokens", 0)
            usage.completion_tokens = ctx.get("completion_tokens", 0)
            usage.cost = self._estimate_cost(model, usage.prompt_tokens, usage.completion_tokens)
            self._usages.append(usage)

    def report(self) -> Dict[str, Any]:
        """生成用量报告"""
        if not self._usages:
            return {"total_calls": 0, "total_tokens": 0, "total_cost": 0}

        total_tokens = sum(u.total_tokens for u in self._usages)
        total_cost = sum(u.cost for u in self._usages)
        total_latency = sum(u.latency_ms for u in self._usages)

        by_model = {}
        for u in self._usages:
            if u.model not in by_model:
                by_model[u.model] = {"calls": 0, "tokens": 0, "cost": 0}
            by_model[u.model]["calls"] += 1
            by_model[u.model]["tokens"] += u.total_tokens
            by_model[u.model]["cost"] += u.cost

        return {
            "total_calls": len(self._usages),
            "total_tokens": total_tokens,
            "total_cost": round(total_cost, 6),
            "avg_latency_ms": round(total_latency / len(self._usages), 2),
            "by_model": {
                k: {**v, "avg_cost_per_call": round(v["cost"] / v["calls"], 6)}
                for k, v in by_model.items()
            },
        }

    def _estimate_cost(self, model: str, prompt_tokens: int, completion_tokens: int) -> float:
        pricing = PRICING.get(model, PRICING["default"])
        return (prompt_tokens / 1_000_000) * pricing["input"] + \
               (completion_tokens / 1_000_000) * pricing["output"]
