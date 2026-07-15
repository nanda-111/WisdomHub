"""
WisdomHub — LLM Trace (Model Observability)

记录每次 LLM 调用:
- model name
- prompt hash (去重)
- token 用量
- latency (ms)
- 成本估算 ($)
"""

import hashlib
import sys
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from utils.logger import get_logger

logger = get_logger(__name__)

# 价格表 ($/1K tokens) — 2026 参考值
PRICING = {
    "gpt-4o":        {"input": 0.0025, "output": 0.01},
    "gpt-4o-mini":   {"input": 0.00015, "output": 0.0006},
    "gpt-4":         {"input": 0.03, "output": 0.06},
    "default":       {"input": 0.001, "output": 0.002},
}


@dataclass
class LLMCallRecord:
    """单次 LLM 调用记录"""
    model: str = "unknown"
    prompt_hash: str = ""
    prompt_length: int = 0
    completion_length: int = 0
    latency_ms: float = 0.0
    cost_estimate: float = 0.0
    finish_reason: str = "unknown"
    timestamp: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "model": self.model,
            "prompt_hash": self.prompt_hash,
            "prompt_length": self.prompt_length,
            "completion_length": self.completion_length,
            "latency_ms": round(self.latency_ms, 2),
            "cost_estimate": round(self.cost_estimate, 6),
            "finish_reason": self.finish_reason,
            "timestamp": self.timestamp,
        }


class LLMTracer:
    """
    LLM 调用追踪器。

    用法:
        tracer = LLMTracer()
        with tracer.trace(model="gpt-4o", prompt="Hello") as ctx:
            response = model.generate(...)
            ctx.set_result(completion="World", finish_reason="stop")
        print(tracer.report())
    """

    def __init__(self):
        self._records: List[LLMCallRecord] = []

    @contextmanager
    def trace(self, model: str = "unknown", prompt: str = "", **meta):
        """追踪一次 LLM 调用"""
        start = time.perf_counter()
        prompt_hash = hashlib.md5(prompt.encode()).hexdigest()[:12] if prompt else ""

        ctx = {"model": model, "prompt_hash": prompt_hash, "prompt_length": len(prompt), "meta": meta}

        try:
            yield ctx
        finally:
            elapsed = (time.perf_counter() - start) * 1000
            record = LLMCallRecord(
                model=ctx.get("model", model),
                prompt_hash=prompt_hash,
                prompt_length=len(prompt),
                completion_length=ctx.get("completion_length", 0),
                latency_ms=elapsed,
                cost_estimate=self._estimate_cost(
                    model, len(prompt), ctx.get("completion_length", 0)
                ),
                finish_reason=ctx.get("finish_reason", "unknown"),
                timestamp=time.strftime("%Y-%m-%dT%H:%M:%S"),
                metadata=meta,
            )
            self._records.append(record)

    def _estimate_cost(self, model: str, prompt_len: int, completion_len: int) -> float:
        pricing = PRICING.get(model, PRICING["default"])
        input_cost = (prompt_len / 1000) * pricing["input"]
        output_cost = (completion_len / 1000) * pricing["output"]
        return input_cost + output_cost

    def report(self) -> Dict[str, Any]:
        """生成 LLM 调用报告"""
        if not self._records:
            return {"calls": 0, "total_cost": 0}
        return {
            "calls": len(self._records),
            "total_latency_ms": round(sum(r.latency_ms for r in self._records), 2),
            "total_cost": round(sum(r.cost_estimate for r in self._records), 6),
            "by_model": self._by_model(),
            "records": [r.to_dict() for r in self._records[-10:]],
        }

    def _by_model(self) -> dict:
        result = {}
        for r in self._records:
            if r.model not in result:
                result[r.model] = {"calls": 0, "cost": 0, "latency_ms": 0}
            result[r.model]["calls"] += 1
            result[r.model]["cost"] += r.cost_estimate
            result[r.model]["latency_ms"] += r.latency_ms
        return result

    def reset(self):
        self._records.clear()


# 全局实例
_llm_tracer = LLMTracer()


def get_llm_tracer() -> LLMTracer:
    return _llm_tracer
