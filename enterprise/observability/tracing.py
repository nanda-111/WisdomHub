"""
WisdomHub — Agent Trace System

Agent 运行记录 (可观测性)。

记录内容:
- trace_id: 链路追踪 ID
- agent_name: Agent 名称
- user_id / tenant_id
- input / output
- latency_ms
- token_usage
- status
- metadata

存储: 内存 (开发) / 数据库 (生产)

用法:
    tracer = AgentTracer()
    with tracer.trace("rag_agent", user_id="u1", tenant_id="t1") as ctx:
        result = rag_agent.execute(state)
        ctx.set_output(str(result))
"""

from __future__ import annotations

import sys
import time
import uuid
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from utils.logger import get_logger

logger = get_logger(__name__)


@dataclass
class AgentTrace:
    """单次 Agent 执行记录"""
    trace_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    parent_trace_id: str = ""
    agent_name: str = ""
    step_name: str = ""
    user_id: str = ""
    tenant_id: str = ""
    request_id: str = ""

    # 输入输出
    input_summary: str = ""
    output_summary: str = ""

    # 性能
    latency_ms: float = 0.0
    token_usage: Dict[str, int] = field(default_factory=dict)  # {prompt_tokens, completion_tokens}

    # 状态
    status: str = "running"  # running / success / failed
    error: Optional[str] = None

    # 时间
    started_at: str = ""
    ended_at: str = ""

    # 扩展
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "trace_id": self.trace_id,
            "agent_name": self.agent_name,
            "step_name": self.step_name,
            "latency_ms": round(self.latency_ms, 2),
            "token_usage": self.token_usage,
            "status": self.status,
            "error": self.error,
            "started_at": self.started_at,
        }


class AgentTracer:
    """
    Agent 链路追踪器。

    用法:
        tracer = AgentTracer()
        with tracer.trace("rag_agent", user_id="u1") as ctx:
            result = execute()
            ctx["output"] = str(result)
    """

    def __init__(self):
        self._traces: List[AgentTrace] = []

    @contextmanager
    def trace(
        self,
        agent_name: str,
        step_name: str = "",
        user_id: str = "",
        tenant_id: str = "",
        request_id: str = "",
        **metadata,
    ):
        """创建追踪 span"""
        trace = AgentTrace(
            agent_name=agent_name,
            step_name=step_name or agent_name,
            user_id=user_id,
            tenant_id=tenant_id,
            request_id=request_id,
            started_at=datetime.now().isoformat(),
            metadata=metadata,
        )

        t_start = time.perf_counter()
        ctx: Dict[str, Any] = {"trace": trace}

        try:
            yield ctx
            trace.status = "success"
        except Exception as e:
            trace.status = "failed"
            trace.error = str(e)
            raise
        finally:
            trace.latency_ms = (time.perf_counter() - t_start) * 1000
            trace.ended_at = datetime.now().isoformat()
            trace.input_summary = str(ctx.get("input", ""))[:500]
            trace.output_summary = str(ctx.get("output", ""))[:500]
            if "token_usage" in ctx:
                trace.token_usage = ctx["token_usage"]
            self._traces.append(trace)

            logger.info(
                "[Trace] %s: %s (%.1fms, status=%s)",
                trace.agent_name, trace.step_name,
                trace.latency_ms, trace.status,
            )

    def report(self, limit: int = 50) -> Dict[str, Any]:
        """生成追踪报告"""
        traces = self._traces[-limit:]
        total_ms = sum(t.latency_ms for t in traces)
        failed = sum(1 for t in traces if t.status == "failed")

        return {
            "total_traces": len(self._traces),
            "recent_traces": len(traces),
            "total_latency_ms": round(total_ms, 2),
            "avg_latency_ms": round(total_ms / len(traces), 2) if traces else 0,
            "failed_count": failed,
            "success_rate": round((len(traces) - failed) / len(traces), 4) if traces else 1.0,
            "by_agent": self._by_agent(traces),
            "traces": [t.to_dict() for t in traces[-10:]],
        }

    def _by_agent(self, traces: List[AgentTrace]) -> dict:
        result: Dict[str, dict] = {}
        for t in traces:
            if t.agent_name not in result:
                result[t.agent_name] = {"count": 0, "total_ms": 0, "failed": 0}
            result[t.agent_name]["count"] += 1
            result[t.agent_name]["total_ms"] += t.latency_ms
            if t.status == "failed":
                result[t.agent_name]["failed"] += 1
        return {k: {**v, "avg_ms": round(v["total_ms"] / v["count"], 2)} for k, v in result.items()}
