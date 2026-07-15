"""
WisdomHub — Request / Workflow / Agent Tracing

提供请求链路追踪能力。

用法:
    tracer = RequestTracer()
    with tracer.trace_request(request_id="req_123"):
        with tracer.trace_workflow("planner"):
            ...
        with tracer.trace_agent("retrieval"):
            ...
    print(tracer.report())
"""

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


@dataclass
class TraceSpan:
    """单个追踪 Span"""
    name: str
    span_type: str  # request / workflow / agent
    start_time: float = 0.0
    end_time: float = 0.0
    metadata: Dict[str, Any] = field(default_factory=dict)
    children: List["TraceSpan"] = field(default_factory=list)

    @property
    def duration_ms(self) -> float:
        return (self.end_time - self.start_time) * 1000 if self.end_time else 0


class Tracer:
    """追踪器基类"""

    def __init__(self, name: str = "tracer"):
        self._name = name
        self._spans: List[TraceSpan] = []
        self._stack: List[TraceSpan] = []

    @contextmanager
    def span(self, name: str, span_type: str = "workflow", **metadata):
        """创建一个追踪 Span"""
        span = TraceSpan(name=name, span_type=span_type, start_time=time.perf_counter(), metadata=metadata)
        self._spans.append(span)
        self._stack.append(span)

        logger.debug("Tracer: start %s", name)
        try:
            yield span
        finally:
            span.end_time = time.perf_counter()
            if self._stack:
                self._stack.pop()
            logger.debug("Tracer: end %s (%.1fms)", name, span.duration_ms)

    def report(self) -> Dict[str, Any]:
        """生成追踪报告"""
        return {
            "tracer": self._name,
            "span_count": len(self._spans),
            "total_duration_ms": sum(s.duration_ms for s in self._spans),
            "spans": [
                {
                    "name": s.name,
                    "type": s.span_type,
                    "duration_ms": round(s.duration_ms, 2),
                    "metadata": s.metadata,
                }
                for s in self._spans
            ],
        }


class RequestTracer(Tracer):
    """请求级追踪器"""

    def __init__(self, request_id: str = ""):
        super().__init__(name=f"request:{request_id}")
        self.request_id = request_id

    @contextmanager
    def trace_request(self, **meta):
        with self.span("request", "request", request_id=self.request_id, **meta) as s:
            yield s

    @contextmanager
    def trace_workflow(self, node_name: str):
        with self.span(node_name, "workflow") as s:
            yield s

    @contextmanager
    def trace_agent(self, agent_name: str):
        with self.span(agent_name, "agent") as s:
            yield s


class WorkflowTracer(Tracer):
    """Workflow 级追踪器"""

    def __init__(self, session_id: str = ""):
        super().__init__(name=f"workflow:{session_id}")
        self.session_id = session_id
