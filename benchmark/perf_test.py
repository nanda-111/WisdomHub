"""
WisdomHub — Performance Benchmark

RAG Pipeline 性能基准测试。

指标:
- Query → Retrieval 延迟
- Embedding 吞吐
- Agent 端到端延迟
- Token 消耗

用法:
    python benchmark/perf_test.py
"""

from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import Any, Dict, List

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from utils.logger import get_logger

logger = get_logger(__name__)


class Benchmark:
    """性能基准测试"""

    def __init__(self):
        self._results: List[Dict[str, Any]] = []

    def measure(self, name: str, fn, *args, warmup: int = 2, iterations: int = 10, **kwargs):
        """测量函数执行时间"""
        # Warmup
        for _ in range(warmup):
            try:
                fn(*args, **kwargs)
            except Exception:
                pass

        # Measure
        latencies = []
        for _ in range(iterations):
            t0 = time.perf_counter()
            try:
                fn(*args, **kwargs)
                latencies.append((time.perf_counter() - t0) * 1000)
            except Exception as e:
                logger.warning("Benchmark %s error: %s", name, e)

        if latencies:
            avg = sum(latencies) / len(latencies)
            self._results.append({
                "name": name,
                "avg_ms": round(avg, 2),
                "min_ms": round(min(latencies), 2),
                "max_ms": round(max(latencies), 2),
                "p95_ms": round(sorted(latencies)[int(len(latencies) * 0.95)], 2),
                "iterations": iterations,
            })
            logger.info("Benchmark %s: avg=%.1fms (p95=%.1fms)", name, avg, self._results[-1]["p95_ms"])

    def report(self) -> Dict[str, Any]:
        """生成报告"""
        return {
            "benchmarks": self._results,
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        }

    def print_report(self):
        """打印报告"""
        print("\n" + "=" * 60)
        print("WisdomHub Performance Benchmark")
        print("=" * 60)
        print(f"{'Operation':<30} {'Avg(ms)':<10} {'P95(ms)':<10} {'Min(ms)':<10}")
        print("-" * 60)
        for r in self._results:
            print(f"{r['name']:<30} {r['avg_ms']:<10.1f} {r['p95_ms']:<10.1f} {r['min_ms']:<10.1f}")
        print("=" * 60)


def run_basic_benchmark():
    """基础基准测试 (不需要外部服务)"""
    bm = Benchmark()

    # 1. TextCleaner
    from rag.offline.cleaner import TextCleaner
    cleaner = TextCleaner()
    sample_text = "Line 1\n\n\nLine 2\n\nLine 3\nShort\nGarbled\x00\x01\x02\n" * 10
    bm.measure("TextCleaner (1KB)", cleaner.clean_text, sample_text)

    # 2. RecursiveSplitter
    from rag.offline.splitter import RecursiveSplitter
    from rag.offline.models.document import Document, DocumentMetadata, SourceType

    splitter = RecursiveSplitter(chunk_size=500, chunk_overlap=50)
    doc = Document(id="bench", content="Hello world. This is a test. " * 100, source_type=SourceType.TEXT,
                   metadata=DocumentMetadata(source_type=SourceType.TEXT))
    bm.measure("RecursiveSplitter (2KB)", splitter.split, doc)

    # 3. QueryProcessor
    from rag.online.query.processor import QueryProcessor
    qp = QueryProcessor()
    bm.measure("QueryProcessor", qp.process, "员工请假流程是什么？")

    # 4. QueryRewrite
    from rag.online.query.rewrite import QueryRewriteService
    qr = QueryRewriteService(mode="rule")
    bm.measure("QueryRewrite (rule)", qr.rewrite, "员工请假流程是什么？")

    # 5. Sparse Retriever
    from rag.online.retriever.sparse import SparseRetriever
    sr = SparseRetriever()
    for i in range(100):
        sr.add_documents([{"id": f"c{i}", "document_id": "d1",
                           "content": f"Document content number {i} about various topics " * 5}])
    bm.measure("SparseRetriever (100 docs)", sr.search, "请假流程", top_k=10)

    # 6. RRF Fusion
    from rag.online.fusion.rrf import rrf_fusion
    from rag.online.schemas.retrieval import RetrievalResult

    dense = [RetrievalResult(chunk_id=f"c{i}", document_id="d1", content=f"C{i}", score=0.9 - i * 0.05)
             for i in range(50)]
    sparse = [RetrievalResult(chunk_id=f"c{i + 25}", document_id="d2", content=f"C{i + 25}", score=0.8 - i * 0.04)
              for i in range(50)]
    bm.measure("RRF Fusion (50+50)", rrf_fusion, dense, sparse, k=60, top_k=20)

    # 7. Context Builder
    from rag.online.context.builder import ContextBuilder
    cb = ContextBuilder(max_tokens=4000)
    results = [RetrievalResult(chunk_id=f"c{i}", document_id="d1", content=f"Context {i} " * 30, score=0.9)
               for i in range(10)]
    bm.measure("ContextBuilder (10 chunks)", cb.build, results)

    bm.print_report()
    return bm.report()


if __name__ == "__main__":
    run_basic_benchmark()
