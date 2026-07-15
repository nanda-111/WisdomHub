"""
WisdomHub — 并发压力测试

测试:
- API 并发请求
- 任务队列吞吐量
- Workflow 执行稳定性

用法:
    python tests/load/test_concurrency.py

依赖: pip install httpx
"""

import sys
import time
import concurrent.futures
from pathlib import Path
from typing import List, Dict

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))


def test_queue_throughput(num_tasks: int = 100):
    """测试任务队列吞吐量"""
    print(f"\n--- Queue Throughput Test ({num_tasks} tasks) ---")

    from task_queue.task_queue import ThreadQueue, get_queue

    q = ThreadQueue(max_workers=8)
    processed = []

    def handler(task):
        processed.append(task["task_id"])

    q.register_handler("benchmark", handler)

    start = time.perf_counter()
    for i in range(num_tasks):
        q.enqueue("benchmark", {"idx": i})
    elapsed = time.perf_counter() - start

    q.shutdown()
    time.sleep(0.5)

    rate = num_tasks / elapsed if elapsed > 0 else 0
    print(f"  Enqueued: {num_tasks} tasks in {elapsed:.2f}s ({rate:.0f}/s)")
    assert len(processed) == num_tasks, f"Expected {num_tasks}, got {len(processed)}"
    print("  [OK] Throughput test passed")


def test_workflow_execution(num_runs: int = 20):
    """测试 Workflow 并发执行"""
    print(f"\n--- Workflow Concurrency Test ({num_runs} runs) ---")

    from workflow.state import AgentState
    from workflow.graph import WorkflowGraph
    from agents.core.base_agent import BaseAgent, AgentInput, AgentOutput

    class FastAgent(BaseAgent):
        def run(self, input_data, **kwargs):
            return AgentOutput(content=f"Result: {input_data.query[:20]}", agent_name="FastAgent")

    # Build minimal graph
    g = WorkflowGraph("bench")
    agent = FastAgent()

    def node_fn(state, **kw):
        state.final_answer = f"Answer: {state.query}"
        return state

    g.add_node("step", node_fn)
    g.set_entry_point("step")
    g.set_finish_point("step")

    def run_one(query: str) -> float:
        s = time.perf_counter()
        state = AgentState(query=query)
        g.invoke(state)
        return time.perf_counter() - s

    start = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        latencies = list(pool.map(run_one, [f"Query {i}" for i in range(num_runs)]))
    elapsed = time.perf_counter() - start

    avg_latency = sum(latencies) / len(latencies) * 1000
    rate = num_runs / elapsed if elapsed > 0 else 0
    print(f"  Runs: {num_runs}, Total: {elapsed:.2f}s ({rate:.0f}/s)")
    print(f"  Avg latency: {avg_latency:.2f}ms")
    print("  [OK] Workflow concurrency test passed")


def test_jwt_throughput(num_tokens: int = 500):
    """测试 JWT 创建/验证吞吐量"""
    print(f"\n--- JWT Throughput Test ({num_tokens} tokens) ---")

    from auth.jwt_handler import create_token, verify_token

    start = time.perf_counter()
    for i in range(num_tokens):
        token = create_token(f"user_{i}", role="user")
        payload = verify_token(token)
        assert payload is not None
    elapsed = time.perf_counter() - start

    rate = num_tokens / elapsed if elapsed > 0 else 0
    print(f"  Created+verified: {num_tokens} tokens in {elapsed:.2f}s ({rate:.0f}/s)")
    print("  [OK] JWT throughput test passed")


def run_all():
    print("=" * 60)
    print("WisdomHub — Load Tests")
    print("=" * 60)

    test_queue_throughput(100)
    test_workflow_execution(20)
    test_jwt_throughput(500)

    print("\n" + "=" * 60)
    print("All load tests passed")
    print("=" * 60)


if __name__ == "__main__":
    run_all()
