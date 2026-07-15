"""
WisdomHub — Legacy Adapter

让新的 WorkflowGraph 兼容旧的 MDocAgent.predict() 接口。

用途:
- 旧代码调用 MDocAgent.predict(question, texts, images) → (answer, messages)
- 通过此适配器转换到新的 AgentState → WorkflowGraph.invoke(state) 路径

不删除 MDocAgent — 新旧路径并存。
"""

import sys
from pathlib import Path
from typing import Any, List, Optional, Tuple

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from workflow.state import AgentState
from workflow.graph import WorkflowGraph
from agents.core.base_agent import AgentInput, AgentOutput
from utils.logger import get_logger

logger = get_logger(__name__)


class LegacyAdapter:
    """
    旧 MDocAgent 接口兼容适配器。

    将旧调用风格转换为新 Workflow 调用:
    - 旧: predict(question, texts, images) → (answer_str, messages_list)
    - 新: WorkflowGraph.invoke(AgentState) → AgentState.final_answer

    用法:
        graph = create_default_workflow(...)
        adapter = LegacyAdapter(graph)
        answer, messages = adapter.predict(question, texts, images)
    """

    def __init__(self, workflow_graph: WorkflowGraph):
        self.graph = workflow_graph

    def predict(
        self,
        question: str,
        texts: Optional[List[str]] = None,
        images: Optional[List[str]] = None,
        top_k: int = 5,
    ) -> Tuple[str, List[dict]]:
        """
        兼容旧 MDocAgent.predict() 接口。

        Args:
            question: 用户问题
            texts:    检索到的文本列表
            images:   图片文件路径列表
            top_k:    检索 top_k

        Returns:
            (final_answer, messages) — 与旧格式一致
        """
        state = AgentState(
            query=question,
            context=texts or [],
            images=images or [],
        )

        logger.info("LegacyAdapter.predict() → Graph.invoke()")

        try:
            result_state = self.graph.invoke(state)

            answer = result_state.final_answer or ""
            # 构建兼容的消息格式
            messages = [
                {"role": "user", "content": question},
                {"role": "assistant", "content": answer},
            ]

            if result_state.errors:
                logger.warning("LegacyAdapter: 执行中有 %d 个错误", len(result_state.errors))

            return answer, messages

        except Exception as e:
            logger.error("LegacyAdapter.predict() 失败: %s", e)
            return "", [{"role": "error", "content": str(e)}]

    def predict_dataset(
        self,
        dataset,
        resume_path: Optional[str] = None,
    ) -> None:
        """
        兼容旧 MultiAgentSystem.predict_dataset() 接口。

        委托给旧流程 — 批量推理暂通过旧路径。

        Args:
            dataset:      BaseDataset 实例
            resume_path:  断点续传路径
        """
        logger.warning(
            "LegacyAdapter.predict_dataset() — 请使用旧 scripts/predict.py 进行批量推理。"
        )
