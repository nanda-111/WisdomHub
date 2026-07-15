"""
WisdomHub — Chat Service

职责: 用户请求 → Workflow Runtime → 最终答案

不直接调用 Agent。
不管理配置。
"""

import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from workflow.state import AgentState
from utils.logger import get_logger

logger = get_logger(__name__)


class ChatService:
    """
    对话服务 — Workflow 调度的业务入口。

    用法:
        service = ChatService(workflow_graph)
        result = await service.chat(
            query="What is in this document?",
            context=["page text..."],
            images=["page.png"],
            session_id="sess_123",
        )
    """

    def __init__(self, workflow_graph):
        """
        Args:
            workflow_graph: WorkflowGraph 实例 (已注册节点和 Agent)
        """
        self.workflow = workflow_graph

    async def chat(
        self,
        query: str,
        context: Optional[List[str]] = None,
        images: Optional[List[str]] = None,
        session_id: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
        **kwargs,
    ) -> Dict[str, Any]:
        """
        执行对话。

        Args:
            query:      用户问题
            context:    预检索的文本上下文
            images:     图片文件路径
            session_id: 会话 ID
            metadata:   扩展参数
            **kwargs:   覆盖参数 (top_k, etc.)

        Returns:
            {
                "answer": str,
                "session_id": str,
                "history": list,
                "errors": list,
                "metadata": dict,
            }
        """
        state = AgentState(
            query=query,
            context=context or [],
            images=images or [],
            session_id=session_id or "",
            metadata=metadata or {},
        )

        logger.info("ChatService: query='%s', session='%s'", query[:60], state.session_id)

        try:
            result_state = self.workflow.invoke(state)

            return {
                "answer": result_state.final_answer,
                "session_id": result_state.session_id,
                "history": result_state.history,
                "errors": result_state.errors,
                "metadata": result_state.metadata,
                "request_id": result_state.request_id,
            }

        except Exception as e:
            logger.error("ChatService 失败: %s", e)
            return {
                "answer": "",
                "session_id": session_id or "",
                "history": [],
                "errors": [str(e)],
                "metadata": {},
                "request_id": state.request_id,
            }

    def chat_sync(
        self,
        query: str,
        context: Optional[List[str]] = None,
        images: Optional[List[str]] = None,
        **kwargs,
    ) -> Dict[str, Any]:
        """同步版本的 chat（内部调用 asyncio）"""
        import asyncio
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            loop = None

        if loop and loop.is_running():
            # 已在事件循环中，使用 run_in_executor
            import concurrent.futures
            with concurrent.futures.ThreadPoolExecutor() as pool:
                future = pool.submit(
                    lambda: asyncio.run(self.chat(query, context, images, **kwargs))
                )
                return future.result()
        else:
            return asyncio.run(self.chat(query, context, images, **kwargs))
