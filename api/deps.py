"""
WisdomHub — FastAPI 依赖注入

提供 get_* 工厂函数，避免 Route 内部直接 new 对象。

用法:
    from api.deps import get_chat_service
    @router.post("/chat")
    async def chat(service=Depends(get_chat_service)):
        ...
"""

import sys
from pathlib import Path
from typing import Optional

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from utils.logger import get_logger

logger = get_logger(__name__)

# ---- 惰性单例 ----
_chat_service = None
_document_service = None
_task_service = None
_eval_service = None


def _build_default_workflow():
    """构建默认 Workflow (使用 Mock Agent 或真实 Agent)"""
    from workflow.graph import WorkflowGraph

    g = WorkflowGraph("APIDefault")

    # 注册节点 — 如果真实 Agent 不可用，使用占位
    try:
        from agents.planner.planner_agent import PlannerAgent
        from agents.retrieval.retrieval_agent import RetrievalAgent
        from agents.reasoning.reasoning_agent import ReasoningAgent
        from agents.reporter.report_agent import ReportAgent
        from agents.core.base_agent import BaseAgent, AgentInput, AgentOutput
        from rag.interfaces.base_retriever import BaseRetriever
        from models.interfaces.base_model import BaseLLMProvider

        # 检查 Provider/Retriever 是否可用
        from workflow.nodes.planner_node import planner_node
        from workflow.nodes.retrieval_node import retrieval_node
        from workflow.nodes.reasoning_node import reasoning_node
        from workflow.nodes.report_node import report_node
        from workflow.routers.task_router import route_next

        # Placeholder: 如果依赖未配置，使用 echo 节点
        logger.info("构建默认 Workflow 节点")
        g.add_node("reasoning", reasoning_node)
        g.add_node("report", report_node)
        g.add_conditional_edges("reasoning", route_next)
        g.set_entry_point("reasoning")
        g.set_finish_point("report")

    except Exception as e:
        logger.warning("默认 Workflow 构建失败: %s", e)

    return g


def get_workflow():
    """获取 WorkflowGraph 实例"""
    return _build_default_workflow()


def get_chat_service():
    """获取 ChatService 单例"""
    global _chat_service
    if _chat_service is None:
        from services.chat_service import ChatService
        _chat_service = ChatService(get_workflow())
    return _chat_service


def get_document_service():
    """获取 DocumentService 单例"""
    global _document_service
    if _document_service is None:
        from services.document_service import DocumentService
        _document_service = DocumentService(
            upload_dir="./uploads",
            parse_dir="./tmp/parsed",
        )
    return _document_service


def get_task_service():
    """获取 TaskService 单例"""
    global _task_service
    if _task_service is None:
        from services.task_service import TaskService
        _task_service = TaskService()
    return _task_service


def get_eval_service():
    """获取 EvalService 单例"""
    global _eval_service
    if _eval_service is None:
        from services.eval_service import EvalService
        _eval_service = EvalService()
    return _eval_service
