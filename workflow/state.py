"""
WisdomHub — Workflow State

定义 Graph 节点间流转的共享状态。

使用 TypedDict 风格 + dataclass 实现，与 LangGraph 的 StateGraph 兼容。
"""

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from agents.planner.planner_agent import TaskPlan


@dataclass
class AgentState:
    """
    Workflow 全局状态。

    每个 Node 读取此状态，执行后更新对应字段。

    对应 LangGraph 中的 TypedDict State:
        class AgentState(TypedDict):
            query: str
            ...
    """

    # ---- 请求标识 ----
    request_id: str = ""
    """请求唯一 ID (自动生成)"""

    session_id: str = ""
    """会话 ID (用于多轮对话)"""

    # ---- 输入 ----
    query: str = ""
    """用户原始问题"""

    context: List[str] = field(default_factory=list)
    """检索到的文本上下文"""

    images: List[str] = field(default_factory=list)
    """图片文件路径列表"""

    # ---- 中间结果 ----
    task_plan: Optional[TaskPlan] = None
    """Planner 生成的任务计划"""

    retrieved_context: str = ""
    """Retrieval Agent 返回的上下文"""

    vision_result: str = ""
    """Vision Agent 返回的视觉分析"""

    reasoning_result: str = ""
    """Reasoning Agent 返回的推理答案"""

    # ---- 最终输出 ----
    final_answer: str = ""
    """Report Agent 生成的最终答案"""

    # ---- 流程控制 ----
    current_step: str = ""
    """当前执行步骤名称 (planner/retrieval/vision/reasoning/report)"""

    history: List[Dict[str, str]] = field(default_factory=list)
    """执行历史: [{step, result, timestamp}, ...]"""

    errors: List[str] = field(default_factory=list)
    """执行过程中捕获的错误"""

    metadata: Dict[str, Any] = field(default_factory=dict)
    """扩展元数据"""

    # ---- 自动初始化 ----

    def __post_init__(self):
        """自动生成 request_id"""
        if not self.request_id:
            import uuid
            self.request_id = f"req_{uuid.uuid4().hex[:12]}"

    # ---- 状态检查 ----

    @property
    def has_context(self) -> bool:
        return len(self.context) > 0 or bool(self.retrieved_context)

    @property
    def has_images(self) -> bool:
        return len(self.images) > 0

    @property
    def has_vision_result(self) -> bool:
        return bool(self.vision_result)

    @property
    def has_reasoning_result(self) -> bool:
        return bool(self.reasoning_result)

    @property
    def is_complete(self) -> bool:
        return bool(self.final_answer)

    def add_to_history(self, step: str, result: str) -> None:
        """记录执行历史"""
        from datetime import datetime
        self.current_step = step
        self.history.append({
            "step": step,
            "result": result[:200] if len(result) > 200 else result,
            "timestamp": datetime.now().isoformat(),
        })

    def to_dict(self) -> Dict[str, Any]:
        """导出为字典（用于序列化）"""
        return {
            "request_id": self.request_id,
            "session_id": self.session_id,
            "query": self.query,
            "context_count": len(self.context),
            "image_count": len(self.images),
            "task_plan": self.task_plan.to_dict() if self.task_plan else None,
            "current_step": self.current_step,
            "final_answer": self.final_answer[:200] if len(self.final_answer) > 200 else self.final_answer,
            "history": self.history,
            "errors": self.errors,
        }

    def __repr__(self) -> str:
        return (
            f"AgentState(query='{self.query[:40]}...', "
            f"step='{self.current_step}', "
            f"complete={self.is_complete})"
        )
