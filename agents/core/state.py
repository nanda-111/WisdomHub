"""
WisdomHub — Agent State (Shared State)

所有 Agent 通过 AgentState 通信。Agent 之间禁止直接调用。

设计原则:
1. State 是唯一的数据传递媒介
2. Agent 读取 State → 执行 → 更新 State → 返回 State
3. 不可直接访问数据库/向量库/Embedding 模型

字段分组:
- 请求标识: conversation_id / request_id / user_id
- 输入: query / images / context
- 规划: task_type / plan / current_step
- 中间结果: retrieved_docs / vision_result / reasoning_result
- 最终输出: final_answer / report
- 控制: status / errors / history
- 扩展: metadata / memory_context
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any, Dict, List, Optional


# ============================================================
# 枚举
# ============================================================

class TaskType(str, Enum):
    """任务类型"""
    KNOWLEDGE_QA = "knowledge_qa"         # 知识库问答
    DOCUMENT_ANALYSIS = "document_analysis"  # 文档分析
    IMAGE_ANALYSIS = "image_analysis"     # 图片分析
    MULTIMODAL = "multimodal"            # 多模态
    REPORT_GENERATION = "report_generation"  # 报告生成
    GENERAL_CHAT = "general_chat"        # 通用对话


class AgentStatus(str, Enum):
    """Agent 执行状态"""
    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    SKIPPED = "skipped"


class AgentRole(str, Enum):
    """Agent 角色"""
    PLANNER = "planner"
    ROUTER = "router"
    RAG = "rag"
    VISION = "vision"
    REASONING = "reasoning"
    REPORT = "report"


# ============================================================
# Task Plan
# ============================================================

@dataclass
class TaskStep:
    """任务步骤"""
    name: str
    agent: str = ""              # Agent 角色名
    description: str = ""
    depends_on: List[str] = field(default_factory=list)  # 依赖的前置步骤
    params: Dict[str, Any] = field(default_factory=dict)
    status: AgentStatus = AgentStatus.PENDING

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "agent": self.agent,
            "description": self.description,
            "depends_on": self.depends_on,
            "status": self.status.value,
        }


@dataclass
class TaskPlan:
    """任务计划"""
    task_type: TaskType = TaskType.KNOWLEDGE_QA
    description: str = ""
    steps: List[TaskStep] = field(default_factory=list)
    estimated_steps: int = 0

    @property
    def completed_steps(self) -> int:
        return sum(1 for s in self.steps if s.status == AgentStatus.COMPLETED)

    @property
    def is_complete(self) -> bool:
        return all(s.status in (AgentStatus.COMPLETED, AgentStatus.SKIPPED) for s in self.steps)

    def to_dict(self) -> dict:
        return {
            "task_type": self.task_type.value,
            "description": self.description,
            "steps": [s.to_dict() for s in self.steps],
            "completed": f"{self.completed_steps}/{len(self.steps)}",
        }


# ============================================================
# Retrieval Result in State
# ============================================================

@dataclass
class RetrievedDocument:
    """检索到的文档"""
    chunk_id: str = ""
    document_id: str = ""
    content: str = ""
    score: float = 0.0
    source_type: str = ""
    page: int = 0
    title: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class VisionResult:
    """视觉分析结果"""
    description: str = ""
    objects: List[str] = field(default_factory=list)
    text_in_image: str = ""
    layout: str = ""           # 页面布局描述
    tables: List[str] = field(default_factory=list)  # 检测到的表格
    confidence: float = 0.0
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class ReasoningResult:
    """推理结果"""
    answer: str = ""
    confidence: float = 0.0
    evidence: List[str] = field(default_factory=list)  # 证据引用
    risk_level: str = ""        # 风险等级 (用于合同分析等)
    suggestions: List[str] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)


# ============================================================
# Agent State
# ============================================================

@dataclass
class AgentState:
    """
    Agent 共享状态。

    所有 Agent 通过此 State 通信:
    - Agent 从 State 读取输入
    - Agent 更新 State 中的对应字段
    - Agent 返回 State (或 State 的部分更新)

    禁止 Agent 之间直接调用。
    """

    # ── 请求标识 ──
    conversation_id: str = ""
    request_id: str = field(default_factory=lambda: f"req_{uuid.uuid4().hex[:12]}")
    user_id: str = ""

    # ── 输入 ──
    query: str = ""
    """用户原始查询"""

    images: List[str] = field(default_factory=list)
    """图片路径列表"""

    context: List[str] = field(default_factory=list)
    """预置上下文"""

    # ── 规划 ──
    task_type: TaskType = TaskType.GENERAL_CHAT
    """任务类型"""

    plan: Optional[TaskPlan] = None
    """任务计划 (Planner 填充)"""

    current_step: str = ""
    """当前执行步骤"""

    # ── 中间结果 ──
    retrieved_docs: List[RetrievedDocument] = field(default_factory=list)
    """RAG Agent 检索结果"""

    vision_result: Optional[VisionResult] = None
    """Vision Agent 分析结果"""

    reasoning_result: Optional[ReasoningResult] = None
    """Reasoning Agent 推理结果"""

    # ── 最终输出 ──
    final_answer: str = ""
    """最终答案 (Report Agent 填充)"""

    report: Dict[str, Any] = field(default_factory=dict)
    """结构化报告"""

    # ── 控制 ──
    status: AgentStatus = AgentStatus.PENDING
    """全局状态"""

    errors: List[str] = field(default_factory=list)
    """错误信息"""

    history: List[Dict[str, Any]] = field(default_factory=list)
    """执行历史: [{step, agent, result_preview, timestamp}]"""

    # ── 扩展 ──
    metadata: Dict[str, Any] = field(default_factory=dict)
    """扩展元数据 (knowledge_base_id, filters 等)"""

    memory_context: str = ""
    """历史对话摘要 (Memory Agent 填充)"""

    def __post_init__(self):
        if not self.conversation_id:
            self.conversation_id = f"conv_{uuid.uuid4().hex[:12]}"

    # ── 便捷方法 ──

    def add_to_history(self, agent: str, result: str) -> None:
        self.history.append({
            "step": self.current_step,
            "agent": agent,
            "result_preview": result[:200] if len(result) > 200 else result,
            "timestamp": datetime.now().isoformat(),
        })

    def add_error(self, error: str) -> None:
        self.errors.append(error)
        self.status = AgentStatus.FAILED

    def is_ready(self) -> bool:
        return bool(self.query.strip())

    def to_summary(self) -> Dict[str, Any]:
        return {
            "request_id": self.request_id,
            "query": self.query[:100],
            "task_type": self.task_type.value,
            "plan": self.plan.to_dict() if self.plan else None,
            "current_step": self.current_step,
            "docs_count": len(self.retrieved_docs),
            "has_vision": self.vision_result is not None,
            "has_reasoning": self.reasoning_result is not None,
            "has_answer": bool(self.final_answer),
            "status": self.status.value,
            "error_count": len(self.errors),
        }

    def __repr__(self) -> str:
        return (
            f"AgentState(query='{self.query[:40]}...', "
            f"task={self.task_type.value}, "
            f"step='{self.current_step}', "
            f"status={self.status.value})"
        )
