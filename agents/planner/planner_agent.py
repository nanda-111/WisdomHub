"""
WisdomHub — Planner Agent

职责: 分析用户请求 → 生成任务计划

不执行具体任务 — 只做规划。

用法:
    planner = PlannerAgent(model_provider=openai_provider)
    plan = planner.run(AgentInput(query="Analyze this document"))
    print(plan.task_type, plan.steps)
"""

import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from agents.core.base_agent import BaseAgent, AgentInput, AgentOutput
from utils.logger import get_logger
from utils.json_utils import extract_json_content, extract_value

logger = get_logger(__name__)


@dataclass
class TaskStep:
    """任务步骤"""
    name: str
    description: str = ""
    agent: str = ""          # 负责此步骤的 Agent 名称 (retrieval/vision/reasoning/report)
    input_from: str = ""     # 依赖的前置步骤
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "description": self.description,
            "agent": self.agent,
            "input_from": self.input_from,
        }


@dataclass
class TaskPlan:
    """任务计划"""
    task_type: str = ""                # document_analysis / question_answering / summarization
    description: str = ""
    steps: List[TaskStep] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)

    @property
    def step_count(self) -> int:
        return len(self.steps)

    def to_dict(self) -> dict:
        return {
            "task_type": self.task_type,
            "description": self.description,
            "steps": [s.to_dict() for s in self.steps],
        }

    @classmethod
    def default_document_qa(cls) -> "TaskPlan":
        """默认文档QA任务计划（对应旧 MDocAgent 流程）"""
        return cls(
            task_type="document_analysis",
            description="Analyze document and answer question",
            steps=[
                TaskStep(name="retrieve",   agent="retrieval",  description="Search relevant pages"),
                TaskStep(name="vision",     agent="vision",     description="Analyze images",        input_from="retrieve"),
                TaskStep(name="reasoning",  agent="reasoning",  description="Reason over context",   input_from="retrieve"),
                TaskStep(name="report",     agent="report",     description="Generate final answer", input_from="reasoning"),
            ],
        )


class PlannerAgent(BaseAgent):
    """
    任务规划 Agent。

    接收用户问题 → 分析意图 → 生成任务步骤计划。

    当前实现:
    - 基于规则: 检查输入中的 context/images 决定任务类型
    - 未来: 可接入 LLM 做智能规划

    依赖:
    - model_provider (可选): 用于 LLM 智能规划
    """

    def __init__(
        self,
        name: str = "PlannerAgent",
        model_provider: Optional[Any] = None,
    ):
        super().__init__(name=name)
        self.model = model_provider

    def run(self, input_data: AgentInput, **kwargs) -> AgentOutput:
        """
        生成任务计划。

        Args:
            input_data: 用户请求
            **kwargs:   可传 force_task_type 覆盖任务类型

        Returns:
            AgentOutput (content=JSON 任务计划, metadata=TaskPlan 对象)
        """
        # 基于输入特征确定任务类型
        force_type = kwargs.get("force_task_type", "")
        if force_type:
            task_type = force_type
        elif input_data.has_images and input_data.has_context:
            task_type = "document_analysis"
        elif input_data.has_images:
            task_type = "image_analysis"
        elif input_data.has_context:
            task_type = "question_answering"
        else:
            task_type = "general_qa"

        plan: TaskPlan

        if self.model is not None:
            plan = self._llm_plan(input_data, task_type)
        else:
            plan = self._rule_plan(input_data, task_type)

        logger.info("Planner: task_type=%s, steps=%d", plan.task_type, plan.step_count)

        return AgentOutput(
            content=str(plan.to_dict()),
            agent_name=self.name,
            metadata={"task_plan": plan},
        )

    def _rule_plan(self, input_data: AgentInput, task_type: str) -> TaskPlan:
        """基于规则生成计划（无 LLM）"""
        steps = []

        if task_type == "document_analysis":
            steps = [
                TaskStep(name="retrieve",  agent="retrieval", description="Retrieve relevant pages"),
                TaskStep(name="vision",    agent="vision",    description="Analyze page images",   input_from="retrieve"),
                TaskStep(name="reasoning", agent="reasoning", description="Cross-modal reasoning",  input_from="retrieve"),
                TaskStep(name="report",    agent="report",    description="Generate final answer", input_from="reasoning"),
            ]
        elif task_type == "image_analysis":
            steps = [
                TaskStep(name="vision",    agent="vision",    description="Analyze images"),
                TaskStep(name="reasoning", agent="reasoning", description="Interpret findings", input_from="vision"),
                TaskStep(name="report",    agent="report",    description="Generate answer",    input_from="reasoning"),
            ]
        elif task_type == "question_answering":
            steps = [
                TaskStep(name="retrieve",  agent="retrieval", description="Search context"),
                TaskStep(name="reasoning", agent="reasoning", description="Answer from context", input_from="retrieve"),
                TaskStep(name="report",    agent="report",    description="Final answer",        input_from="reasoning"),
            ]
        else:
            steps = [
                TaskStep(name="reasoning", agent="reasoning", description="Direct reasoning"),
                TaskStep(name="report",    agent="report",    description="Generate answer", input_from="reasoning"),
            ]

        return TaskPlan(
            task_type=task_type,
            description=f"Plan for: {input_data.query[:80]}",
            steps=steps,
        )

    def _llm_plan(self, input_data: AgentInput, task_type: str) -> TaskPlan:
        """使用 LLM 生成智能计划（未来实现）"""
        # 当前回退到规则模式
        return self._rule_plan(input_data, task_type)
