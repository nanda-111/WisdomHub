"""
WisdomHub — Planner Agent (Phase 4)

任务规划: 分析用户 Query → 生成 TaskPlan

支持:
- LLM 规划 (注入 model_provider)
- Rule 规划 (关键字匹配，fallback)

职责:
- 分析用户意图
- 拆解任务步骤
- 指定每步负责的 Agent
- 定义步骤依赖关系
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Optional

_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from agents.core.base import BaseAgent
from agents.core.state import (
    AgentState, AgentRole, TaskType, TaskPlan, TaskStep, AgentStatus,
)
from utils.logger import get_logger

logger = get_logger(__name__)

# LLM 规划提示词
PLANNER_PROMPT = """You are a task planning agent. Analyze the user's query and generate a step-by-step plan.

Available agents and their capabilities:
- rag: Retrieve relevant documents from the knowledge base
- vision: Analyze images, charts, and visual content
- reasoning: Reason over retrieved information and generate analysis
- report: Generate final structured answer or report

Task types:
- knowledge_qa: Simple knowledge-based question answering
- document_analysis: Analyze documents for specific insights
- image_analysis: Analyze images or visual content
- multimodal: Combined text + image analysis
- report_generation: Generate structured reports

User Query: {query}

Return a JSON plan:
{{
    "task_type": "<task_type>",
    "description": "<plan description>",
    "steps": [
        {{"name": "<step_name>", "agent": "<agent_role>", "description": "<what this step does>", "depends_on": []}}
    ]
}}

Rules:
1. Simple questions → knowledge_qa: [rag, reasoning, report]
2. Document questions → document_analysis: [rag, reasoning, report]
3. Image questions → image_analysis: [vision, reasoning, report]
4. Complex analysis → multimodal: [rag, vision, reasoning, report]
5. "depends_on" lists the step names this step depends on"""


class PlannerAgent(BaseAgent):
    """
    任务规划 Agent。

    输入: AgentState.query
    输出: AgentState.plan (TaskPlan)

    模式:
    - LLM: 注入 model_provider → 使用 LLM 规划
    - Rule: 无 model_provider → 基于关键字规则

    用法:
        planner = PlannerAgent(model_provider=llm_provider)
        state = planner.execute(state)
        print(state.plan)
    """

    role = AgentRole.PLANNER

    def __init__(
        self,
        model_provider: Optional[Any] = None,
        name: str = "PlannerAgent",
    ):
        super().__init__(name=name)
        self.model = model_provider

    def execute(self, state: AgentState) -> AgentState:
        state = self.pre_execute(state)

        try:
            if self.model:
                plan = self._llm_plan(state)
            else:
                plan = self._rule_plan(state)

            state.plan = plan
            state.task_type = plan.task_type

            logger.info(
                "Planner: task=%s, steps=%d",
                plan.task_type.value, len(plan.steps),
            )
            return self.post_execute(state, success=True)

        except Exception as e:
            logger.error("Planner 失败: %s", e)
            state.add_error(str(e))
            return self.post_execute(state, success=False)

    # ── LLM 规划 ──

    def _llm_plan(self, state: AgentState) -> TaskPlan:
        """使用 LLM 生成计划"""
        prompt = PLANNER_PROMPT.format(query=state.query)

        try:
            messages = [{"role": "user", "content": prompt}]
            response = self.model.generate(messages)

            from utils.json_utils import extract_json_content
            plan_dict = extract_json_content(response.content, default={})

            if plan_dict:
                return self._dict_to_plan(plan_dict)
        except Exception as e:
            logger.warning("LLM 规划失败，使用规则 fallback: %s", e)

        return self._rule_plan(state)

    # ── 规则规划 ──

    def _rule_plan(self, state: AgentState) -> TaskPlan:
        """基于规则的规划 (fallback)"""
        query = state.query
        has_images = bool(state.images)

        # 图片关键词
        image_keywords = ["图片", "图", "图表", "看图", "照片", "图像", "image", "picture", "chart", "figure"]
        is_image_query = any(kw in query.lower() for kw in image_keywords) or has_images

        # 分析关键词
        analysis_keywords = ["分析", "评估", "风险", "对比", "总结", "建议", "原因", "report", "analyze", "evaluate", "risk"]
        is_analysis = any(kw in query.lower() for kw in analysis_keywords)

        if is_image_query and is_analysis:
            return TaskPlan(
                task_type=TaskType.MULTIMODAL,
                description=f"Multimodal analysis: {query[:80]}",
                steps=[
                    TaskStep(name="retrieve", agent="rag", description="Retrieve relevant documents"),
                    TaskStep(name="analyze_images", agent="vision", description="Analyze images", depends_on=["retrieve"]),
                    TaskStep(name="reason", agent="reasoning", description="Cross-modal reasoning", depends_on=["retrieve", "analyze_images"]),
                    TaskStep(name="report", agent="report", description="Generate report", depends_on=["reason"]),
                ],
            )
        elif is_image_query:
            return TaskPlan(
                task_type=TaskType.IMAGE_ANALYSIS,
                description=f"Image analysis: {query[:80]}",
                steps=[
                    TaskStep(name="analyze_images", agent="vision", description="Analyze images"),
                    TaskStep(name="reason", agent="reasoning", description="Interpret findings", depends_on=["analyze_images"]),
                    TaskStep(name="report", agent="report", description="Generate answer", depends_on=["reason"]),
                ],
            )
        elif is_analysis:
            return TaskPlan(
                task_type=TaskType.DOCUMENT_ANALYSIS,
                description=f"Document analysis: {query[:80]}",
                steps=[
                    TaskStep(name="retrieve", agent="rag", description="Retrieve documents"),
                    TaskStep(name="reason", agent="reasoning", description="Analyze and reason", depends_on=["retrieve"]),
                    TaskStep(name="report", agent="report", description="Generate report", depends_on=["reason"]),
                ],
            )
        else:
            return TaskPlan(
                task_type=TaskType.KNOWLEDGE_QA,
                description=f"Knowledge QA: {query[:80]}",
                steps=[
                    TaskStep(name="retrieve", agent="rag", description="Retrieve relevant knowledge"),
                    TaskStep(name="reason", agent="reasoning", description="Answer from context", depends_on=["retrieve"]),
                    TaskStep(name="report", agent="report", description="Generate final answer", depends_on=["reason"]),
                ],
            )

    # ── 工具 ──

    @staticmethod
    def _dict_to_plan(d: dict) -> TaskPlan:
        """从字典构建 TaskPlan"""
        task_type_str = d.get("task_type", "knowledge_qa")
        try:
            task_type = TaskType(task_type_str)
        except ValueError:
            task_type = TaskType.KNOWLEDGE_QA

        steps = []
        for s in d.get("steps", []):
            steps.append(TaskStep(
                name=s.get("name", ""),
                agent=s.get("agent", ""),
                description=s.get("description", ""),
                depends_on=s.get("depends_on", []),
            ))

        return TaskPlan(
            task_type=task_type,
            description=d.get("description", ""),
            steps=steps,
        )
