# WisdomHub — Phase 5: Agent Architecture 重构报告

> 完成时间: 2026-07-15
> 重构范围: Agent 抽象基类 + 5 个专业 Agent + Registry + Prompt 管理
> 旧代码修改: 零

---

## 一、旧 Agent 架构 vs 新架构

### 旧 (MDocAgent 单体)

```
Agent (base_agent.py)
  ├── 创建 Model (importlib)        ← 违反 DI
  ├── predict() / self_reflect()     ← 混合职责
  ├── eval() / eval_dataset()       ← 评估混入
  └── 直接操作 config               ← 配置耦合

MultiAgentSystem
  ├── self.agents[0] = image_agent   ← 索引硬编码
  ├── self.agents[1] = text_agent
  ├── self.agents[-1] = general_agent
  └── 批量推理循环

MDocAgent.predict()
  └── 硬编码 5 步流程                ← 不可配置
```

### 新 (Agent Pipeline)

```
BaseAgent (core/base_agent.py)
  ├── run(AgentInput) → AgentOutput  ← 统一接口
  ├── 依赖通过构造函数注入           ← DI 原则
  └── 不创建 Model / Retriever

PlannerAgent          → TaskPlan          (任务规划)
RetrievalAgent        → 调用 BaseRetriever  (检索)
VisionAgent           → 调用 VisionProcessor (视觉)
ReasoningAgent        → 调用 BaseLLMProvider (推理)
ReportAgent           → 汇总最终答案       (报告)

AgentRegistry         → 按名称管理 Agent (替代数组索引)
prompts/*.yaml        → Prompt 独立管理   (替代配置嵌入)
```

---

## 二、新增文件清单（21 个文件）

```
agents/                                  # 新 Agent 体系
├── core/
│   ├── __init__.py
│   └── base_agent.py                    # BaseAgent + AgentInput + AgentOutput
├── planner/
│   ├── __init__.py
│   └── planner_agent.py                 # PlannerAgent + TaskPlan + TaskStep
├── retrieval/
│   ├── __init__.py
│   └── retrieval_agent.py              # RetrievalAgent
├── vision/
│   ├── __init__.py
│   └── vision_agent.py                 # VisionAgent
├── reasoning/
│   ├── __init__.py
│   └── reasoning_agent.py             # ReasoningAgent
├── reporter/
│   ├── __init__.py
│   └── report_agent.py                # ReportAgent
└── registry.py                         # AgentRegistry

prompts/                                 # Prompt 管理
├── planner.yaml
├── reasoning.yaml
├── vision.yaml
└── report.yaml

tests/unit/agents/
├── __init__.py
├── test_base_agent.py                  # 11 tests
├── test_registry.py                    # 10 tests
└── test_agents.py                      # 16 tests

docs/
└── phase5_agent_report.md             # 本报告
```

---

## 三、修改文件清单

```
无 — 仅新增文件
旧 agents/base_agent.py      保留不动
旧 agents/mdoc_agent.py      保留不动
旧 agents/multi_agent_system.py 保留不动
旧 agents/ablations.py       保留不动
```

---

## 四、Agent 架构图

```
┌──────────────────────────────────────────────────────────────────┐
│                     Agent Pipeline (新)                          │
│                                                                  │
│  AgentInput {query, context, images, metadata}                   │
│      │                                                           │
│      ▼                                                           │
│  ┌──────────┐                                                    │
│  │ Planner  │ → TaskPlan {task_type, steps[]}                    │
│  │ Agent    │                                                     │
│  └────┬─────┘                                                    │
│       │                                                           │
│       ├──→ ┌─────────────┐                                       │
│       │    │ Retrieval   │ → BaseRetriever.search()              │
│       │    │ Agent       │ → AgentOutput(context)                │
│       │    └─────────────┘                                       │
│       │                                                           │
│       ├──→ ┌─────────────┐                                       │
│       │    │ Vision      │ → VisionProcessor.process()           │
│       │    │ Agent       │ → AgentOutput(description)            │
│       │    └─────────────┘                                       │
│       │                                                           │
│       ├──→ ┌─────────────┐                                       │
│       │    │ Reasoning   │ → BaseLLMProvider.generate()          │
│       │    │ Agent       │ → AgentOutput(answer)                 │
│       │    └─────────────┘                                       │
│       │                                                           │
│       └──→ ┌─────────────┐                                       │
│            │ Report      │ → BaseLLMProvider.generate()          │
│            │ Agent       │ → AgentOutput(final_answer)           │
│            └─────────────┘                                       │
│                                                                  │
│  AgentRegistry {name → Agent}                                    │
│  替代: self.agents[0]/[1]/[-1]                                   │
└──────────────────────────────────────────────────────────────────┘

依赖注入方向 (每个 Agent 不创建自己的依赖):
  PlannerAgent    ← [model_provider (可选)]
  RetrievalAgent  ← [retriever: BaseRetriever (必须)]
  VisionAgent     ← [vision_processor: VisionProcessor (必须)]
  ReasoningAgent  ← [model_provider: BaseLLMProvider (必须)]
  ReportAgent     ← [model_provider: BaseLLMProvider (必须)]
```

---

## 五、测试结果

```
Phase 5:    37/37  [OK]
  ├── test_base_agent: 11/11  (AgentInput/Output/BaseAgent)
  ├── test_registry:   10/10  (注册/查找/批量/删除/迭代)
  └── test_agents:     16/16  (5 个 Agent 的 Mock 测试)

全量回归:  191/191 [OK]
  Phase 1:  30/30
  Phase 2:  43/43
  Phase 3:  45/45
  Phase 4:  36/36
  Phase 5:  37/37
```

---

## 六、LangGraph 迁移方案 (Phase 6 预告)

```python
# 当前新 Agent 已经是纯函数式接口
# run(AgentInput) → AgentOutput
# 这完美契合 LangGraph 的 Node 概念

from langgraph.graph import StateGraph

# 每个 Agent 直接作为 LangGraph Node
workflow = StateGraph(AgentState)
workflow.add_node("planner",    planner_agent.run)
workflow.add_node("retrieval",  retrieval_agent.run)
workflow.add_node("vision",     vision_agent.run)
workflow.add_node("reasoning",  reasoning_agent.run)
workflow.add_node("report",     report_agent.run)

# 条件边
workflow.add_conditional_edges("planner", route_by_plan, {
    "retrieval": "retrieval",
    "vision":    "vision",
    "direct":    "reasoning",
})

# 因为 Agent 已经通过 DI 持有依赖
# LangGraph 只需要编排调用顺序
# 无需修改任何 Agent 代码
```

---

## 七、Phase 6 建议：Workflow + Services + FastAPI

```
Phase 6a: Workflow 层
  1. 创建 workflow/mdoc_workflow.py (从旧 MDocAgent 提取)
  2. 创建 workflow/base_workflow.py
  3. 创建消融实验工作流

Phase 6b: Services 层
  1. ChatService (Workflow 调度)
  2. DocumentService (上传→解析→检索)
  3. EvalService (评估)

Phase 6c: FastAPI
  1. api/routes/chat.py
  2. api/routes/document.py
  3. main.py 入口
```
