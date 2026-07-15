# WisdomHub — Phase 6: Workflow + LangGraph 编排层重构报告

> 完成时间: 2026-07-15
> 重构范围: Workflow 编排引擎 + Graph + Router + Legacy Adapter
> 旧代码修改: 零

---

## 一、旧流程 vs 新 Workflow

### 旧 (MDocAgent 硬编码)

```python
# agents/mdoc_agent.py — 不可配置的线性流程
general_response = self.agents[-1].predict(question, texts, images)
critical_info = self.agents[-1].self_reflect()
text_response = self.agents[1].predict(question + text_reflection)
image_response = self.agents[0].predict(question + image_reflection)
final_ans = self.sum(all_messages)
```

### 新 (LangGraph 风格)

```python
graph = WorkflowGraph("MDocWorkflow")
graph.add_node("planner",    planner_node,    planner_agent=planner)
graph.add_node("retrieval",  retrieval_node,  retrieval_agent=retriever)
graph.add_node("vision",     vision_node,     vision_agent=vision)
graph.add_node("reasoning",  reasoning_node,  reasoning_agent=reasoner)
graph.add_node("report",     report_node,     report_agent=reporter)
graph.add_conditional_edges("retrieval", route_next, route_map)
graph.add_conditional_edges("reasoning", route_next, route_map)
graph.set_entry_point("planner")
graph.set_finish_point("report")

result = graph.invoke(AgentState(query="...", images=["page.png"]))
print(result.final_answer)
```

---

## 二、LangGraph Graph 结构

```
                    ┌─────────┐
                    │  START  │
                    └────┬────┘
                         │
                    ┌────▼────┐
                    │ PLANNER │  分析意图 → TaskPlan
                    └────┬────┘
                         │
                    ┌────▼────┐
                    │RETRIEVAL│  搜索相关页面
                    └────┬────┘
                         │
                    ┌────▼────┐
                    │ ROUTER  │  根据 TaskPlan 决定下一节点
                    └─┬──┬──┬┘
                      │  │  │
              ┌───────┘  │  └───────┐
              │          │          │
         ┌────▼───┐ ┌───▼────┐ ┌───▼─────┐
         │ VISION │ │REASONING│ │ (other) │
         └────┬───┘ └───┬────┘ └─────────┘
              │         │
              └────┬────┘
                   │
              ┌────▼────┐
              │  REPORT │  汇总生成最终答案
              └────┬────┘
                   │
              ┌────▼────┐
              │   END   │
              └─────────┘
```

---

## 三、State 设计

```python
AgentState {
    # 输入
    query: str
    context: List[str]
    images: List[str]

    # Planner
    task_plan: TaskPlan?

    # 中间结果
    retrieved_context: str
    vision_result: str
    reasoning_result: str

    # 输出
    final_answer: str

    # 流程控制
    current_step: str
    history: List[dict]
    errors: List[str]
}
```

---

## 四、Node 职责

| Node | Agent | 职责 |
|------|-------|------|
| planner_node | PlannerAgent | 分析 query → TaskPlan |
| retrieval_node | RetrievalAgent | 搜索上下文 |
| vision_node | VisionAgent | 图片分析 |
| reasoning_node | ReasoningAgent | 融合推理 |
| report_node | ReportAgent | 汇总答案 |

每个 Node 只做三件事: 读 State → 调 Agent → 写 State。**无业务逻辑。**

---

## 五、新增文件清单（14 个文件）

```
workflow/
├── __init__.py
├── state.py                    # AgentState dataclass
├── graph.py                    # WorkflowGraph 构建器 + invoke()
├── legacy_adapter.py           # 旧 MDocAgent 接口兼容
├── nodes/
│   ├── __init__.py
│   ├── planner_node.py
│   ├── retrieval_node.py
│   ├── vision_node.py
│   ├── reasoning_node.py
│   └── report_node.py
└── routers/
    ├── __init__.py
    └── task_router.py          # route_next() 条件路由

tests/unit/workflow/
├── __init__.py
├── test_state.py               # 8 tests
├── test_routers.py             # 5 tests
└── test_graph.py               # 7 tests (含 LegacyAdapter)

docs/
├── workflow_analysis.md
└── phase6_workflow_report.md
```

---

## 六、测试结果

```
Phase 6:    20/20  [OK]
  ├── test_state:       8/8   (AgentState)
  ├── test_routers:     5/5   (条件路由逻辑)
  └── test_graph:       7/7   (Graph + Nodes + LegacyAdapter)

全量回归:  211/211 [OK]
  Phase 1:   30/30
  Phase 2:   43/43
  Phase 3:   45/45
  Phase 4:   36/36
  Phase 5:   37/37
  Phase 6:   20/20
```

---

## 七、Phase 7 建议：Services + FastAPI（最终阶段）

```
Phase 7a: Services 层
  - services/document_service.py  上传→解析→检索→存储
  - services/chat_service.py      对话→WorkflowGraph 调度
  - services/eval_service.py      评估→ModelProvider

Phase 7b: API 层
  - api/__init__.py
  - api/deps.py                   FastAPI 依赖注入
  - api/routes/chat.py            POST /chat
  - api/routes/document.py        POST /document/upload
  - api/routes/task.py            GET /task/{id}

Phase 7c: main.py
  - FastAPI 应用入口
  - 生命周期管理 (startup/shutdown)
  - CORS / 错误处理中间件
```
