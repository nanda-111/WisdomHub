# WisdomHub — Workflow 流程分析报告

> 时间: 2026-07-15

---

## 一、当前调用链 (MDocAgent.predict)

```python
# agents/mdoc_agent.py:15-48
def predict(self, question, texts, images):
    # Step 1: General Agent → 初步回答
    general_response = self.agents[-1].predict(question, texts, images)

    # Step 2: Critical Agent → 自反思，提取关键信息
    critical_info = self.agents[-1].self_reflect()
    # JSON 解析 → text_reflection + image_reflection

    # Step 3: Text Agent + Image Agent → 并行推理
    text_response = self.agents[1].predict(question + text_reflection)
    image_response = self.agents[0].predict(question + image_reflection)

    # Step 4: Sum Agent → 汇总
    final_ans = self.sum(all_messages)
```

## 二、Agent 执行顺序

```
General Agent (agents[-1])
  → Critical Self-Reflect
    → Text Agent (agents[1])
    → Image Agent (agents[0])
      → Sum Agent
```

## 三、状态传递方式

- 每一步的结果通过字符串拼接: `all_messages += "Agent:\n" + response`
- `general_agent.self_reflect()` 返回 JSON 字符串，手动解析
- 最终 `sum()` 方法接收拼接后的全文本

**问题**: 无结构化状态管理，全靠字符串拼接。

## 四、硬编码位置

| 位置 | 问题 |
|------|------|
| `self.agents[-1]` | General Agent 依赖数组索引 |
| `self.agents[1]` | Text Agent 依赖数组索引 |
| `self.agents[0]` | Image Agent 依赖数组索引 |
| 步骤顺序 | 不可改变 |
| JSON 解析 | inline try-except |

## 五、LangGraph 迁移方案

```
旧流程:                           LangGraph 流程:
──────                          ──────

MDocAgent.predict()             Graph:
  general_agent.predict()         START → planner_node
  general_agent.self_reflect()      ↓
  text_agent.predict()            router (task_plan → next)
  image_agent.predict()            ↓
  sum_agent.predict()            retrieval_node → vision_node
                                    ↓
                                  reasoning_node
                                    ↓
                                  report_node → END
```
