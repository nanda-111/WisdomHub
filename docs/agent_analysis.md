# WisdomHub — Agent 结构分析报告

> 时间: 2026-07-15
> 范围: agents/ 目录全部文件

---

## 一、当前 Agent 类关系

```
Agent (base_agent.py)                    ← 基础 Agent
  ├── 职责: predict / self_reflect / eval / eval_dataset
  ├── 问题: 创建 Model + 包含评估逻辑 + 消息管理
  └── 依赖: Model (importlib 动态创建)

MultiAgentSystem (multi_agent_system.py) ← 多 Agent 管理器
  ├── 职责: 创建 Agent + Model + 批量推理
  ├── 问题: 充当 DI 容器 + 包含 predict_dataset 批量循环
  └── 依赖: Agent + Model + BaseDataset

MDocAgent (mdoc_agent.py) ←→ MultiAgentSystem ← 5-Agent 协同
  ├── 职责: 硬编码 5 步推理流程
  └── 问题: 流程不可配置 + agents 索引硬编码

MDAi / MDAt / MDAs (ablations.py) ←→ MDocAgent ← 消融变体
  └── 问题: 90% 代码重复
```

---

## 二、每个 Agent 职责

| Agent | 系统名称 | 职责 | 使用模型 |
|-------|---------|------|---------|
| agents[0] | image_agent | 基于图片线索推理 | Qwen2VL |
| agents[1] | text_agent | 基于文本线索推理 | Llama3 |
| agents[-1] | general_agent | 初步综合回答 + 自反思(critical) | Qwen2VL |
| sum_agent | sum_agent | 汇总所有 Agent 答案 | Qwen2VL |

---

## 三、Prompt 位置

| Prompt | 位置 | 用途 |
|--------|------|------|
| system_prompt (base) | config/agent/base.yaml | 空白模板 |
| eval_system_prompt | config/agent/base.yaml | GPT-4o 评估用 |
| general agent prompt | config/agent/general_agent.yaml | 综合理解 + 提取关键信息 |
| critical_prompt | config/agent/general_agent.yaml | 提取 text/image 关键点 |
| image agent prompt | config/agent/image_agent.yaml | 图像分析 |
| text agent prompt | config/agent/text_agent.yaml | 文本分析 |
| sum agent prompt | config/agent/sum_agent.yaml | 最终答案汇总 |

**问题**: Prompt 在配置 YAML 中，但 Agent 代码也通过 `self.config.agent.system_prompt` 访问。

---

## 四、Model 依赖

| Agent | Model | 调用方式 |
|-------|-------|---------|
| general_agent (agents[-1]) | Qwen2VL | model.predict(question, texts, images, messages) |
| text_agent (agents[1]) | Llama3 | model.predict(question, texts, None, messages) |
| image_agent (agents[0]) | Qwen2VL | model.predict(question, None, images, messages) |
| sum_agent | Qwen2VL | model.predict(all_messages) |

**问题**: Agent 自己创建 Model（importlib），违反依赖反转。

---

## 五、Retrieval 依赖

当前 Agent **不直接**调用 Retrieval — 检索结果由 BaseDataset 在 predict_dataset 前组装好：

```
MultiAgentSystem.predict_dataset(dataset)
  └→ dataset.load_sample_retrieval_data(sample)
     └→ question, texts[], images[]  ← 从 top-k 检索结果中提取
```

**问题**: Agent 不感知检索来源，但也不可替换检索策略。

---

## 六、Workflow 控制逻辑

```python
# mdoc_agent.py:15-48 (硬编码流程)
def predict(self, question, texts, images):
    # Step 1: General agent 初步回答
    general_response = self.agents[-1].predict(question, texts, images)

    # Step 2: Critical agent 自反思
    critical_info = self.agents[-1].self_reflect()

    # Step 3: 并行 text + image agent
    text_response = self.agents[1].predict(question + text_reflection)
    image_response = self.agents[0].predict(question + image_reflection)

    # Step 4: Sum agent 汇总
    final_ans = self.sum(all_messages)
```

**问题**:
- agents 按索引 `[0]` `[1]` `[-1]` 访问 — 配置顺序变就出错
- 步骤不可跳过/重排/新增
- 无法换用 LangGraph/AutoGen
- 消融实验需要完整复制代码

---

## 七、重构目标

```
旧: MDocAgent (单体, 硬编码)          新: Agent Pipeline (可编排)

general_agent[-1]                    PlannerAgent → 任务规划
  ↓ predict()                          ↓
critical (self_reflect)              RetrievalAgent → 检索 (注入 BaseRetriever)
  ↓                                   ↓
text_agent[1] + image_agent[0]       VisionAgent → 视觉理解 (注入 VisionProcessor)
  ↓ predict()                          ↓
sum_agent                            ReasoningAgent → 推理融合 (注入 BaseLLMProvider)
                                       ↓
                                     ReportAgent → 最终答案
```

核心变化:
- agents[0]/[1]/[-1] → AgentRegistry.get("image")/get("text")/get("general")
- Agent 不创建 Model → 通过 Provider 注入
- Prompt 从 YAML 独立管理
- 流程从 Agent 内部提取到 Workflow 层 (Phase 6)
