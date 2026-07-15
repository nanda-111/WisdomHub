# WisdomHub — 当前架构文档

> 生成时间: 2026-07-15
> 基线提交: dd44340

---

## 一、分层架构图

```
┌─────────────────────────────────────────────────────────────┐
│                    scripts/ (CLI 入口层)                     │
│  extract.py │ retrieve.py │ predict.py │ eval.py             │
│  ablations/mmdi.py │ mmdt.py │ mmds.py                      │
└──────────────┬──────────────────────────────────────────────┘
               │ sys.path.append('..') + hydra.main
               ▼
┌─────────────────────────────────────────────────────────────┐
│                    agents/ (Agent 层)                        │
│                                                             │
│  Agent (base_agent.py)                                      │
│    ├── 负责: predict / self_reflect / eval / eval_dataset   │
│    ├── 持有: Model (动态创建)                                │
│    └── 持有: messages (对话历史)                             │
│                                                             │
│  MultiAgentSystem (multi_agent_system.py)                   │
│    ├── 负责: 管理多个 Agent 生命周期                         │
│    ├── 持有: List[Agent] + sum_agent                        │
│    └── 负责: predict_dataset (批量推理循环)                  │
│                                                             │
│  MDocAgent (mdoc_agent.py) -> MultiAgentSystem              │
│    └── 负责: 5-Agent 协同推理流程 (硬编码)                   │
│                                                             │
│  MDAi / MDAt / MDAs (ablations.py) -> MDocAgent             │
│    └── 负责: 消融实验 (流程变体)                             │
├──────────┬──────────────────────┬───────────────────────────┤
│          │                      │                           │
▼          ▼                      ▼                           │
┌──────────┐  ┌──────────────────┐  ┌────────────────────────┐ │
│ models/  │  │ retrieval/       │  │ mydatasets/            │ │
│          │  │                  │  │                        │ │
│BaseModel │  │BaseRetrieval     │  │BaseDataset             │ │
│├─MyOpenAI│  │├─ColbertRetrieval│  │├─ extract_content(PDF) │ │
│├─Llama3  │  │└─ColpaliRetrieval│  │├─ load_data/dump_data  │ │
│└─Qwen2VL │  │                  │  │├─ load_retrieval_data  │ │
│          │  │ (耦合 BaseDataset)│  │├─ dump_reults          │ │
│          │  │                  │  │└─ Content dataclass    │ │
└──────────┘  └──────────────────┘  └────────────────────────┘ │
                                                             │
┌─────────────────────────────────────────────────────────────┐
│                    config/ (Hydra 配置)                      │
│  base.yaml + agent/*.yaml + model/*.yaml + dataset/*.yaml   │
│  + retrieval/*.yaml                                         │
└─────────────────────────────────────────────────────────────┘
```

---

## 二、当前模块职责

### agents/ — Agent 层（职责最重，问题最多）

| 文件 | 类 | 职责 | 违反原则 |
|------|-----|------|----------|
| `base_agent.py` | `Agent` | 模型调用代理 + 评估 + 消息管理 | 单一职责 (含预测/评估/模型创建) |
| `multi_agent_system.py` | `MultiAgentSystem` | 多Agent管理 + 批量推理 + 模型池 | 流程编排混入 Agent 管理 |
| `mdoc_agent.py` | `MDocAgent` | 5-Agent 协作流程 + 流程控制 | 工作流硬编码 |
| `ablations.py` | `MDAi/MDAt/MDAs` | 消融实验 | 代码重复 90% |

### models/ — 模型层（结构相对清晰）

| 文件 | 类 | 职责 |
|------|-----|------|
| `base_model.py` | `BaseModel` | 定义 predict 接口 + 消息构建 |
| `openai.py` | `MyOpenAI` | OpenAI GPT-4o 调用 + 图片编码 |
| `llama.py` | `Llama3` | Llama 3.1 transformers pipeline |
| `qwen.py` | `Qwen2VL/Qwen2_5VL` | Qwen2-VL 多模态模型 |

### retrieval/ — 检索层（耦合数据集）

| 文件 | 类 | 职责 |
|------|-----|------|
| `base_retrieval.py` | `BaseRetrieval` | 抽象接口（prepare/find_top_k） |
| `text_retrieval.py` | `ColbertRetrieval` | ColBERT v2 文本检索 |
| `image_retrieval.py` | `ColpaliRetrieval` | ColPali 视觉检索 |

### mydatasets/ — 数据层（职责过重）

| 文件 | 类 | 职责 |
|------|-----|------|
| `base_dataset.py` | `BaseDataset` | PDF解析 + 文件I/O + 检索数据组装 + 结果管理 |
|  | `Content` | 数据类（image + image_path + txt） |

### config/ — 配置层

Hydra 结构化配置，支持 YAML 组合。通过 `defaults` 列表实现模块化覆盖。

### scripts/ — CLI 入口

每个脚本通过 `hydra.main` + `sys.path.append` 加载配置并执行。

---

## 三、设计模式识别

| 模式 | 位置 | 评价 |
|------|------|------|
| **策略模式** | `models/` — BaseModel 子类 | ✅ 正确使用 |
| **模板方法** | `MultiAgentSystem.predict_dataset()` | ⚠️ 过于复杂，混入太多逻辑 |
| **简单工厂** | Agent/System 中用 `importlib` 动态创建 | ⚠️ 分散在多处，应统一 |
| **外观模式** | 无 | ❌ 不存在 — scripts 直接操作底层 |

---

## 四、当前架构的核心缺陷

1. **无服务层抽象** — scripts 直接调用 Agent/Model/Dataset，无法替换
2. **依赖方向混乱** — Agent 创建 Model，Agent 包含评估，Dataset 包含 PDF 解析
3. **无接口抽象** — BaseModel 没有强制 `generate()`/`embed()`/`analyze_image()` 分离
4. **硬编码工作流** — MDocAgent 内部写死 5 步流程
5. **print() 散落** — 无统一日志
6. **无 FastAPI 接入** — 只能 CLI 执行
7. **消融代码重复** — 3 个类 90% 相同逻辑

---

## 五、技术栈

| 类别 | 技术 | 版本约束 |
|------|------|----------|
| 语言 | Python 3.12 | |
| 配置 | Hydra (hydra-core) | |
| LLM 调用 | OpenAI SDK, transformers, qwen_vl_utils | torch==2.4 |
| 检索 | ragatouille (ColBERT), colpali_engine==0.1.1 | mteb==1.2 |
| PDF 处理 | PyMuPDF (fitz) | |
| 图像处理 | PIL/Pillow, base64 | |
| 数据 | pandas, json, pickle | |
