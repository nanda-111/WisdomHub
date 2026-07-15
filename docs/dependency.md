# WisdomHub — 模块依赖关系文档

> 生成时间: 2026-07-15
> 基线提交: dd44340

---

## 一、依赖矩阵（行依赖列）

| 被依赖 →<br>依赖 ↓ | agents | models | retrieval | mydatasets | config |
|---------------------|--------|--------|-----------|------------|--------|
| **agents**          | 🔴 自依赖 | ✅ 强依赖 | ❌ | ✅ 弱依赖 | ✅ 强依赖 |
| **models**          | ❌ | 🔴 自依赖 | ❌ | ❌ | ✅ 强依赖 |
| **retrieval**       | ❌ | ❌ | 🔴 自依赖 | ✅ 强依赖 | ✅ 强依赖 |
| **mydatasets**      | ❌ | ❌ | ❌ | 🔴 | ✅ 强依赖 |
| **scripts**         | ✅ | ❌ (间接) | ✅ | ✅ | ✅ |
| **config**          | ❌ | ❌ | ❌ | ❌ | 🔴 |

图例: ✅ = 直接导入 | ❌ = 无依赖 | 🔴 = 自身

---

## 二、逐模块依赖分析

### 1. models/ （最底层，最纯净）

```
models/
├── base_model.py
│   └── 依赖: torch (仅用于 cuda.empty_cache)
│   └── 无业务模块依赖 ✅
│
├── openai.py
│   ├── 依赖: models.base_model.BaseModel
│   ├── 依赖: openai (OpenAI SDK)
│   └── 依赖: base64 (标准库)
│
├── llama.py
│   ├── 依赖: models.base_model.BaseModel
│   ├── 依赖: torch, transformers
│   └── 强绑定: meta-llama/Meta-Llama-3.1-8B-Instruct
│
└── qwen.py
    ├── 依赖: models.base_model.BaseModel
    ├── 依赖: torch, transformers, qwen_vl_utils
    └── 强绑定: Qwen/Qwen2-VL-7B-Instruct, Qwen/Qwen2.5-VL-7B-Instruct
```

**结论**: models/ 层无业务依赖，可独立迁移。✅

---

### 2. mydatasets/ （数据层）

```
mydatasets/
└── base_dataset.py
    ├── 依赖: PIL.Image
    ├── 依赖: pymupdf (PDF 解析)
    ├── 依赖: json, re, os, glob, datetime (标准库)
    ├── 依赖: dataclasses (标准库)
    ├── 依赖: tqdm (进度条)
    └── 无 models/agents/retrieval 依赖 ✅
```

**结论**: BaseDataset 只依赖外部库，无业务模块依赖。但职责过重（PDF解析 + 文件I/O + 检索数据组装），应拆分。

---

### 3. retrieval/ （耦合数据集）

```
retrieval/
├── base_retrieval.py
│   └── 依赖: mydatasets.base_dataset.BaseDataset ⚠️
│       (仅在类型注解中使用，无运行时调用)
│
├── text_retrieval.py
│   ├── 依赖: retrieval.base_retrieval.BaseRetrieval
│   ├── 依赖: mydatasets.base_dataset.BaseDataset ⚠️
│   ├── 依赖: ragatouille (ColBERT)
│   └── 依赖: json, os, tqdm
│
└── image_retrieval.py
    ├── 依赖: retrieval.base_retrieval.BaseRetrieval
    ├── 依赖: mydatasets.base_dataset.BaseDataset ⚠️
    ├── 依赖: colpali_engine (ColPali)
    ├── 依赖: transformers (AutoProcessor)
    └── 依赖: torch, PIL, pickle, os
```

**结论**: retrieval/ 通过 BaseDataset 间接耦合数据格式。重构应让其依赖抽象的 Document/Chunk 而非直接依赖 BaseDataset。

---

### 4. agents/ （耦合最严重）

```
agents/
├── base_agent.py
│   ├── 依赖: models.base_model.BaseModel ⚠️
│   ├── 依赖: mydatasets.base_dataset.BaseDataset ⚠️
│   ├── 依赖: importlib (动态创建 Model) ⚠️
│   └── 依赖: json, os, pandas, tqdm, re
│
├── multi_agent_system.py
│   ├── 依赖: agents.base_agent.Agent
│   ├── 依赖: mydatasets.base_dataset.BaseDataset ⚠️
│   ├── 依赖: importlib (动态创建 Agent + Model) ⚠️
│   └── 依赖: json, torch, tqdm
│
├── mdoc_agent.py
│   ├── 依赖: agents.multi_agent_system.MultiAgentSystem
│   └── 依赖: agents.base_agent.Agent
│   └── 依赖: json (内联JSON解析)
│
└── ablations.py
    ├── 依赖: agents.mdoc_agent.MDocAgent
    └── 依赖: json
```

**关键问题**:

1. `Agent.__init__` 动态创建 Model: `importlib.import_module(config.model.module_name)`
2. `MultiAgentSystem.__init__` 同时创建 Agent 和 Model，充当 DI 容器
3. `Agent.eval_dataset()` 直接操作 BaseDataset
4. `MultiAgentSystem.predict_dataset()` 直接操作 BaseDataset

---

### 5. scripts/ （入口层）

```
scripts/
├── extract.py
│   └── 依赖: mydatasets.base_dataset.BaseDataset
│   └── 依赖: hydra
│
├── retrieve.py
│   └── 依赖: mydatasets.base_dataset.BaseDataset
│   └── 依赖: retrieval 模块 (importlib 动态加载)
│   └── 依赖: hydra
│
├── predict.py
│   └── 依赖: mydatasets.base_dataset.BaseDataset
│   └── 依赖: agents.mdoc_agent.MDocAgent
│   └── 依赖: hydra
│
├── eval.py
│   └── 依赖: mydatasets.base_dataset.BaseDataset
│   └── 依赖: agents.base_agent.Agent
│   └── 依赖: hydra
│
└── ablations/*.py
    └── 依赖: mydatasets.base_dataset.BaseDataset
    └── 依赖: agents.ablations (MDAi/MDAt/MDAs)
    └── 依赖: hydra
```

---

## 三、依赖原则评估

### ✅ 当前符合的

- models/ 不依赖 agents/ ✅
- models/ 不依赖 retrieval/ ✅
- retrieval/ 不依赖 agents/ ✅

### ❌ 当前违反的

| 违规 | 描述 | 严重性 |
|------|------|--------|
| Agent 创建 Model | `Agent.__init__` 使用 importlib 创建模型实例 | 🔴 高 |
| Agent 直接访问 Dataset | `Agent.eval_dataset(dataset: BaseDataset)` | 🔴 高 |
| System 充当 DI 容器 | `MultiAgentSystem.__init__` 管理模型生命周期 | 🔴 高 |
| Retrieval 依赖 Dataset | `ColbertRetrieval.prepare(dataset: BaseDataset)` | 🟡 中 |
| 工作流硬编码 | `MDocAgent.predict` 写死 5 步流程 | 🟡 中 |
| 消融代码重复 | MDAi/MDAt/MDAs 90% 代码相同 | 🟡 中 |
| print() 散落 | 无统一日志 | 🟢 低 |

---

## 四、后续重构目标依赖方向

```
api/ ──────────────────────────────────────┐
  ↓                                        │
services/                                  │
  ↓                                        │
workflow/ ───→ agents/ ───→ models/        │
  │              │                         │
  │              └──→ rag/ ───→ multimodal/│
  │                        │              │
  └────────────────────────┘              │
         ↓                                │
    database/ ←───────────────────────────┘
         ↓
      config/
         ↓
      utils/
```

规则: **上层可依赖下层，下层不可依赖上层。同层模块通过接口交互。**
