# WisdomHub — 当前运行流程分析

> 生成时间: 2026-07-15
> 基线版本: main 分支 (commit dd44340)

---

## 一、总览流程图

```
┌──────────────────────────────────────────────────────────────────┐
│                        WisdomHub 运行流程                         │
└──────────────────────────────────────────────────────────────────┘

Step 0: 数据准备（手动）
  huggingface 下载 → data/<dataset>/documents/*.pdf
                            └── samples.json

Step 1: extract.py
  PDF → PyMuPDF → PNG (pages) + TXT (text)
  输出: tmp/<dataset>/<doc>_{idx}.png + .txt

Step 2: retrieve.py
  加载 samples.json + 提取的内容
  → Text Retrieval (ColBERT) 或 Image Retrieval (ColPali)
  → 写入 top-k 结果
  输出: data/<dataset>/sample-with-retrieval-results.json

Step 3: predict.py
  加载 sample-with-retrieval-results.json
  → MDocAgent 多智能体推理
     ├─ General Agent (Qwen2VL) → 初步回答
     ├─ Critical Agent (自反思) → 提取 text/image 关键信息
     ├─ Text Agent (Llama3) → 文本推理
     ├─ Image Agent (Qwen2VL) → 图像推理
     └─ Sum Agent (Qwen2VL) → 综合答案
  输出: results/<dataset>/<run-name>/<time>.json

Step 4: eval.py
  加载推理结果 JSON
  → OpenAI GPT-4o 评估 (binary_correctness)
  输出: results/<dataset>/<run-name>/<time>_results.json
        results/<dataset>/<run-name>/results.txt
```

---

## 二、各入口详细分析

### 1. extract.py

| 项目 | 详情 |
|------|------|
| **文件路径** | `scripts/extract.py` |
| **执行命令** | `python scripts/extract.py --config-name <dataset>` |
| **输入** | Hydra 配置（`config/base.yaml` + `config/dataset/<dataset>.yaml`） |
| **输入数据** | `data/<dataset>/documents/*.pdf` + `data/<dataset>/samples.json` |
| **核心调用链** | `BaseDataset(config)` → `.extract_content(resolution=144)` → `._extract_content()` → `pymupdf.open(pdf)` |
| **输出文件** | `tmp/<dataset>/<doc_name>_{idx}.png` (每页图像) |
|  | `tmp/<dataset>/<doc_name>_{idx}.txt` (每页文本) |
| **依赖模块** | `mydatasets.base_dataset.BaseDataset` |
| **依赖配置** | `config/dataset/<dataset>.yaml` (`document_path`, `extract_path`, `max_page`) |
| **关键参数** | `resolution=144` (DPI), `max_page` (默认1000) |
| **副作用** | 无，纯文件生成 |

### 2. retrieve.py

| 项目 | 详情 |
|------|------|
| **文件路径** | `scripts/retrieve.py` |
| **执行命令** | `python scripts/retrieve.py --config-name <dataset>` |
| **输入** | Hydra 配置（`config/base.yaml` + `config/retrieval/<text|image>.yaml`） |
| **输入数据** | `data/<dataset>/samples.json` + `tmp/<dataset>/` 下的提取内容 |
| **核心调用链** | `BaseDataset(config)` → `importlib` 动态加载检索类 → `retrieval.find_top_k(dataset)` |
| **输出文件** | `data/<dataset>/sample-with-retrieval-results.json` |
| **检索类型** | |
|  | **Text**: `retrieval.text_retrieval.ColbertRetrieval` (ColBERT v2 via ragatouille) |
|  | **Image**: `retrieval.image_retrieval.ColpaliRetrieval` (ColPali via colpali_engine) |
| **依赖模块** | `mydatasets.base_dataset.BaseDataset`, `retrieval.*` |
| **依赖配置** | `config/retrieval/base.yaml` + `text.yaml`/`image.yaml` + `config/dataset/*.yaml` |
| **关键参数** | `top_k` (默认10), `cuda_visible_devices` |
| **副作用** | 写入检索索引文件到磁盘 (ColBERT 索引目录) |

### 3. predict.py

| 项目 | 详情 |
|------|------|
| **文件路径** | `scripts/predict.py` |
| **执行命令** | `python scripts/predict.py --config-name <dataset> run-name=<name>` |
| **输入** | Hydra 配置（`config/base.yaml` + `config/dataset/<dataset>.yaml`） |
| **输入数据** | `data/<dataset>/sample-with-retrieval-results.json` |
| **核心调用链** | |
|  | 1) Hydra compose 加载 agent/model 子配置 |
|  | 2) `BaseDataset(config)` 初始化 |
|  | 3) `MDocAgent(config)` 初始化 → `MultiAgentSystem.__init__` |
|  |    ├─ 遍历 `config.agents[]`，每个 Agent 动态创建 Model |
|  |    └─ 创建 `sum_agent` (汇总 Agent) |
|  | 4) `mdoc_agent.predict_dataset(dataset)` → 批量循环 |
|  |    └─ `dataset.load_sample_retrieval_data(sample)` → question, texts, images |
|  |    └─ `mdoc_agent.predict(question, texts, images)` → final_ans |
| **Agent 流程** (`MDocAgent.predict`) | |
|  | 1. `general_agent.predict()` → "初步综合回答" |
|  | 2. `general_agent.self_reflect()` → 提取 text/image 关键信息 |
|  | 3. `text_agent.predict()` → 基于文本线索的推理 |
|  | 4. `image_agent.predict()` → 基于图像线索的推理 |
|  | 5. `sum_agent.predict()` → 汇总最终答案 |
| **输出文件** | `results/<dataset>/<run-name>/<YYYY-MM-DD-HH-MM>.json` |
| **输出格式** | 原始 samples JSON + `ans_<run-name>` 字段 + (可选) `ans_<run-name>_message` |
| **依赖模块** | `mydatasets.base_dataset.BaseDataset`, `agents.mdoc_agent.MDocAgent`, `agents.multi_agent_system.MultiAgentSystem`, `agents.base_agent.Agent`, `models.*` |
| **依赖配置** | `config/base.yaml` + `config/agent/*.yaml` + `config/model/*.yaml` |
| **关键参数** | `truncate_len`, `save_freq` (checkpoint频率), `top_k` (检索候选数), `save_message` |
| **副作用** | CUDA 环境变量设置, GPU 内存管理 |

### 4. eval.py

| 项目 | 详情 |
|------|------|
| **文件路径** | `scripts/eval.py` |
| **执行命令** | `python scripts/eval.py --config-name <dataset> run-name=<name>` |
| **输入** | Hydra 配置（`config/base.yaml`） |
| **输入数据** | `results/<dataset>/<run-name>/<最新时间>.json` (自动找最新的) |
| **核心调用链** | `BaseDataset(config)` → `.load_latest_results()` → `Agent(config).eval_dataset(dataset)` |
| **评估逻辑** | 每个 sample: GPT-4o 比较 question + answer + gt → 返回 `{"binary_correctness": 0|1}` |
| **输出文件** | `results/<dataset>/<run-name>/<time>_results.json` (含 binary_correctness) |
|  | `results/<dataset>/<run-name>/results.txt` (平均正确率汇总) |
| **依赖模块** | `mydatasets.base_dataset.BaseDataset`, `agents.base_agent.Agent`, `models.openai.MyOpenAI` |
| **依赖配置** | `config/model/openai.yaml` (需要 API Key) |
| **副作用** | 调用 OpenAI API (产生费用) |

---

## 三、消融实验入口

| 脚本 | 使用的Agent类 | 与 MDocAgent 的区别 |
|------|---------------|---------------------|
| `scripts/ablations/mmdi.py` | `MDAi` | 移除 Text Agent (仅用 Image Agent) |
| `scripts/ablations/mmdt.py` | `MDAt` | 移除 Image Agent (仅用 Text Agent) |
| `scripts/ablations/mmds.py` | `MDAs` | 移除 Critical Agent (无自反思步骤) |

所有消融实验共用相同的配置加载逻辑和 `predict_dataset` 流程。

---

## 四、配置文件依赖关系

```
config/base.yaml                    # 主入口
├── defaults:
│   └── retrieval: text | image     # 决定检索类型
├── dataset:                        # 数据集参数覆盖
├── retrieval:                      # 检索参数覆盖
├── mdoc_agent:                     # 多Agent参数
│   ├── agents[]:
│   │   ├── agent: <name> → config/agent/<name>.yaml
│   │   └── model: <name> → config/model/<name>.yaml
│   └── sum_agent:
│       ├── agent: sum_agent → config/agent/sum_agent.yaml
│       └── model: <name> → config/model/<name>.yaml
└── eval_agent:
    ├── agent: base → config/agent/base.yaml
    └── model: openai → config/model/openai.yaml
```

数据集配置入口: `config/<dataset>.yaml` (mmlb/ldu/ptab/ptext/feta)
```
config/<dataset>.yaml
├── defaults:
│   ├── dataset: <name> → config/dataset/<name>.yaml
│   └── _self_
```

---

## 五、数据流关键路径

```
原始 PDF 文档
  │
  ├─[extract.py]→ PyMuPDF 提取 ──→ tmp/<dataset>/*.png + *.txt
  │
  ├─[retrieve.py]→ ColBERT/ColPali 检索 ──→ data/<dataset>/sample-with-retrieval-results.json
  │     (samples.json + {text_key, image_key} 指向 top-k 页面索引)
  │
  ├─[predict.py]→ MDocAgent 推理 ──→ results/<dataset>/<run-name>/<time>.json
  │     (samples + ans_<run-name>)
  │
  └─[eval.py]→ GPT-4o 评估 ──→ results/<dataset>/<run-name>/<time>_results.json + results.txt
        (samples + binary_correctness + 平均分)
```
