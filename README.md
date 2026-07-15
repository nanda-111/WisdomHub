# WisdomHub — 企业级多模态多智能体文档理解平台

> 基于 MDocAgent 论文的工程化重构，支持 FastAPI 服务化部署

[![Python](https://img.shields.io/badge/Python-3.12-blue.svg)](https://python.org)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.110+-green.svg)](https://fastapi.tiangolo.com)
[![License](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Docker](https://img.shields.io/badge/Docker-Ready-blue.svg)](docker-compose.yml)

---

## 项目简介

WisdomHub 是一个**企业级多模态多智能体文档理解平台**，基于 MDocAgent 学术论文的工程化重构。项目采用 LangGraph 风格的工作流编排，将文本检索、图像检索和多智能体协同推理整合为可扩展的生产级 AI 应用架构。

**核心能力：**

- **多模态理解** — 同时处理文档文本和图像内容
- **多智能体协作** — Planner → Retrieval → Vision → Reasoning → Report 五阶段流水线
- **RAG 检索增强** — ColBERT 文本检索 + ColPali 视觉检索
- **LangGraph 编排** — 支持条件路由、状态管理、流式执行
- **FastAPI 服务化** — RESTful API + Swagger 文档
- **生产就绪** — JWT 认证、RBAC 权限、Redis 任务队列、Docker 部署、CI/CD

![架构图](media/main_fig.jpg)

---

## 项目架构

```
                              ┌─────────────────┐
                              │  Client (HTTP)  │
                              └────────┬────────┘
                                       │
                              ┌────────▼────────┐
                              │  FastAPI (main) │  ← /api/v1/chat, /api/v1/document/upload
                              └────────┬────────┘
                                       │
                         ┌─────────────┼─────────────┐
                         │             │             │
                  ┌──────▼──┐  ┌──────▼──┐  ┌──────▼──┐
                  │  Chat   │  │Document │  │  Task   │
                  │ Service │  │ Service │  │ Service │
                  └────┬────┘  └────┬────┘  └────┬────┘
                       │            │            │
                       ▼            ▼            ▼
              ┌────────────────┬──────────────────────┐
              │        Workflow Runtime               │
              │  (NativeLangGraph / CustomRuntime)    │
              └────────────────┬──────────────────────┘
                               │
          ┌────────────────────┼────────────────────────┐
          │                    │                        │
   ┌──────▼─────┐  ┌──────────▼──┐  ┌──────────────────▼──┐
   │  Agents    │  │    RAG      │  │   Multimodal        │
   │            │  │             │  │                      │
   │ Planner    │  │ Retriever   │  │ ImageProcessor      │
   │ Retrieval  │  │ Parser      │  │ DocumentProcessor   │
   │ Vision     │  │ Splitter    │  │ OCRProcessor        │
   │ Reasoning  │  │ ColBERT     │  │ VisionProcessor     │
   │ Report     │  │ ColPali     │  │                      │
   └──────┬─────┘  └──────┬──────┘  └──────────┬───────────┘
          │               │                     │
          ▼               ▼                     ▼
   ┌──────────────────────────────────────────────────────┐
   │              Model Provider Layer                    │
   │     OpenAI (GPT-4o)  │  Qwen2-VL  │  Llama 3.1     │
   └──────────────────────────────────────────────────────┘
```

```
📁 项目目录结构

wisdomhub/
├── main.py                    # FastAPI 应用入口
├── docker-compose.yml         # Docker 编排 (api+worker+postgres+redis+nginx)
├── Dockerfile                 # API 镜像
├── Dockerfile.worker          # Worker 镜像
├── .env.example               # 环境变量模板
├── requirements.txt           # Python 依赖
│
├── api/                       # REST API 层
│   ├── deps.py                # FastAPI 依赖注入
│   └── routes/                # chat / document / task 路由
│
├── services/                  # 业务服务层
│   ├── chat_service.py        # 对话服务 (Workflow 调度)
│   ├── document_service.py    # 文档上传、解析、索引
│   ├── task_service.py        # 任务生命周期管理
│   └── eval_service.py        # 模型评估服务
│
├── workflow/                  # 工作流编排引擎
│   ├── state.py               # AgentState 共享状态
│   ├── graph.py               # WorkflowGraph 构建器
│   ├── nodes/                 # Planner / Retrieval / Vision / Reasoning / Report Node
│   ├── routers/               # 条件路由 (task_router)
│   ├── langgraph/             # 原生 LangGraph + Checkpoint
│   ├── runtime/               # Runtime 抽象 (Custom / LangGraph)
│   └── legacy_adapter.py      # 旧 MDocAgent 兼容适配器
│
├── agents/                    # 智能体层 (新旧并行)
│   ├── base_agent.py          # 旧 Agent 类 (保留兼容)
│   ├── mdoc_agent.py          # 旧 MDocAgent (保留兼容)
│   ├── core/                  # 新 BaseAgent + AgentInput/Output
│   ├── planner/               # PlannerAgent (任务规划)
│   ├── retrieval/             # RetrievalAgent (检索代理)
│   ├── vision/                # VisionAgent (视觉理解)
│   ├── reasoning/             # ReasoningAgent (推理融合)
│   ├── reporter/              # ReportAgent (答案汇总)
│   └── registry.py            # AgentRegistry (按名称注册)
│
├── models/                    # 模型调用层
│   ├── interfaces/            # BaseLLMProvider + ModelResponse
│   └── providers/             # OpenAI / Qwen / Llama Provider
│
├── rag/                       # RAG Pipeline
│   ├── schemas/               # Document / Chunk / SearchResult
│   ├── interfaces/            # BaseRetriever 抽象
│   ├── providers/             # ColBERT / ColPali Provider
│   ├── parser/                # PDF / Image / Text Parser
│   └── splitter/              # DocumentSplitter (page / fixed_size / sentence)
│
├── multimodal/                # 多模态处理层
│   ├── schemas/               # ImageContent / OCRResult / MediaDocument
│   ├── processors/            # Image / Document / OCR Processor
│   └── vision/                # VisionProcessor (Provider 注入)
│
├── database/                  # 统一数据库层 (SQLAlchemy + SQLite fallback)
│   ├── models.py              # ORM 模型 (Task/Document/Session/User)
│   └── repositories/          # TaskRepository / DocumentRepository
│
├── storage/                   # 数据库 fallback 层 (纯 SQLite)
│   ├── database.py            # Database 连接管理器
│   └── models.py              # TaskRecord / DocumentRecord DTO
│
├── task_queue/                # 任务队列 (Redis + Thread fallback)
│   └── task_queue.py          # RedisQueue / ThreadQueue
│
├── worker/                    # 异步任务 Worker
│   ├── main.py                # Worker 入口
│   └── task_worker.py         # TaskWorker 处理器
│
├── auth/                      # 认证与鉴权
│   ├── jwt/                   # Access / Refresh Token + 黑名单
│   ├── password.py            # bcrypt 密码哈希
│   └── models/                # User / Role / Permission (RBAC)
│
├── observability/             # 可观测性
│   ├── tracer.py              # RequestTracer / WorkflowTracer
│   └── llm_trace.py           # LLM 调用追踪 (token/延迟/成本)
│
├── config/                    # 配置中心
│   ├── settings.py            # 环境变量 + Hydra 兼容
│   ├── security.py            # JWT / 数据库 / LLM 配置
│   └── *.yaml                 # Hydra 配置 (保留)
│
├── utils/                     # 公共工具
│   ├── logger.py              # 统一日志 (Python logging)
│   ├── model_factory.py       # 模型工厂 + Provider 注册
│   ├── json_utils.py          # JSON 安全解析
│   ├── image_utils.py         # 图片编码/加载/元数据
│   └── device.py              # GPU/CPU 设备管理
│
├── schemas/                   # 统一 API 响应格式
│   └── api_response.py        # APIResponse + ChatData
│
├── prompts/                   # Prompt 管理
│   ├── planner.yaml / reasoning.yaml / vision.yaml / report.yaml
│
├── scripts/                   # 旧 CLI 入口 (保留兼容)
│   ├── extract.py             # PDF 内容提取
│   ├── retrieve.py            # 检索执行
│   ├── predict.py             # 多 Agent 推理
│   └── eval.py                # 结果评估
│
├── tests/                     # 测试套件
│   ├── unit/                  # 单元测试 (30 个文件)
│   ├── integration/           # 集成测试 (5 个文件)
│   └── load/                  # 压力测试
│
└── docs/                      # 架构文档 (16 份)
```

---

## 快速开始

### 1. 环境要求

- Python 3.12+
- CUDA (可选，本地模型推理)
- Docker (可选，生产部署)

### 2. 安装

```bash
# 克隆项目
git clone https://github.com/nanda-111/WisdomHub.git
cd WisdomHub

# 创建虚拟环境
conda create -n wisdomhub python=3.12
conda activate wisdomhub

# 安装依赖
pip install fastapi uvicorn sqlalchemy
# 完整依赖见 install.sh 或 requirements.txt
```

### 3. 配置

```bash
# 复制环境变量模板
cp .env.example .env

# 编辑 .env，填写必要配置
# WISDOMHUB_OPENAI_API_KEY=sk-your-key    # OpenAI API Key (必需)
# WISDOMHUB_JWT_SECRET=your-secret        # JWT 密钥 (生产环境务必修改)
```

### 4. 启动 API 服务

```bash
# 开发模式
python main.py

# 或使用 uvicorn
uvicorn main:app --host 0.0.0.0 --port 8000 --reload
```

访问：
- API 文档: [http://localhost:8000/docs](http://localhost:8000/docs)
- 健康检查: [http://localhost:8000/health](http://localhost:8000/health)

### 5. Docker 部署

```bash
docker-compose up -d
```

启动服务：API (8000) + Worker + PostgreSQL + Redis + Nginx (80)

---

## API 接口

### 对话接口

```http
POST /api/v1/chat
Content-Type: application/json

{
  "query": "这个文档的主要内容是什么？",
  "context": ["第一页的文本内容..."],
  "images": ["/tmp/page_1.png"],
  "session_id": "sess_abc123"
}
```

响应：

```json
{
  "answer": "该文档主要讨论了...",
  "session_id": "sess_abc123",
  "request_id": "req_a1b2c3d4",
  "sources": [
    {"doc_id": "report_2024", "page": 3, "text": "...", "score": 0.95}
  ],
  "confidence": 0.85
}
```

### 文档上传

```http
POST /api/v1/document/upload
Content-Type: multipart/form-data

file: document.pdf
```

### 任务管理

```http
POST /api/v1/task
{"type": "document_index", "params": {"file_path": "..."}}

GET /api/v1/task/{task_id}
```

### 其他接口

| Method | Path | Description |
|--------|------|-------------|
| `GET` | `/health` | 健康检查 |
| `GET` | `/readiness` | 就绪探针 (DB + Queue) |
| `GET` | `/liveness` | 存活探针 |
| `GET` | `/api/v1/document/list` | 文档列表 |
| `POST` | `/api/v1/document/index` | 文档索引 |

---

## 代码调用示例

```python
# === 使用 Workflow Graph ===
from workflow.state import AgentState
from workflow.graph import create_default_workflow
from agents.planner.planner_agent import PlannerAgent
from agents.retrieval.retrieval_agent import RetrievalAgent
from agents.reasoning.reasoning_agent import ReasoningAgent
from agents.reporter.report_agent import ReportAgent
from models.providers.openai_provider import OpenAIProvider

# 创建 Provider
provider = OpenAIProvider({"model": "gpt-4o", "api_key": "sk-xxx", "temperature": 0})

# 创建 Graph
graph = create_default_workflow(
    planner_agent=PlannerAgent(),
    retrieval_agent=RetrievalAgent(retriever=mock_retriever),
    reasoning_agent=ReasoningAgent(model_provider=provider),
    report_agent=ReportAgent(model_provider=provider),
)

# 执行推理
state = AgentState(query="这个图表说明了什么？", images=["chart.png"])
result = graph.invoke(state)
print(result.final_answer)
```

```python
# === 使用 ChatService ===
from services.chat_service import ChatService
from workflow.graph import create_default_workflow

service = ChatService(create_default_workflow(...))
result = await service.chat(
    query="这份报告的核心结论是什么？",
    context=["报告文本..."],
    images=["page_3.png"],
    session_id="sess_001",
)
```

---

## 旧 CLI 入口 (保留兼容)

原有 MDocAgent 研究代码完整保留，可通过命令行运行：

```bash
# Step 1: 提取文档
python scripts/extract.py --config-name mmlb

# Step 2: 检索
python scripts/retrieve.py --config-name mmlb

# Step 3: 推理
python scripts/predict.py --config-name mmlb run-name=experiment_1

# Step 4: 评估
python scripts/eval.py --config-name mmlb run-name=experiment_1
```

---

## 重构历程

WisdomHub 从学术研究代码 `MDocAgent` 出发，经历 9 个阶段的工程化重构：

| 阶段 | 内容 | 关键产出 |
|------|------|---------|
| Phase 0 | 安全基线建立 | 架构文档、依赖分析、迁移计划 |
| Phase 1 | 基础设施层 | utils/ (logger / model_factory / json_utils / image_utils / device) |
| Phase 2 | Model Provider 层 | 抽象接口 BaseLLMProvider + OpenAI/Qwen/Llama Provider |
| Phase 3 | RAG Pipeline 解耦 | Document/Chunk 数据模型 + ColBERT/ColPali Provider |
| Phase 4 | 多模态处理层 | ImageContent/OCRResult + 4 个 Processor |
| Phase 5 | Agent 架构拆分 | BaseAgent + 5 个专业 Agent + Registry + Prompt 管理 |
| Phase 6 | Workflow 编排层 | StateGraph + Node + Router + LegacyAdapter + LangGraph |
| Phase 7 | 服务化 + API | services/ + api/ + FastAPI + main.py |
| Phase 8 | 生产增强 | Storage + Worker + Auth (JWT/RBAC) + Observability + Docker |
| Phase 9 | 云部署 | Redis Queue + SQLAlchemy + Checkpoint + CI/CD + Nginx |
| Phase 9.1 | 代码优化 | 删除 3 个冗余文件、统一配置、print→logger |

**重构原则：零旧代码删除，100% 向后兼容。**

---

## 运行测试

```bash
# 全部测试
python -m pytest tests/ -x -q

# 集成测试
python tests/integration/test_database.py
python tests/integration/test_auth.py
python tests/integration/test_rag_pipeline.py
python tests/integration/test_workflow.py

# 压力测试
python tests/load/test_concurrency.py
```

---

## 技术栈

| 类别 | 技术 |
|------|------|
| Web 框架 | FastAPI + Uvicorn |
| 工作流 | LangGraph (自定义实现) |
| 数据库 | SQLAlchemy + SQLite / PostgreSQL |
| 任务队列 | Redis Queue + Thread Fallback |
| 认证 | JWT (HMAC-SHA256) + RBAC |
| LLM | OpenAI GPT-4o / Qwen2-VL / Llama 3.1 |
| 检索 | ColBERT v2 / ColPali |
| 多模态 | PyMuPDF / PIL / OCR |
| 容器化 | Docker + Docker Compose + Nginx |
| CI/CD | GitHub Actions |

---

## 环境变量

| 变量 | 默认值 | 说明 |
|------|--------|------|
| `WISDOMHUB_OPENAI_API_KEY` | — | OpenAI API Key (必需) |
| `WISDOMHUB_OPENAI_MODEL` | `gpt-4o` | OpenAI 模型 |
| `WISDOMHUB_JWT_SECRET` | `wisdomhub-dev-...` | JWT 签名密钥 |
| `DATABASE_URL` | `sqlite:///./data/wisdomhub.db` | 数据库连接 |
| `REDIS_URL` | `redis://localhost:6379/0` | Redis 连接 |
| `WISDOMHUB_LOG_LEVEL` | `INFO` | 日志级别 |
| `WISDOMHUB_CUDA_DEVICES` | `0` | GPU 设备 |

完整列表见 `.env.example`。

---

## 引用

本项目的核心算法基于以下论文：

```bibtex
@article{han2025mdocagent,
  title={MDocAgent: A Multi-Modal Multi-Agent Framework for Document Understanding},
  author={Han, Siwei and Xia, Peng and Zhang, Ruiyi and Sun, Tong and Li, Yun and Zhu, Hongtu and Yao, Huaxiu},
  journal={arXiv preprint arXiv:2503.13964},
  year={2025}
}
```

---

## License

MIT License — 详见 [LICENSE](LICENSE)
