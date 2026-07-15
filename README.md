# WisdomHub — 企业级多模态多智能体文档理解平台

[![Python](https://img.shields.io/badge/Python-3.12-blue.svg)](https://python.org)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.110+-green.svg)](https://fastapi.tiangolo.com)
[![Docker](https://img.shields.io/badge/Docker-Ready-blue.svg)](docker-compose.yml)

---

## 项目简介

WisdomHub 是一个**企业级多模态多智能体文档理解平台**，采用 LangGraph 风格的工作流编排，将文本检索、图像检索和多智能体协同推理整合为可扩展的生产级 AI 应用架构。

**核心能力：**

- **多智能体协作** — Planner → Retrieval → Vision → Reasoning → Report 五阶段流水线
- **RAG 检索增强** — ColBERT 文本检索 + ColPali 视觉检索
- **多模态理解** — 同时处理文档文本和图像内容
- **LangGraph 编排** — 条件路由、状态管理、流式执行
- **FastAPI 服务化** — RESTful API + Swagger 文档
- **生产就绪** — JWT 认证、RBAC 权限、Redis 任务队列、Docker 部署、CI/CD

---

## 项目架构

```
Client (HTTP)
    │
    ▼
FastAPI (main.py)
    │
    ├── /api/v1/chat          — 对话接口
    ├── /api/v1/document      — 文档上传/索引
    └── /api/v1/task          — 任务管理
    │
    ▼
Service Layer
    ├── ChatService           — Workflow 调度
    ├── DocumentService       — 文档解析/索引
    ├── TaskService           — 异步任务管理
    └── EvalService           — 模型评估
    │
    ▼
Workflow Engine
    WorkflowGraph / NativeLangGraph
    ├── Planner → Retrieval → Router → Vision/Reasoning → Report
    └── AgentState (共享状态)
    │
    ├── Agents               ├── RAG                    ├── Multimodal
    │   Planner               │   ColBERT (text)         │   ImageProcessor
    │   Retrieval              │   ColPali (vision)       │   DocumentProcessor
    │   Vision                 │   PDF/Image/Text Parser  │   OCRProcessor
    │   Reasoning              │   DocumentSplitter       │   VisionProcessor
    │   Report                 │                          │
    │                          │                          │
    └──────────────┬───────────┴──────────────┬───────────┘
                   │                          │
                   ▼                          ▼
          Model Provider Layer        Database Layer
          OpenAI / Qwen / Llama       SQLAlchemy + SQLite/PostgreSQL
```

---

## 项目结构

```
WisdomHub/
├── main.py                     # FastAPI 入口
├── docker-compose.yml          # Docker 编排 (api+worker+postgres+redis+nginx)
├── Dockerfile / Dockerfile.worker
├── .env.example                # 环境变量模板
├── requirements.txt
│
├── api/                        # REST API 层
│   ├── deps.py                 # FastAPI 依赖注入
│   └── routes/                 # chat / document / task
│
├── services/                   # 业务服务层
│   ├── chat_service.py         # Workflow 调度
│   ├── document_service.py     # 文档上传/解析/索引
│   ├── task_service.py         # 任务生命周期
│   └── eval_service.py         # 模型评估
│
├── workflow/                   # Workflow 编排引擎
│   ├── state.py                # AgentState 共享状态
│   ├── graph.py                # WorkflowGraph 构建器
│   ├── nodes/                  # 5 个 Agent Node
│   ├── routers/                # 条件路由
│   └── langgraph/              # NativeLangGraph + Checkpoint
│
├── agents/                     # Agent 层
│   ├── core/                   # BaseAgent + AgentInput/Output
│   ├── planner/                # PlannerAgent
│   ├── retrieval/              # RetrievalAgent
│   ├── vision/                 # VisionAgent
│   ├── reasoning/              # ReasoningAgent
│   ├── reporter/               # ReportAgent
│   └── registry.py             # AgentRegistry
│
├── models/                     # Model Provider 层
│   ├── interfaces/             # BaseLLMProvider + ModelResponse
│   └── providers/              # OpenAI / Qwen / Llama
│
├── rag/                        # RAG Pipeline
│   ├── schemas/                # Document / Chunk / SearchResult
│   ├── interfaces/             # BaseRetriever
│   ├── providers/              # ColBERT / ColPali
│   ├── parser/                 # PDF / Image / Text Parser
│   └── splitter/               # DocumentSplitter
│
├── multimodal/                 # 多模态处理层
│   ├── schemas/                # ImageContent / OCRResult / MediaDocument
│   ├── processors/             # Image / Document / OCR
│   └── vision/                 # VisionProcessor
│
├── database/                   # 数据库层 (SQLAlchemy + SQLite fallback)
│   ├── models.py               # ORM 模型
│   └── repositories/           # TaskRepository / DocumentRepository
│
├── task_queue/                 # 任务队列 (Redis + Thread fallback)
├── worker/                     # 异步 Worker
├── auth/                       # JWT + RBAC + Password
├── observability/              # Tracer + LLM Trace
├── config/                     # 配置中心 (settings + security)
├── utils/                      # 公共工具 (logger / json / image / device)
├── schemas/                    # 统一 API 响应格式
├── prompts/                    # Prompt 管理
├── scripts/                    # CLI 入口 (保留兼容)
├── tests/                      # 单元/集成/压力测试
└── docs/                       # 架构文档
```

---

## 快速开始

### 安装

```bash
git clone https://github.com/nanda-111/WisdomHub.git
cd WisdomHub
conda create -n wisdomhub python=3.12
conda activate wisdomhub
pip install fastapi uvicorn sqlalchemy
```

### 配置

```bash
cp .env.example .env
# 编辑 .env: 填写 WISDOMHUB_OPENAI_API_KEY
```

### 启动

```bash
python main.py
# API 文档 → http://localhost:8000/docs
# 健康检查 → http://localhost:8000/health
```

### Docker 部署

```bash
docker-compose up -d
# API (8000) + Worker + PostgreSQL + Redis + Nginx (80)
```

---

## API 接口

| Method | Path | 说明 |
|--------|------|------|
| `POST` | `/api/v1/chat` | 对话接口 |
| `POST` | `/api/v1/document/upload` | 文档上传 |
| `POST` | `/api/v1/document/index` | 文档索引 |
| `GET` | `/api/v1/document/list` | 文档列表 |
| `POST` | `/api/v1/task` | 创建任务 |
| `GET` | `/api/v1/task/{id}` | 查询任务 |
| `GET` | `/health` | 健康检查 |
| `GET` | `/readiness` | 就绪探针 |
| `GET` | `/liveness` | 存活探针 |

### 对话示例

```bash
curl -X POST http://localhost:8000/api/v1/chat \
  -H "Content-Type: application/json" \
  -d '{
    "query": "这个文档的主要内容是什么？",
    "context": ["第一页文本..."],
    "images": ["/tmp/page_1.png"]
  }'
```

---

## 代码调用

```python
from workflow.state import AgentState
from workflow.graph import create_default_workflow
from agents.planner.planner_agent import PlannerAgent
from agents.reasoning.reasoning_agent import ReasoningAgent
from agents.reporter.report_agent import ReportAgent
from models.providers.openai_provider import OpenAIProvider

provider = OpenAIProvider({"model": "gpt-4o", "api_key": "sk-xxx"})

graph = create_default_workflow(
    planner_agent=PlannerAgent(),
    reasoning_agent=ReasoningAgent(model_provider=provider),
    report_agent=ReportAgent(model_provider=provider),
)

state = AgentState(query="这个图表说明什么？", images=["chart.png"])
result = graph.invoke(state)
print(result.final_answer)
```

```python
# 流式执行
from workflow.langgraph.native_graph import NativeLangGraph
graph = NativeLangGraph("my_graph")
graph.add_node("step", my_node).set_entry_point("step")
for node_name, state in graph.stream(AgentState(query="..."))：
    print(f"[{node_name}] {state}")
```

---

## 技术栈

| 类别 | 技术 |
|------|------|
| Web 框架 | FastAPI + Uvicorn |
| Workflow | WorkflowGraph + NativeLangGraph |
| 数据库 | SQLAlchemy + SQLite / PostgreSQL |
| 任务队列 | Redis Queue + Thread Fallback |
| 认证 | JWT (HMAC-SHA256) + RBAC |
| LLM | OpenAI GPT-4o / Qwen2-VL / Llama 3.1 |
| 检索 | ColBERT v2 / ColPali |
| 多模态 | PyMuPDF / PIL |
| 容器化 | Docker + Compose + Nginx |
| CI/CD | GitHub Actions |

---

## 环境变量

| 变量 | 默认值 | 说明 |
|------|--------|------|
| `WISDOMHUB_OPENAI_API_KEY` | — | OpenAI API Key |
| `WISDOMHUB_OPENAI_MODEL` | `gpt-4o` | OpenAI 模型名 |
| `WISDOMHUB_JWT_SECRET` | `wisdomhub-dev-...` | JWT 密钥 |
| `DATABASE_URL` | `sqlite:///./data/wisdomhub.db` | 数据库连接 |
| `REDIS_URL` | `redis://localhost:6379/0` | Redis 连接 |
| `WISDOMHUB_LOG_LEVEL` | `INFO` | 日志级别 |

完整列表见 `.env.example`。

---

## 测试

```bash
# 单元测试
python tests/unit/test_logger.py
# 集成测试
python tests/integration/test_workflow.py
# 压力测试
python tests/load/test_concurrency.py
```

---

## 引用

```bibtex
@article{han2025mdocagent,
  title={MDocAgent: A Multi-Modal Multi-Agent Framework for Document Understanding},
  author={Han, Siwei and Xia, Peng and Zhang, Ruiyi and Sun, Tong and Li, Yun and Zhu, Hongtu and Yao, Huaxiu},
  journal={arXiv preprint arXiv:2503.13964},
  year={2025}
}
```

---

MIT License
