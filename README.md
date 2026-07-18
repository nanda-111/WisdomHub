# WisdomHub — Enterprise Multi-Agent RAG Platform

[![Python](https://img.shields.io/badge/Python-3.12-blue.svg)](https://python.org)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.110+-green.svg)](https://fastapi.tiangolo.com)
[![Milvus](https://img.shields.io/badge/Milvus-2.3-orange.svg)](https://milvus.io)
[![Docker](https://img.shields.io/badge/Docker-10_Services-blue.svg)](docker-compose.yml)
[![Tests](https://img.shields.io/badge/Tests-169_passed-brightgreen.svg)](tests/)

---

## 项目简介

WisdomHub 是一个**企业级多模态 Multi-Agent RAG 平台**，将文档理解、混合检索、多智能体协同推理整合为可扩展的生产级 AI 应用架构。

### 核心能力

- **Multi-Agent 协作** — Planner → Router → RAG/Vision → Reasoning → Report 五阶段状态驱动工作流
- **Hybrid RAG 检索** — Dense (BGE-M3) + Sparse (BM25) + RRF Fusion + BGE-Reranker
- **多模态理解** — Text + Image + PDF Vision + OCR 统一知识检索
- **向量数据库** — Milvus (Dense) + Elasticsearch (Sparse) 双引擎
- **企业级能力** — JWT 认证、RBAC 4 角色、多租户隔离、异步任务、链路追踪
- **生产就绪** — Docker Compose 10 服务编排、CI/CD、Health Check

---

## 系统架构

```
User Query
    │
    ▼
┌─────────────────────────────────────────────────────┐
│                   API Gateway (Nginx)                │
│              JWT Auth / Rate Limit / RBAC            │
└───────────────────────┬─────────────────────────────┘
                        │
┌───────────────────────┼─────────────────────────────┐
│              FastAPI Application                     │
│  /api/v1/chat  │  /api/v1/document  │  /api/v1/task │
└───────────────────────┬─────────────────────────────┘
                        │
        ┌───────────────┼───────────────┐
        │               │               │
   ┌────▼────┐    ┌─────▼──────┐   ┌────▼─────┐
   │  Agent  │    │   Online   │   │ Offline  │
   │Workflow │    │ Retrieval  │   │  Index   │
   └────┬────┘    └─────┬──────┘   └────┬─────┘
        │               │               │
   ┌────▼────┐    ┌─────▼──────┐   ┌────▼─────┐
   │ Planner │    │  Hybrid    │   │  Loader  │
   │ Router  │    │ Retriever  │   │  Parser  │
   │ RAG     │    │ Dense+     │   │ Cleaner  │
   │ Vision  │    │ Sparse     │   │Splitter  │
   │Reasoning│    │ RRF Fusion │   │Embedding │
   │ Report  │    │ Reranker   │   │ Indexer  │
   └─────────┘    └─────┬──────┘   └────┬─────┘
                        │               │
                  ┌─────┴──────┐   ┌────┴─────┐
                  │  Milvus    │   │   BGE-M3 │
                  │  ES BM25   │   │   CLIP   │
                  └────────────┘   └──────────┘
```

---

## 项目结构

```
WisdomHub/
├── main.py                     # FastAPI 入口
├── docker-compose.yml          # 10 服务编排
├── requirements.txt
│
├── api/                        # REST API 层
├── agents/                     # Multi-Agent 系统
│   ├── core/                   #   AgentState + BaseAgent
│   ├── planner/                #   任务规划 (LLM + Rule)
│   ├── router/                 #   条件路由
│   ├── rag_agent/              #   RAG 检索 Agent
│   ├── vision_agent/           #   多模态视觉 Agent
│   ├── reasoning_agent/        #   多源融合推理
│   ├── report_agent/           #   报告生成
│   ├── memory/                 #   对话记忆
│   └── tools/                  #   Tool 系统
│
├── rag/                        # RAG Pipeline
│   ├── offline/                #   离线索引管道
│   │   ├── models/             #     Document / Chunk 模型
│   │   ├── loaders/            #     PDF / Word / Excel / Image
│   │   ├── parser/             #     文档解析
│   │   ├── cleaner/            #     文本清洗
│   │   ├── splitter/           #     Recursive Splitter
│   │   ├── embedding/          #     BGE-M3 Embedding
│   │   └── indexer/            #     Milvus Indexer
│   ├── online/                 #   在线检索管道
│   │   ├── query/              #     QueryProcessor / Rewrite
│   │   ├── retriever/          #     Dense / Sparse / Hybrid / Multimodal
│   │   ├── fusion/             #     RRF Fusion
│   │   ├── rerank/             #     Reranker
│   │   └── context/            #     Context Builder
│   ├── multimodal/             #   多模态管道
│   │   ├── loaders/            #     PDF Visual Loader
│   │   ├── ocr/                #     OCR Service
│   │   ├── embedding/          #     CLIP Image Embedding
│   │   └── indexer/            #     Multimodal Indexer
│   └── vectorstore/            #   向量存储抽象层
│       ├── milvus/             #     Milvus Client
│       └── elasticsearch/      #     ES Provider
│
├── enterprise/                 # 企业服务层
│   ├── permission/             #   RBAC (4 角色, 14 权限)
│   ├── tenant/                 #   多租户隔离
│   ├── cache/                  #   Redis 缓存
│   ├── task/                   #   异步任务管理
│   ├── observability/          #   Agent 链路追踪
│   └── prompt/                 #   Prompt 管理
│
├── models/                     # LLM Provider 层
├── database/                   # SQLAlchemy ORM
├── workflow/                   # Workflow 编排引擎
├── config/                     # 配置中心
├── prompts/                    # Prompt 模板
├── evaluation/                 # RAG 评测体系
├── benchmark/                  # 性能基准
├── datasets/                   # 评测数据集 (50 Q&A)
└── tests/                      # 169 测试用例
```

---

## 快速开始

### 安装

```bash
git clone https://github.com/nanda-111/WisdomHub.git
cd WisdomHub
pip install -r requirements.txt
```

### 配置

```bash
cp .env.example .env
# 编辑 .env: 填写 WISDOMHUB_OPENAI_API_KEY
```

### 启动

```bash
# 开发模式
python main.py
# API 文档 → http://localhost:8000/docs

# Docker 生产模式
docker-compose up -d
# 启动 10 个服务: api + worker + postgres + redis + nginx
#                    + milvus + etcd + minio + elasticsearch
```

---

## API 接口

| Method | Path | 说明 |
|--------|------|------|
| `POST` | `/api/v1/chat` | Multi-Agent 对话 |
| `POST` | `/api/v1/document/upload` | 文档上传 |
| `POST` | `/api/v1/document/index` | 文档索引 |
| `GET` | `/api/v1/document/list` | 文档列表 |
| `POST` | `/api/v1/task` | 创建异步任务 |
| `GET` | `/api/v1/task/{id}` | 查询任务状态 |
| `GET` | `/health` | 健康检查 |
| `GET` | `/readiness` | 就绪探针 |
| `GET` | `/liveness` | 存活探针 |

---

## 代码调用示例

```python
# ── Multi-Agent Workflow ──
from agents.core.state import AgentState
from agents.planner.planner_agent import PlannerAgent
from agents.rag_agent.rag_agent import RAGAgent
from agents.reasoning_agent.reasoning_agent import ReasoningAgent
from agents.report_agent.report_agent import ReportAgent

state = AgentState(query="分析合同风险")
state = PlannerAgent().execute(state)
state = RAGAgent(hybrid_retriever=retriever).execute(state)
state = ReasoningAgent(model_provider=llm).execute(state)
state = ReportAgent(model_provider=llm).execute(state)
print(state.final_answer)

# ── Offline Index Pipeline ──
from rag.offline.loaders import PDFLoader
from rag.offline.cleaner import TextCleaner
from rag.offline.splitter import RecursiveSplitter
from rag.offline.embedding import BGEEmbedding

loader = PDFLoader()
doc = loader.load("document.pdf")
cleaned = TextCleaner().clean(doc)
chunks = RecursiveSplitter(chunk_size=800, chunk_overlap=100).split(cleaned)
embeddings = BGEEmbedding().encode_batch([c.content for c in chunks])

# ── Hybrid Retrieval ──
from rag.online.retriever.hybrid import HybridRetriever
from rag.online.retriever.sparse import SparseRetriever

sparse = SparseRetriever()
sparse.add_documents([{"id": "c1", "content": "员工请假流程...", ...}])
hybrid = HybridRetriever(sparse_retriever=sparse)
results = hybrid.search("请假怎么申请？", top_k=10)
```

---

## 技术栈

| 类别 | 技术 |
|------|------|
| Web 框架 | FastAPI + Uvicorn + Nginx |
| 数据库 | PostgreSQL 16 + SQLAlchemy 2.0 |
| 缓存 | Redis 7 (Memory fallback) |
| 向量数据库 | Milvus 2.3 (IVF_FLAT, COSINE) |
| 全文检索 | Elasticsearch 8.11 (BM25) |
| Embedding | BGE-M3 (1024d) + CLIP (512d) |
| Reranker | BGE-Reranker-v2-m3 (Cross-encoder) |
| LLM | OpenAI GPT-4o / Qwen2-VL / Llama 3.1 |
| Workflow | Self-built DAG + LangGraph-compatible |
| 认证 | JWT (HMAC-SHA256) + RBAC (4 roles) |
| 任务队列 | Redis Queue + ThreadPool fallback |
| 容器化 | Docker Compose (10 services) |
| CI/CD | GitHub Actions |

---

## 性能指标

| Operation | Avg | P95 |
|-----------|-----|------|
| QueryProcessor | <0.1ms | 0.1ms |
| QueryRewrite (rule) | 0.1ms | 0.1ms |
| SparseRetriever (100 docs) | 1.2ms | 1.5ms |
| RRF Fusion (50+50) | <0.1ms | <0.1ms |
| ContextBuilder (10 chunks) | 0.1ms | 0.1ms |
| TextCleaner (1KB) | 0.1ms | 0.2ms |
| RecursiveSplitter (2KB) | 0.3ms | 0.3ms |

---

## 测试

```bash
# 全部测试 (169 cases)
python -m pytest tests/rag/ tests/vectorstore/ tests/agents/ tests/multimodal/ tests/enterprise/ -v

# 各模块独立测试
python -m pytest tests/rag/offline/        # Phase 1: 离线索引 (43 tests)
python -m pytest tests/rag/online/          # Phase 2: 在线检索 (39 tests)
python -m pytest tests/vectorstore/         # Phase 3: 向量基础设施 (15 tests)
python -m pytest tests/agents/              # Phase 4: Agent 编排 (27 tests)
python -m pytest tests/multimodal/          # Phase 5: 多模态 (16 tests)
python -m pytest tests/enterprise/          # Phase 6: 企业服务 (29 tests)

# 性能基准
python benchmark/perf_test.py
```

---

## 环境变量

| 变量 | 默认值 | 说明 |
|------|--------|------|
| `WISDOMHUB_OPENAI_API_KEY` | — | OpenAI API Key |
| `WISDOMHUB_OPENAI_MODEL` | `gpt-4o` | OpenAI 模型名 |
| `DATABASE_URL` | `sqlite:///./data/wisdomhub.db` | 数据库连接 |
| `REDIS_URL` | `redis://localhost:6379/0` | Redis 连接 |
| `MILVUS_HOST` | `localhost` | Milvus 地址 |
| `MILVUS_PORT` | `19530` | Milvus 端口 |
| `ES_HOST` | `localhost` | Elasticsearch 地址 |
| `ES_PORT` | `9200` | Elasticsearch 端口 |
| `WISDOMHUB_JWT_SECRET` | `wisdomhub-dev-...` | JWT 密钥 |
| `WISDOMHUB_LOG_LEVEL` | `INFO` | 日志级别 |

完整列表见 `.env.example` 和 `config/` 目录。

---

## 版本历史

| Phase | 内容 | 测试 |
|-------|------|------|
| Phase 0 | 项目架构扫描分析 | — |
| Phase 1 | Offline Index Pipeline (Loader/Parser/Cleaner/Splitter/Embedding/Indexer) | 43 |
| Phase 2 | Online Hybrid Retrieval (Dense/Sparse/Hybrid/RRF/Context) | 39 |
| Phase 3 | Vector Infrastructure (Milvus + ES + Reranker) | 15 |
| Phase 4 | Multi-Agent Orchestration (Planner/Router/Specialist Agents) | 27 |
| Phase 5 | Multimodal RAG (OCR/CLIP/PDF Vision/Multimodal Retriever) | 16 |
| Phase 6 | Enterprise Production (RBAC/Tenant/Cache/Task/Trace/Prompt) | 29 |
| Phase 7 | Final Optimization (Eval/Benchmark/Docs/Release) | — |
| **Total** | **v1.0 Enterprise AI Agent Platform** | **169** |

---

**WisdomHub v1.0** — Built with ❤️ for enterprise knowledge management.
