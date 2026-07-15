# WisdomHub — 工程化重构迁移计划

> 生成时间: 2026-07-15
> 基线提交: dd44340

---

## 一、迁移原则

1. **保留原有功能** — 所有 `model.predict()` 调用逻辑不变
2. **不删除已有代码能力** — 原 `scripts/` 入口全部保留
3. **不修改模型效果** — 模型加载、参数、prompt 完全不变
4. **不改变输入输出结果** — 数据流路径保持一致
5. **先迁移，再优化** — 每步迁移后验证
6. **向下兼容** — 新代码与旧代码共存，逐步切换

---

## 二、迁移步骤（按风险升序）

### Phase 0: 基线建立 ✅ (当前阶段)

- [x] 分析当前架构
- [x] 建立依赖文档
- [x] 创建基线测试目录
- [ ] 完成基线运行验证

---

### Phase 1: 基础设施层 🟢 低风险

**目标**: 新增基础设施，零侵入原有代码

| 步骤 | 内容 | 风险 |
|------|------|------|
| **1.1 utils/** | 新增 `utils/logger.py`（统一日志）<br>新增 `utils/image_utils.py`（提取 encode_image）<br>新增 `utils/json_utils.py`（提取 extract_evaluation_metrics）<br>新增 `utils/model_factory.py`（统一 importlib 逻辑） | 🟢 |
| **1.2 config/** | 新增 `config/settings.py`（Pydantic Settings + 环境变量支持）<br>**不修改**原有 Hydra YAML | 🟢 |
| **1.3 新建 backend/ 目录** | 创建 `backend/` 根目录结构 | 🟢 |

**验证**: 运行 `python -c "from backend.utils.logger import get_logger"` 不报错

---

### Phase 2: 模型层迁移 🟢 低风险

**目标**: 复制 models/ 到 backend/models/，增加接口抽象

| 步骤 | 内容 | 旧位置 | 新位置 |
|------|------|--------|--------|
| **2.1 接口抽象** | 新增 `backend/models/base.py` — 定义 `BaseLLM`, `BaseEmbedding`, `BaseVision` 抽象类 | `models/base_model.py` | `backend/models/base.py` |
| **2.2 LLM 模型** | 迁移 OpenAI, Llama 到 `backend/models/` | `models/openai.py`, `models/llama.py` | `backend/models/openai_model.py`, `backend/models/llama_model.py` |
| **2.3 Vision 模型** | 迁移 Qwen2VL 到 `backend/models/` | `models/qwen.py` | `backend/models/qwen_model.py` |
| **2.4 工具提取** | `encode_image` 从 openai.py 移到 utils | `models/openai.py:5-7` | `backend/utils/image_utils.py` |

**验证**: `python scripts/predict.py --config-name mmlb run-name=baseline_test` 结果不变

---

### Phase 3: 多模态层迁移 🟡 中风险

**目标**: 从 BaseDataset 提取 PDF 解析和图片处理逻辑

| 步骤 | 内容 | 旧位置 | 新位置 |
|------|------|--------|--------|
| **3.1 文档处理器** | 提取 PDF→PNG/TXT 逻辑 | `mydatasets/base_dataset.py:_extract_content` | `backend/multimodal/document_processor.py` |
| **3.2 图像处理器** | 图片加载、预处理 | `mydatasets/base_dataset.py:load_image` | `backend/multimodal/image_processor.py` |
| **3.3 Content 类** | 数据类迁移 | `mydatasets/base_dataset.py:Content` | `backend/multimodal/schemas.py` |

**验证**: `python scripts/extract.py --config-name mmlb` 输出结果一致

---

### Phase 4: RAG 层重构 🟡 中风险

**目标**: 解耦 retrieval/ 与 BaseDataset，增加 Document/Chunk 抽象

| 步骤 | 内容 | 旧位置 | 新位置 |
|------|------|--------|--------|
| **4.1 Document 抽象** | 新增 Document/Chunk 数据结构 | 无 | `backend/rag/schemas.py` |
| **4.2 Parser** | 文档解析器（TXT→Chunk） | `mydatasets/base_dataset.py` | `backend/rag/parser.py` |
| **4.3 Splitter** | 文档分割器 | 无 (当前无分块逻辑) | `backend/rag/splitter.py` |
| **4.4 Embedder** | 嵌入生成（ColBERT/ColPali） | `retrieval/text_retrieval.py`, `retrieval/image_retrieval.py` | `backend/rag/embedder.py` |
| **4.5 Retriever** | 检索接口 + 原逻辑 | `retrieval/*.py` | `backend/rag/retriever.py` |
| **4.6 Reranker** | 重排序（预留） | 无 | `backend/rag/reranker.py` |

**验证**: `python scripts/retrieve.py --config-name mmlb` 检索结果一致

---

### Phase 5: Agent 层重构 🔴 高风险

**目标**: 拆分 Agent 职责，移除 Model 创建和评估逻辑

| 步骤 | 内容 | 旧位置 | 新位置 |
|------|------|--------|--------|
| **5.1 BaseAgent** | 抽象基类（移除 Model 创建） | `agents/base_agent.py` | `backend/agents/base_agent.py` |
| **5.2 GeneralAgent** | 综合Agent（prompt从配置加载） | `mdoc_agent.py` 内联 | `backend/agents/general_agent.py` |
| **5.3 TextAgent** | 文本Agent | `mdoc_agent.py` 内联 | `backend/agents/text_agent.py` |
| **5.4 ImageAgent** | 图像Agent | `mdoc_agent.py` 内联 | `backend/agents/image_agent.py` |
| **5.5 CriticalAgent** | 自反思Agent | `mdoc_agent.py` 内联 | `backend/agents/critical_agent.py` |
| **5.6 SumAgent** | 汇总Agent | `multi_agent_system.py:sum()` | `backend/agents/sum_agent.py` |

**关键约束**: Agent 不接受 Model 实例，只接受抽象接口。通过 `model_factory` 注入。

**验证**: `python scripts/predict.py --config-name mmlb run-name=phase5_test` 推理结果一致

---

### Phase 6: 工作流层 🔴 高风险

**目标**: 提取硬编码流程，支持配置化编排

| 步骤 | 内容 | 旧位置 | 新位置 |
|------|------|--------|--------|
| **6.1 BaseWorkflow** | 工作流抽象基类 | 无 | `backend/workflow/base_workflow.py` |
| **6.2 MDocWorkflow** | 从 MDocAgent.predict 提取 | `agents/mdoc_agent.py:15-48` | `backend/workflow/mdoc_workflow.py` |
| **6.3 消融工作流** | 从 ablations.py 提取 | `agents/ablations.py` | `backend/workflow/ablation_workflows.py` |
| **6.4 工作流注册** | 支持动态加载工作流 | 无 | `backend/workflow/registry.py` |

**验证**: 所有消融实验结果与旧代码一致

---

### Phase 7: 服务层 + API 🟡 中风险

**目标**: 组合 Agent + RAG + Model，提供业务接口

| 步骤 | 内容 | 新位置 |
|------|------|--------|
| **7.1 DocumentService** | 文档上传→解析→嵌入→存储 | `backend/services/document_service.py` |
| **7.2 ChatService** | 对话服务（Workflow 调度） | `backend/services/chat_service.py` |
| **7.3 EvalService** | 评估服务（从 Agent.eval 提取） | `backend/services/eval_service.py` |
| **7.4 FastAPI 路由** | `/chat`, `/document/upload`, `/task/status` | `backend/api/routes/` |
| **7.5 main.py** | FastAPI 入口 + 生命周期管理 | `backend/main.py` |

---

### Phase 8: 清理与测试 🟢 低风险

- [ ] 新增单元测试 (`tests/unit/`)
- [ ] 新增集成测试 (`tests/integration/`)
- [ ] 更新 README.md
- [ ] 添加 `requirements.txt`
- [ ] 清理冗余 import

---

## 三、风险矩阵

| 阶段 | 影响范围 | 回滚难度 | 依赖复杂度 |
|------|----------|----------|------------|
| Phase 1 (utils/config) | 无 (仅新增) | 无 | 无 |
| Phase 2 (models) | 低 (独立模块) | 低 | 仅外部库 |
| Phase 3 (multimodal) | 中 (提取自dataset) | 中 | BaseDataset |
| Phase 4 (rag) | 中 (改retrieval) | 中 | BaseDataset |
| Phase 5 (agents) | 高 (核心业务) | 高 | models + config |
| Phase 6 (workflow) | 高 (流程重写) | 高 | agents |
| Phase 7 (services+api) | 中 (新层) | 中 | 所有下层 |
| Phase 8 (清理) | 低 | 低 | 无 |

---

## 四、每阶段验证清单

完成每个 Phase 后必须验证：

```bash
# 1. 导入测试
python -c "from backend.<module> import <class>"

# 2. 配置加载测试
python -c "from backend.config.settings import Settings; print(Settings())"

# 3. 原有流程回归 (以mmlb为例)
python scripts/extract.py --config-name mmlb
python scripts/retrieve.py --config-name mmlb
python scripts/predict.py --config-name mmlb run-name=regression_test
python scripts/eval.py --config-name mmlb run-name=regression_test
```

---

## 五、关键决策点

| 决策 | 选项 | 建议 |
|------|------|------|
| 配置管理 | 保持 Hydra vs 迁移 Pydantic | **保持 Hydra**，Pydantic 作为补充 |
| 模型加载 | 保持 importlib vs 依赖注入 | **逐步改为 DI**，通过 model_factory |
| 工作流引擎 | 手动编排 vs LangGraph | **先手动**，抽象接口后再评估 |
| 向量数据库 | ColBERT/ColPali vs 通用VectorStore | **保持现有**，包装接口 |
| 向后兼容 | 新旧共存 vs 直接替换 | **新旧共存**，原 scripts/ 不变 |
