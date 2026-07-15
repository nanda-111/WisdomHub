# WisdomHub — Phase 2: Model Provider 层重构报告

> 完成时间: 2026-07-15
> 重构范围: models/ 接口抽象 + Provider 适配层 + 注册机制
> 旧代码修改: 零

---

## 一、新旧 models 架构对比

### 重构前

```
models/
├── base_model.py      # BaseModel: predict() + process_message (混合接口)
├── openai.py           # MyOpenAI: predict() + encode_image (工具混入)
├── llama.py            # Llama3: predict() (纯文本)
└── qwen.py             # Qwen2VL / Qwen2_5VL: predict() (多模态)
```

问题:
- `predict(question, texts, images, history)` 一个方法处理一切
- `process_message` 消息构建逻辑在模型层
- `encode_image` 工具函数在 openai.py
- 无统一返回值格式
- Agent 直接依赖具体模型类

### 重构后

```
models/
├── base_model.py           (保留，兼容旧 Agent)
├── openai.py               (保留，兼容旧 Agent)
├── llama.py                (保留，兼容旧 Agent)
├── qwen.py                 (保留，兼容旧 Agent)
│
├── interfaces/             ← 新增：抽象接口
│   ├── base_model.py       BaseLLMProvider ABC
│   └── model_response.py   ModelResponse 统一响应
│
└── providers/              ← 新增：Provider 适配层
    ├── openai_provider.py  OpenAIProvider (包装 MyOpenAI)
    ├── qwen_provider.py    QwenProvider (包装 Qwen2VL)
    └── llama_provider.py   LlamaProvider (包装 Llama3)
```

---

## 二、Provider 设计

### 抽象接口 (BaseLLMProvider)

```python
class BaseLLMProvider(ABC):
    @abstractmethod
    def generate(self, messages, **kwargs) -> ModelResponse: ...

    def generate_with_image(self, messages, images, **kwargs) -> ModelResponse: ...
    def embed(self, texts, **kwargs) -> List[List[float]]: ...

    @abstractmethod
    def is_available(self) -> bool: ...
    def cleanup(self) -> None: ...
```

### Provider 实现策略

| Provider | 旧类 | 支持 generate | 支持 generate_with_image | 支持 embed |
|----------|------|:---:|:---:|:---:|
| OpenAIProvider | MyOpenAI | ✅ | ✅ (GPT-4o Vision) | ❌ |
| QwenProvider | Qwen2VL / Qwen2_5VL | ✅ | ✅ (多模态) | ❌ |
| LlamaProvider | Llama3 | ✅ | ❌ (NotImplementedError) | ❌ |

每个 Provider **委托**给旧类，不重写推理逻辑。惰性初始化 — Provider 在调用 `generate()` 之前不加载模型。

---

## 三、调用流程图

### 旧方式 (Agent 直接调用)

```
Agent.predict(question, texts, images)
  └→ model = importlib.import_module(config.model.module_name)
  └→ result, messages = model.predict(question, texts, images, history)
  └→ 返回值 (str, list) 元组
```

### 新方式 (通过 Provider)

```
Service / Workflow
  └→ provider = get_provider("qwen", config)
  └→ response = provider.generate([
       {"role": "user", "content": [{"type": "text", "text": "..."}]}
     ])
  └→ response = provider.generate_with_image(messages, ["page1.png", "page2.png"])
  └→ 返回值 ModelResponse (content, messages, model_name, usage, metadata)
```

### 兼容模式 (旧代码继续跑)

```
scripts/predict.py (不变)
  └→ MDocAgent (不变)
     └→ Agent (不变)
        └→ MyOpenAI / Qwen2VL / Llama3 (不变)
           └→ 旧 predict() 路径完全不变
```

---

## 四、MODEL_REGISTRY 注册机制

```python
from utils.model_factory import MODEL_REGISTRY, register_provider, get_provider

# 自动注册（模块导入时执行）
MODEL_REGISTRY = {
    "openai": OpenAIProvider,
    "qwen":   QwenProvider,
    "llama":  LlamaProvider,
}

# 运行时动态注册
from models.providers.openai_provider import OpenAIProvider
register_provider("gpt4", OpenAIProvider)

# 获取 Provider 实例
provider = get_provider("qwen", config)
```

---

## 五、Agent 未来如何接入

```python
# 未来 Phase 5 中 Agent 的新写法:

from utils.model_factory import get_provider

class NewBaseAgent:
    def __init__(self, provider_key: str, config):
        self.model = get_provider(provider_key, config)  # 不自己创建!

    def run(self, question: str) -> str:
        messages = [{"role": "user", "content": question}]
        response = self.model.generate(messages)
        return response.content
```

---

## 六、是否影响旧代码

| 检查项 | 结果 |
|--------|------|
| `git diff -- agents/` | 空 |
| `git diff -- models/ (旧文件)` | 空 |
| `git diff -- scripts/` | 空 |
| `git diff -- retrieval/` | 空 |
| `git diff -- mydatasets/` | 空 |
| `scripts/predict.py` 可运行 | ✅ (未修改) |
| 旧 `models/*.py` 文件 | ✅ 保留未动 |

---

## 七、测试结果

```
Phase 1 测试 (回归):    30/30 通过
Phase 2 新增测试:        43/43 通过
  ├── test_interfaces:  18/18 (ABC 契约 + ModelResponse)
  ├── test_providers:   15/15 (初始化 + 接口 + 清理)
  └── test_registry:    10/10 (注册/获取/覆盖/独立)

总计:                   73/73 通过
```

---

## 八、Phase 3 建议（RAG 层重构）

下一步应处理 `retrieval/` 模块的耦合问题：

1. 创建 `rag/schemas.py` — Document/Chunk 数据结构
2. 创建 `rag/parser.py` — 文档解析器
3. 创建 `rag/retriever.py` — 基于 BaseRetriever 接口包装 ColbertRetrieval / ColpaliRetrieval
4. 解耦 Retriever 与 BaseDataset 的直接依赖
5. 增加 embedding 接口到 BaseLLMProvider
