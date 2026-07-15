# WisdomHub — Phase 4: Multimodal Processing Layer 重构报告

> 完成时间: 2026-07-15
> 重构范围: 多模态处理层 — Schemas / Processors / Vision
> 旧代码修改: 零

---

## 一、旧多模态流程 vs 新架构

### 旧流程 (分散)

```
mydatasets/BaseDataset
  ├── _extract_content()  → PDF → PNG + TXT
  ├── load_image()        → PIL.Image.open()
  └── load_processed_content() → List[Content(image, image_path, txt)]

models/openai.py
  └── encode_image()      → base64 编码

models/qwen.py
  └── create_image_message() → 图片作为消息

retrieval/image_retrieval.py
  └── ColPali             → 图片 → 视觉向量

❌ 无独立 OCR 模块
❌ 无独立 Vision 模块
❌ 无 MediaDocument 抽象
```

### 新架构 (集中)

```
multimodal/
├── schemas/media.py          ← 统一数据模型
│   ├── ImageContent          替代旧 Content(image, image_path, ...)
│   ├── OCRResult             新增 OCR 结果标准格式
│   └── MediaDocument          替代旧 sample 概念
│
├── interfaces/base_processor.py  ← Processor 抽象接口
│   └── BaseProcessor.process() / .validate()
│
├── processors/
│   ├── ImageProcessor        图片 → ImageContent (元数据提取)
│   ├── DocumentProcessor     PDF/图片 → MediaDocument (委托 rag/parser)
│   └── OCRProcessor          图片 → OCRResult (接口 + tesseract 回退)
│
└── vision/
    └── VisionProcessor       图片 → VisionResult (Provider 注入)
```

---

## 二、模块职责

| 模块 | 输入 | 输出 | 是否调用 LLM |
|------|------|------|:---:|
| **ImageProcessor** | 文件路径 / PIL Image | ImageContent | 否 |
| **DocumentProcessor** | PDF / 图片 / 目录 | MediaDocument | 否 |
| **OCRProcessor** | 文件路径 / PIL Image | OCRResult | 否 (引擎) |
| **VisionProcessor** | 文件路径 + question | VisionResult | 是 (Provider) |

---

## 三、新增文件清单（14 个文件）

```
multimodal/
├── __init__.py
├── schemas/
│   ├── __init__.py
│   └── media.py                      # ImageContent + OCRResult + MediaDocument
├── interfaces/
│   ├── __init__.py
│   └── base_processor.py             # BaseProcessor ABC
├── processors/
│   ├── __init__.py
│   ├── image_processor.py            # Image → ImageContent
│   ├── document_processor.py         # PDF/Image/Dir → MediaDocument
│   └── ocr_processor.py              # Image → OCRResult
└── vision/
    ├── __init__.py
    └── vision_processor.py           # Image → VisionResult (Provider 注入)

tests/unit/multimodal/
├── __init__.py
├── test_schemas.py                   # 15 tests
└── test_processors.py               # 21 tests

docs/
└── phase4_multimodal_report.md      # 本报告
```

---

## 四、修改文件清单

```
无 — 仅新增 multimodal/ 和 tests/unit/multimodal/
```

---

## 五、测试结果

```
Phase 4:    36/36  [OK]
  ├── test_schemas:     15/15  (ImageContent / OCRResult / MediaDocument)
  └── test_processors:  21/21  (Image / Document / OCR / Vision)

全量回归:  154/154  [OK]
  Phase 1:  30/30  (utils + config)
  Phase 2:  43/43  (models interfaces + providers)
  Phase 3:  45/45  (rag schemas + interfaces + providers)
  Phase 4:  36/36  (multimodal schemas + processors + vision)
```

---

## 六、未来 Agent 如何调用

```python
# Phase 5 中的 Agent 写法预览

from multimodal import ImageProcessor, DocumentProcessor, VisionProcessor
from models.providers.openai_provider import OpenAIProvider

# 1. 图片元数据提取
img_proc = ImageProcessor()
content = img_proc.process("/path/to/chart.png")

# 2. 文档处理
doc_proc = DocumentProcessor(output_dir="./tmp/docs")
doc = doc_proc.process("/path/to/report.pdf")

# 3. 视觉理解（注入 Provider）
vision = VisionProcessor(vision_provider=OpenAIProvider(config))
result = vision.process("/path/to/chart.png", question="What does this chart show?")

# 4. Agent 使用
class RetrievalAgent:
    def __init__(self, vision: VisionProcessor):
        self.vision = vision

    def analyze_image(self, path: str) -> str:
        result = self.vision.process(path, question="Extract key facts")
        return result.description
```

---

## 七、Phase 5 建议：Agents + Workflow 重构

```
Phase 5a: Agent 层重构
  1. Agent 不再创建 Model → 使用 ModelFactory/Provider
  2. Agent 不再直接操作 Dataset → 使用 Document/MediaDocument
  3. Agent 使用 BaseRetriever 接口
  4. 创建 agents/base_agent.py (新 ABC)
  5. 创建 agents/retrieval_agent.py, vision_agent.py, reasoning_agent.py

Phase 5b: Workflow 层
  1. 从 mdoc_agent.py 提取硬编码流程 → workflow/mdoc_workflow.py
  2. 工作流注册机制
  3. 支持配置化编排
```
