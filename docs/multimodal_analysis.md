# WisdomHub — 多模态逻辑分析报告

> 时间: 2026-07-15
> 范围: mydatasets/ + models/ + retrieval/ 中的多模态相关代码

---

## 一、图片加载逻辑分布

### 1.1 BaseDataset.load_image() → `mydatasets/base_dataset.py:140-142`

```python
def load_image(self, file):
    pil_im = Image.open(file)
    return pil_im
```

- 简单 PIL 加载，无缓存/预处理
- 被 `load_processed_content` 调用

### 1.2 BaseDataset.load_processed_content() → `mydatasets/base_dataset.py:125-137`

```python
def load_processed_content(self, sample, disable_load_image=True):
    for page_idx in range(max_page):
        im_file = IM_FILE(doc_name, page_idx)
        text_file = TEXT_FILE(doc_name, page_idx)
        img = load_image(im_file) if not disable_load_image else None
        txt = load_txt(text_file)
        content_list.append(Content(image=img, image_path=im_file, txt=txt))
```

- 问题: `Content` 同时包含 image + text，多模态理解逻辑与数据加载耦合
- `disable_load_image` 参数: 检索时 True（不需要 PIL 对象），推理时 False

### 1.3 models/openai.py: encode_image() → `models/openai.py:5-7`

```python
def encode_image(image_path):
    with open(image_path, "rb") as image_file:
        return base64.b64encode(image_file.read()).decode("utf-8")
```

- 独立工具函数，但位置不对（已在 Phase 1 由 utils/image_utils 封装）

### 1.4 models/qwen.py: create_image_message() → `models/qwen.py:38-47`

```python
def create_image_message(self, images, question):
    for image_path in images:
        content.append({"type": "image", "image": image_path})
```

- 图片作为消息的一部分传给 Qwen2VL

---

## 二、PDF 处理逻辑分布

### 2.1 BaseDataset._extract_content() → `mydatasets/base_dataset.py:156-178`

```python
with pymupdf.open(pdf) as pdf:
    for page in pdf[:max_pages]:
        im = page.get_pixmap(dpi=resolution)  # 渲染为 PNG
        im.save(im_file)
        text = page.get_text("text")           # 提取纯文本
```

- PDF → PNG (每页) + TXT (每页)
- 分辨率: 144 DPI
- 已在 Phase 3 由 rag/parser/pdf_parser.py 封装

### 2.2 BaseDataset.load_processed_content() → `mydatasets/base_dataset.py:125-137`

- 从已提取的文件重建 Content 列表
- 遍历所有页面直到文件不存在

---

## 三、OCR 逻辑

### 当前状态: 不存在独立 OCR 模块

OCR 由 LLM 隐式完成:
- General Agent 的 system_prompt 中包含 OCR 指令: `"Extract Text from Both Sources: If the image contains text, extract it using OCR"`
- 实际 OCR 由 Qwen2VL/GPT-4o 的多模态能力承担
- 没有独立的 OCR Processor

---

## 四、视觉理解逻辑

### 4.1 Vision Model 调用

| 位置 | 模型 | 调用方式 |
|------|------|----------|
| `models/openai.py:51-61` | GPT-4o | `client.chat.completions.create()` — 图片作为 base64 data URL |
| `models/qwen.py:49-75` | Qwen2VL | `model.generate()` — 图片作为文件路径 |
| `models/qwen.py:96-114` | Qwen2.5VL | 同 Qwen2VL |

### 4.2 图像检索嵌入

| 位置 | 模型 | 调用方式 |
|------|------|----------|
| `retrieval/image_retrieval.py:15-58` | ColPali | `ColPali + AutoProcessor` — 将页面图片编码为视觉向量 |

---

## 五、Image Embedding 逻辑

仅在 `retrieval/image_retrieval.py` 中存在:
- ColPali 模型: `vidore/colpaligemma-3b-mix-448-base`
- 输入: PIL Image 列表
- 输出: 多向量 embedding (Multi-Vector)
- 存储: pickle 文件

---

## 六、问题汇总

| 问题 | 位置 | 说明 |
|------|------|------|
| 无 OCR 模块 | 全项目 | OCR 由 LLM 隐式完成，无独立处理器 |
| 无 Vision 抽象 | 全项目 | Vision 逻辑直接嵌入模型调用 |
| Content dataclass 职责混乱 | `mydatasets/base_dataset.py:11-14` | image + text 耦合，无 Format / Metadata 抽象 |
| 图片预处理缺失 | 全项目 | 无 resize/crop/normalize 等预处理 |
| disable_load_image 控制逻辑 | `base_dataset.py:125` | 通过布尔参数控制加载行为，不优雅 |

---

## 七、重构目标

```
旧状态 (分散):                        新状态 (集中):

mydatasets/                           multimodal/
  Content (image+text)                  schemas/
  load_image()                            ImageContent, OCRResult, MediaDocument
  load_processed_content()
                                       interfaces/
models/                                  BaseProcessor (process/validate)
  encode_image()
  create_image_message()               processors/
                                         ImageProcessor (元数据提取)
retrieval/                               OCRProcessor (接口定义)
  ColPali (image embedding)              DocumentProcessor (PDF→MediaDocument)

                                       vision/
                                         VisionProcessor (接口定义)
```

每个 Processor:
- 输入明确 (文件路径/Image)
- 输出明确 (ImageContent/OCRResult/VisionResult)
- 不调用 LLM (VisionProcessor 接口除外)
- 不操作数据库
- 不管理配置
