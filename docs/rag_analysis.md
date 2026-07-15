# WisdomHub — RAG 相关代码分析报告

> 生成时间: 2026-07-15
> 分析范围: retrieval/ + mydatasets/ 目录

---

## 一、当前 PDF 处理流程

### 入口: `scripts/extract.py`

```
extract.py
  └→ BaseDataset(config)
     └→ .extract_content(resolution=144)
        └→ 遍历 samples
           └→ ._extract_content(sample, resolution=144)
              └→ pymupdf.open(pdf)
                 └→ for page in pdf[:max_pages]:
                    ├→ page.get_pixmap(dpi=144) → im.save(png)  # 页面图像
                    └→ page.get_text("text") → write(txt)        # 页面文本
```

### 输出

```
tmp/<dataset>/
├── <doc_name>_0.png    # 第 1 页图像
├── <doc_name>_0.txt    # 第 1 页文本
├── <doc_name>_1.png
├── <doc_name>_1.txt
└── ...
```

### 数据结构 (Content dataclass)

```python
@dataclass
class Content:
    image: Image          # PIL 图片对象
    image_path: str       # PNG 文件路径
    txt: str              # 文本内容 (截断到 max_character_per_page)
```

### 问题

| 问题 | 位置 | 说明 |
|------|------|------|
| PDF 解析在 Dataset 类内 | `base_dataset.py:151-178` | Dataset 不应负责文档处理 |
| Content 耦合 image + text | `base_dataset.py:11-14` | 无 Document/Chunk 抽象 |
| 路径硬编码 | `base_dataset.py:20-22` | IM_FILE/TEXT_FILE 使用 lambda |
| 无分块 (chunking) | 全项目 | 整页作为一个 chunk |

---

## 二、当前图片处理流程

```
BaseDataset.load_processed_content(sample, disable_load_image=True/False)
  └→ 遍历所有页面 (max_page=1000)
     └→ 检查 IM_FILE/TEXT_FILE 是否存在
        └→ Content(image=Image.open(im_file), image_path=im_file, txt=txt)
```

图片仅作为检索和推理的输入载体：
- **检索阶段**: ColPali 将图片编码为视觉向量
- **推理阶段**: Qwen2VL 直接加载图片文件

### 问题

| 问题 | 位置 | 说明 |
|------|------|------|
| 图片加载在 Dataset 中 | `base_dataset.py:125-137` | Dataset 职责过重 |
| disable_load_image 参数 | 检索时 True/推理时 False | 控制逻辑不清晰 |

---

## 三、当前检索流程

### 文本检索 (ColBERT v2)

```
scripts/retrieve.py
  └→ importlib 动态加载 ColbertRetrieval
     └→ retrieval.text_retrieval.ColbertRetrieval(config)
        └→ .find_top_k(dataset: BaseDataset)
           └→ .prepare(dataset)
              └→ 遍历 samples
                 └→ dataset.load_processed_content(sample)
                 └→ RAG.index(collection=texts)   # ColBERT 索引
           └→ 遍历 samples
              └→ .find_sample_top_k(sample, top_k, page_id_key)
                 └→ RAG.search(query, k=top_k)
                 └→ 返回 top_k 页面索引 + 分数
           └→ dataset.dump_data(samples)
```

### 图像检索 (ColPali)

```
scripts/retrieve.py
  └→ importlib 动态加载 ColpaliRetrieval
     └→ retrieval.image_retrieval.ColpaliRetrieval(config)
        └→ .find_top_k(dataset: BaseDataset)
           └→ .prepare(dataset)
              └→ 遍历 samples → dataset.load_processed_content(disable_load_image=False)
              └→ 加载 PIL Images → DataLoader → ColPali 编码
              └→ pickle 保存 embeddings
           └→ 遍历 samples
              └→ .find_sample_top_k(sample, document_embed, top_k, page_id_key)
                 └→ process_queries → ColPali 编码 query
                 └→ CustomEvaluator.evaluate(query_embed, doc_embed)
                 └→ 返回 top_k 页面索引 + 分数
```

---

## 四、Dataset 与 Retrieval 耦合点

| 耦合点 | 位置 | 严重性 | 说明 |
|--------|------|--------|------|
| BaseRetrieval 类型注解 | `retrieval/base_retrieval.py:1,7-11` | 🟡 | `prepare(dataset: BaseDataset)` 签名 |
| ColbertRetrieval 直接调用 | `retrieval/text_retrieval.py:13-39` | 🔴 | `.prepare(dataset)` 内部调用 `dataset.load_data()` `dataset.load_processed_content()` `dataset.dump_data()` |
| ColpaliRetrieval 直接调用 | `retrieval/image_retrieval.py:23-58` | 🔴 | `.prepare(dataset)` 同样耦合 Dataset |
| 检索结果写入 dataset 对象 | 两处 | 🔴 | `sample[self.config.r_text_key]` `sample[self.config.r_image_key]` |
| content_list 数据格式 | 两处 | 🟡 | 依赖 Content(image, image_path, txt) 结构 |

---

## 五、检索结果数据流

```
检索前:
  sample.json = [{"doc_id": "xxx", "question": "...", ...}, ...]

检索后:
  sample-with-retrieval-results.json = [
    {
      "doc_id": "xxx",
      "question": "...",
      "text-top-10-question": [3, 7, 1, ...],          # 文本检索 → 页面索引
      "text-top-10-question_score": [0.95, 0.87, ...], # 分数
      "image-top-10-question": [2, 5, 3, ...],         # 图像检索 → 页面索引
      "image-top-10-question_score": [0.91, 0.85, ...],# 分数
      "text-index-path-question": "/path/to/index",    # ColBERT 索引路径
    }
  ]

推理时:
  BaseDataset.load_sample_retrieval_data(sample)
    └→ question, texts[], images[]  ← 根据 top_k 从 content_list 按索引提取
```

---

## 六、重构方案

### 目标架构

```
┌──────────────────────────────────────────────────────────────────┐
│                        RAG Pipeline (新)                         │
│                                                                  │
│  PDF Files                                                       │
│    ↓                                                             │
│  PDFParser → Document {id, content, metadata, images}           │
│    ↓                                                             │
│  Splitter → List[Chunk] {id, doc_id, text, metadata, embedding} │
│    ↓                                                             │
│  Embedder → Chunk.embedding = vector                             │
│    ↓                                                             │
│  VectorStore → store(embeddings)                                  │
│    ↓                                                             │
│  BaseRetriever → search(query, top_k) → List[SearchResult]      │
│    │                                                             │
│    ├── ColBERTProvider (适配旧 ColbertRetrieval)                 │
│    └── ColPaliProvider (适配旧 ColpaliRetrieval)                 │
│    ↓                                                             │
│  Reranker → 重排序结果                                            │
└──────────────────────────────────────────────────────────────────┘

旧代码 (保留不动):
  retrieval/  ← ColbertProvider/ColpaliProvider 内部调用
  mydatasets/ ← 旧 scripts/ 继续使用
```

### 文件映射

| 旧位置 | 旧职责 | 新位置 | 新职责 |
|--------|--------|--------|--------|
| `mydatasets/base_dataset.py:156-178` | PDF 提取 | `rag/parser/pdf_parser.py` | PDF→Document |
| `mydatasets/base_dataset.py:140-142` | 图片加载 | `rag/parser/image_parser.py` | Image→Document |
| 无 | 文档分块 | `rag/splitter/document_splitter.py` | Document→Chunk |
| `retrieval/text_retrieval.py` | ColBERT 检索 | `rag/providers/colbert_provider.py` | 适配器 |
| `retrieval/image_retrieval.py` | ColPali 检索 | `rag/providers/colpali_provider.py` | 适配器 |
| `retrieval/base_retrieval.py` | 接口定义 | `rag/interfaces/base_retriever.py` | 新接口 |

### 解耦关键

旧: `Retriever.prepare(dataset: BaseDataset)` → 直接操作 Dataset
新: `Retriever.add_documents(documents: List[Document])` → 纯数据驱动
