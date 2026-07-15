# WisdomHub — models/ 旧代码分析报告

> 生成时间: 2026-07-15
> 分析范围: models/ 目录全部 4 个文件

---

## 一、文件清单与分析

### 1. `models/base_model.py`

| 项目 | 详情 |
|------|------|
| **类名** | `BaseModel` |
| **作用** | 提供模型基类 + 消息构建逻辑 |
| **关键方法** | `predict(question, texts, images, history)` — 抽象方法 |
|  | `process_message(question, texts, images, history)` — 构建消息列表 |
|  | `clean_up()` — `torch.cuda.empty_cache()` |
|  | `is_valid_history(history)` — 历史校验 |
| **输入** | question:str, texts:list[str]|None, images:list[str]|None, history:list|None |
| **输出** | (response:str, messages:list) 元组 |
| **被谁调用** | Agent.predict() → model.predict() |
| **是否含业务逻辑** | ⚠️ `process_message` 中包含 messages 构建规则（业务相关） |
| **问题** | 1. 接口未区分 text-only / image / embedding 三种调用模式 |
|  | 2. `clean_up()` 直接耦合 torch，不是所有模型都需要 |
|  | 3. `process_message` 的消息格式是 OpenAI 风格（role/content），但被所有模型继承 |

### 2. `models/openai.py`

| 项目 | 详情 |
|------|------|
| **类名** | `MyOpenAI` |
| **作用** | OpenAI GPT-4o 调用（含 Vision） |
| **关键方法** | `predict(question, texts, images, history)` → 调用 OpenAI API |
|  | `create_text_message(texts, question)` — 构建文本消息 |
|  | `create_image_message(images, question)` — 构建图片消息（base64 编码） |
|  | `create_ask_message(question)` — 纯文本提问 |
|  | `create_ans_message(ans)` — 助手回复 |
|  | `is_valid_history(history)` — 校验历史消息格式 |
| **独立函数** | `encode_image(image_path)` — base64 编码图片 ⚠️ 业务无关函数放在模型文件中 |
| **输入** | question, texts, images, history（同 BaseModel） |
| **输出** | (response:str, messages:list) |
| **被谁调用** | Agent.eval() → MyOpenAI.predict()（用于评估） |
| **是否含业务逻辑** | ⚠️ 消息构建方法属于消息层，不应在模型文件中 |
| **问题** | 1. `encode_image` 是工具函数，不应在此 |
|  | 2. 类名 `MyOpenAI` 不规范 |
|  | 3. API Key 硬编码在 config 中通过属性访问 `self.config.api_key` |

### 3. `models/llama.py`

| 项目 | 详情 |
|------|------|
| **类名** | `Llama3` |
| **作用** | Meta Llama 3.1 8B 文本生成（transformers pipeline） |
| **关键方法** | `predict(question, texts, images, history)` — 文本生成 |
|  | `create_text_message(texts, question)` — 构建纯文本 prompt |
|  | `create_ask_message(question)` / `create_ans_message(ans)` |
|  | `is_valid_history(history)` — str 类型校验 |
| **输入** | question, texts, images(=None), history |
| **输出** | (response:str, messages:list) |
| **被谁调用** | MDocAgent → text_agent → Llama3.predict() |
| **是否含业务逻辑** | ✅ 纯模型调用，结构相对干净 |
| **问题** | 1. `device=1` 硬编码 |
|  | 2. 不支持图像（但接口签名包含 images 参数） |
|  | 3. pipeline 初始化在 `__init__` 中，加载慢 |

### 4. `models/qwen.py`

| 项目 | 详情 |
|------|------|
| **类名** | `Qwen2VL` + `Qwen2_5VL`（继承 Qwen2VL） |
| **作用** | Qwen2-VL / Qwen2.5-VL 多模态模型（transformers + qwen_vl_utils） |
| **关键方法** | `predict(question, texts, images, history)` — 视觉语言推理 |
|  | `create_text_message(texts, question)` — 文本消息 |
|  | `create_image_message(images, question)` — 图片消息（路径引用） |
|  | `create_ask_message(question)` / `create_ans_message(ans)` |
|  | `is_valid_history(history)` — 校验 |
| **输入** | question, texts, images, history |
| **输出** | (response:str, messages:list) |
| **被谁调用** | MDocAgent → general_agent/image_agent/sum_agent → Qwen2VL.predict() |
| **是否含业务逻辑** | ✅ 纯模型调用 |
| **问题** | 1. `device_map="balanced_low_0"` 硬编码 |
|  | 2. Qwen2_5VL 的 `__init__` 不调用 super().__init__，重复设置属性 |
|  | 3. `max_pixels` 被注释掉，可能影响图像分辨率 |

---

## 二、当前模型调用链

```
Agent.predict(question, texts, images)
  │
  └─ model.predict(question, texts, images, messages)
       │
       ├─ process_message(question, texts, images, history)
       │    ├─ create_text_message(texts, question)    [每个子类实现]
       │    ├─ create_image_message(images, question)   [每个子类实现]
       │    └─ create_ask_message(question)             [每个子类实现]
       │
       └─ 实际推理调用
            ├─ MyOpenAI: client.chat.completions.create()
            ├─ Llama3:   pipeline(messages)
            └─ Qwen2VL:  model.generate(**inputs)
```

**核心问题**: `process_message` 是业务逻辑（决定 text/image/question 如何组合为 messages），不应在模型层。

---

## 三、问题汇总

| 问题 | 严重性 | 位置 | 说明 |
|------|--------|------|------|
| 接口不统一 | 🔴 高 | 所有模型 | predict() 同时处理 text-only / vision / embedding 三种场景 |
| 消息构建在模型层 | 🟡 中 | base_model.py:16-31 | process_message 是消息层逻辑 |
| encode_image 位置不对 | 🟡 中 | openai.py:5-7 | 工具函数散落在模型文件 |
| 硬编码参数 | 🟡 中 | llama.py:21, qwen.py:11 | device=1, device_map="balanced_low_0" |
| 类名不规范 | 🟢 低 | openai.py:9 | MyOpenAI → OpenAIProvider |
| Qwen2_5VL 继承问题 | 🟡 中 | qwen.py:96-114 | 不调用 super().__init__，重复代码 |
| 返回值不统一 | 🟡 中 | 所有模型 | 都是 (response, messages) 元组，但 messages 格式因模型而异 |

---

## 四、重构目标

```
旧架构:                              新架构:
──────                              ──────

models/                             models/
├── base_model.py (混合接口)        ├── base_model.py           (保留，兼容旧代码)
├── openai.py    (混合逻辑)         ├── openai.py               (保留)
├── llama.py     (混合逻辑)         ├── llama.py                (保留)
└── qwen.py      (混合逻辑)         └── qwen.py                 (保留)
                                    
                                    models/interfaces/          ← 新增
                                    ├── base_model.py           (ABC 抽象接口)
                                    └── model_response.py       (统一响应格式)
                                    
                                    models/providers/           ← 新增
                                    ├── openai_provider.py      (适配 MyOpenAI)
                                    ├── qwen_provider.py        (适配 Qwen2VL)
                                    └── llama_provider.py       (适配 Llama3)
```

**Provider 不重写逻辑** — 仅封装旧类调用，统一接口。
