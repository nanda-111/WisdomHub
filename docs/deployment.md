# WisdomHub — 部署文档

---

## 一、启动方式

### 开发模式

```bash
# 安装依赖
pip install fastapi uvicorn
# 其他依赖见 install.sh

# 启动 API 服务
python main.py

# 或使用 uvicorn
uvicorn main:app --host 0.0.0.0 --port 8000 --reload
```

### 生产模式

```bash
# 使用 gunicorn + uvicorn workers
gunicorn main:app -w 4 -k uvicorn.workers.UvicornWorker --bind 0.0.0.0:8000
```

---

## 二、环境变量

| 变量 | 默认值 | 说明 |
|------|--------|------|
| `WISDOMHUB_HOST` | `0.0.0.0` | API 监听地址 |
| `WISDOMHUB_PORT` | `8000` | API 端口 |
| `WISDOMHUB_LOG_LEVEL` | `INFO` | 日志级别 (DEBUG/INFO/WARNING/ERROR) |
| `WISDOMHUB_OPENAI_API_KEY` | `` | OpenAI API Key |
| `WISDOMHUB_OPENAI_MODEL` | `gpt-4o` | OpenAI 模型名 |
| `WISDOMHUB_CUDA_DEVICES` | `0` | CUDA 可见设备 |
| `WISDOMHUB_DATA_DIR` | `./data` | 数据目录 |
| `WISDOMHUB_RESULT_DIR` | `./results` | 结果目录 |
| `WISDOMHUB_RETRIEVAL_TYPE` | `text` | 检索类型 (text/image) |
| `WISDOMHUB_DEBUG` | `false` | 调试模式 |

---

## 三、API 接口

### 对话

```
POST /api/v1/chat
Content-Type: application/json

{
  "query": "What is the main topic of this document?",
  "context": ["Page 1 text...", "Page 2 text..."],
  "images": ["/path/to/page.png"],
  "session_id": "sess_abc123"
}

Response:
{
  "answer": "The main topic is...",
  "session_id": "sess_abc123",
  "request_id": "req_a1b2c3d4e5f6",
  "history": [...],
  "errors": []
}
```

### 文档上传

```
POST /api/v1/document/upload
Content-Type: multipart/form-data

file: document.pdf
doc_id: (optional)

Response:
{
  "doc_id": "doc_a1b2c3",
  "page_count": 10,
  "status": "parsed",
  "metadata": {...}
}
```

### 文档索引

```
POST /api/v1/document/index
Content-Type: multipart/form-data

file: document.pdf

Response:
{
  "doc_id": "doc_a1b2c3",
  "page_count": 10,
  "chunk_count": 10,
  "status": "indexed"
}
```

### 列出文档

```
GET /api/v1/document/list

Response:
{
  "documents": [...],
  "count": 3
}
```

### 创建任务

```
POST /api/v1/task

{
  "type": "document_analysis",
  "params": {"query": "..."},
  "session_id": "sess_123"
}

Response:
{
  "task_id": "task_a1b2c3d4e5f6g7h8",
  "type": "document_analysis",
  "status": "pending",
  "created_at": "2026-07-15T...",
  "progress": 0.0
}
```

### 查询任务

```
GET /api/v1/task/{task_id}

Response:
{
  "task_id": "task_a1b2c3...",
  "type": "document_analysis",
  "status": "success",
  "result": {"answer": "..."},
  "progress": 1.0
}
```

### 健康检查

```
GET /health
GET /api/v1/chat/health
GET /api/v1/document/health
GET /api/v1/task/health
```

### API 文档 (Swagger)

```
GET /docs
```

---

## 四、未来 Docker 部署

```dockerfile
# Dockerfile (示例)
FROM python:3.12-slim

WORKDIR /app
COPY requirements.txt .
RUN pip install -r requirements.txt

COPY . .
EXPOSE 8000

ENV WISDOMHUB_HOST=0.0.0.0
ENV WISDOMHUB_PORT=8000

CMD ["python", "main.py"]
```

```bash
# 构建 & 运行
docker build -t wisdomhub .
docker run -p 8000:8000 \
  -e WISDOMHUB_OPENAI_API_KEY=sk-xxx \
  -v ./data:/app/data \
  wisdomhub
```
