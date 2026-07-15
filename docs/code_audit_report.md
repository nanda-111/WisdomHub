# WisdomHub — Code Audit Report

> 时间: 2026-07-15
> 分析: 177 Python files, 15,909 lines

---

## 一、发现摘要

| 类别 | 数量 | 严重性 |
|------|------|--------|
| 重复数据库层 | 1 对 | 🔴 高 |
| 重复仓库实现 | 2 对 | 🔴 高 |
| 环境变量散落 | 3+ 处 | 🟡 中 |
| JWT 默认密钥不一致 | 4 处 | 🟡 中 |
| print() 散落 | 15+ 处 | 🟡 中 |
| 重复 JSON 解析 | 4 处 | 🟡 中 |
| 消融代码重复 | 3 个类 | 🟡 中 |
| 注释过多 self-test | 1 文件 | 🟢 低 |

---

## 二、逐文件审计

### [删除] database/session.py (72 lines)
- 功能: SQLAlchemy session 管理
- 原因: 与 database/models.py 完全重复。models.py 已包含完整的 engine/SessionLocal/init_db。
- 影响: database/__init__.py 已从 models.py 导入
- **操作: 删除，保留 models.py**

### [删除] storage/repositories/task_repo.py
- 功能: SQLite 原生 TaskRepository
- 原因: database/repositories/task_repo.py 已包含 SQLAlchemy + raw SQLite fallback
- **操作: 删除**

### [删除] storage/repositories/document_repo.py
- 功能: SQLite 原生 DocumentRepository
- 原因: database/repositories/document_repo.py 已包含完整实现
- **操作: 删除**

### [保留作为fallback] storage/database.py
- 功能: 最底层的 SQLite 连接管理器
- 原因: database/repositories 在 SQLAlchemy 不可用时的 fallback
- **操作: 保留（以兼容导入形式存在）**

### [保留作为fallback] storage/models.py
- 功能: TaskRecord/DocumentRecord dataclass + from_row()
- 原因: database/repositories 使用这些 Record 类
- **操作: 保留**

---

## 三、配置文件审计

### [合并] config/settings.py + config/security.py
- settings.py (467 lines): Phase 1 创建的完整配置，包含自行测试
- security.py (40 lines): Phase 9.1 创建的 security/database/llm 配置
- 重复: DATABASE_URL / JWT_SECRET / OPENAI_API_KEY 在两个文件都读取
- **操作: 整合到 security.py 继承 settings.py 的 Settings**

### [优化] config/settings.py
- 删除 `if __name__ == "__main__"` 自测试块 (60+ lines)
- 删除 Module-level docstring 中的 print() 示例

---

## 四、环境变量统一

| 变量 | 当前位置 | 数量 | 不同默认值 |
|------|---------|------|-----------|
| DATABASE_URL | models.py:31, session.py:25, security.py:20 | 3 | 2 个不同的默认路径 |
| JWT_SECRET | access.py:15, refresh.py:15, jwt_handler.py:27, security.py:11 | 4 | 2 个不同默认值 |
| OPENAI_API_KEY | security.py:29, settings.py | 2 | 1 个默认值 |

**操作: 统一到 config/security.py 单一来源**

---

## 五、print() 散落

| 文件 | print() 数量 | 说明 |
|------|------------|------|
| config/settings.py | 11 | self-test, 可删除 |
| agents/mdoc_agent.py | 5 | 已注释的 debug 输出 |
| agents/multi_agent_system.py | 3 | 日志 + OOM 错误 |
| mydatasets/base_dataset.py | 3 | 路径信息 |
| models/providers/qwen_provider.py | 0 | clean |

**操作: 替换为 logger.info/warning/error**

---

## 六、重复 JSON 解析 (Agent audit 发现)

`mdoc_agent.py` + `ablations.py` 中 3 处重复:
```python
start = text.find('{')
end = text.rfind('}') + 1
parsed = json.loads(text[start:end])
```

**已有解决方案: utils/json_utils.py 的 extract_json_content()**

---

## 七、执行计划

### 第1步: 删除冗余文件
- database/session.py → DELETE
- storage/repositories/task_repo.py → DELETE
- storage/repositories/document_repo.py → DELETE

### 第2步: 统一配置
- config/security.py → 作为单一配置源
- 删除 config/settings.py 自测试块

### 第3步: 替换 print() → logger
- mydatasets/base_dataset.py
- agents/multi_agent_system.py
- agents/mdoc_agent.py

### 第4步: 代码清理
- 删除无意义注释
- 统一 JWT 默认密钥
- 删除未使用的 import

### 第5步: 验证
- 运行全量测试
