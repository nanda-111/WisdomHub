# WisdomHub — 重构基线测试

> 基线版本: main 分支 commit dd44340
> 建立时间: 2026-07-15

---

## 目录结构

```
tests/baseline/
├── README.md          # 本文件
├── input/             # 基线测试输入数据（最小样例）
│   └── sample.json    # 1-2 条测试样本
└── output/            # 基线运行输出（重构后对比）
    ├── extract/       # extract.py 输出快照
    ├── retrieve/      # retrieve.py 输出快照
    ├── predict/       # predict.py 输出快照
    └── eval/          # eval.py 输出快照
```

---

## 基线运行方法

### 前提条件
1. 已安装所有依赖 (`bash install.sh`)
2. 已下载对应数据集到 `data/` 目录
3. 已配置 OpenAI API Key (`config/model/openai.yaml`)

### 运行基线

```bash
# 在项目根目录执行

# Step 1: 提取文档内容
python scripts/extract.py --config-name mmlb

# Step 2: 文本检索
python scripts/retrieve.py --config-name mmlb

# Step 3: 多Agent推理 (仅2条样本，用于验证)
python scripts/predict.py --config-name mmlb run-name=baseline_test dataset.truncate_len=2

# Step 4: 评估
python scripts/eval.py --config-name mmlb run-name=baseline_test

# Step 5: 保存基线输出
cp -r tmp/mmlb tests/baseline/output/extract/
cp data/mmlb/sample-with-retrieval-results.json tests/baseline/output/retrieve/
cp results/mmlb/baseline_test/ tests/baseline/output/predict/ -r
cp results/mmlb/baseline_test/results.txt tests/baseline/output/eval/
```

### 重构后验证

```bash
# 运行重构后的流程
python backend/main.py  # (未来用 FastAPI 替代)

# 对比输出
diff tests/baseline/output/predict/<time>.json results/mmlb/baseline_test/<time>.json
```

---

## 基线数据说明

| 字段 | 说明 |
|------|------|
| 数据集 | MMLB (Multi-Modal Long Document Benchmark) |
| 样本数 | 2 (截断测试) |
| 模型 | Qwen2VL + Llama3 + GPT-4o (eval) |
| 检索 | ColBERT v2 (文本) |
| top_k | 1 |
