# 智能广告点击率预估与检索增强推荐系统

实习准备用的端到端项目骨架，覆盖数据预处理、语义召回、CTR 排序（DeepFM / DIN）、LoRA 微调、融合评估、FastAPI 服务与 Docker 部署。可直接在公开数据集（Criteo/Avazu）上跑通 baseline，并留出实验记录接口方便量化结果。

## 快速开始
- 安装：`pip install -r requirements.txt`
- 预处理：`python data/preprocess.py --dataset criteo --data-path ./data/raw --out ./data/processed`
- 构建检索索引：`python retrieval/index_builder.py --data ./data/processed/items.csv --index ./data/faiss_index`
- 训练排序模型：`python ranking/train.py --model deepfm --data ./data/processed --exp logs/deepfm`
- LoRA 微调 DIN：`python ranking/lora_finetune.py --checkpoint ./logs/din/best.pt --exp logs/din_lora`
- 评估融合：`python ranking/eval.py --deepfm ./logs/deepfm/best.pt --din ./logs/din/best.pt --alpha 0.5`
- 启动服务：`uvicorn api.main:app --reload`
- Docker：`docker build -f docker/Dockerfile -t ctr-retrieval:latest .`

## 目录
- `data/`：预处理脚本与数据说明。
- `retrieval/`：Sentence-BERT 向量化与 Faiss IVF-PQ 检索。
- `ranking/`：DeepFM、DIN、训练/评估/LoRA 微调脚本。
- `models/`：通用层、特征处理模块。
- `api/`：FastAPI 接口，串联召回 + 排序 + 融合。
- `docker/`：Dockerfile 与启动脚本。
- `config/`：示例配置。
- `logs/`：训练/实验日志输出位置。

## 依赖
- Python 3.10+
- PyTorch 2.x，Faiss (GPU/CPU 任选)，sentence-transformers，sklearn，pydantic，fastapi，uvicorn，peft

## 实验记录
`utils/logger.py` 提供结构化记录函数，默认写入 `logs/metrics.csv`，字段包含时间、模型、召回策略、LoRA 参数、AUC、LogLoss、备注。

## 后续可扩展
- 替换更强的语义模型（e5 / bge）或多路召回。
- 加入特征交叉搜索（AutoInt、DCN）、序列建模（Transformer4Rec）。
- 上线 A/B：在 API 层加入实验开关与实时日志。
