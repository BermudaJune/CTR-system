## API 服务
- FastAPI 端点：`POST /recommend` 接收用户特征、查询和候选广告，返回按融合分数排序的广告列表。
- 依赖：已训练的 `logs/deepfm/best.pt`、`logs/din/best.pt` 以及 Faiss 索引。
- 环境变量：
  - `META_PATH`：meta.json 路径
  - `RETRIEVAL_INDEX`：Faiss 索引文件
  - `DEEPFM_CKPT` / `DIN_CKPT`：模型权重
  - `FUSION_ALPHA`：融合权重

运行：
```bash
uvicorn api.main:app --reload --port 8000
```
