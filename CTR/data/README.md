## 数据预处理
- 支持 `criteo` 与 `avazu` 两个公开点击率数据集（需自行下载放入 `data/raw`）。
- 处理流程：缺失值填充 → 数值特征标准化 → 类别特征哈希编码 → train/val/test 分层划分。
- 输出：`*_dense.npz`、`*_sparse.npz`、`*_labels.npy`、`meta.json`。

运行示例：
```bash
python data/preprocess.py --dataset criteo --data-path ./data/raw --out ./data/processed --hash-dim 1000000
```
