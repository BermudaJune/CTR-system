## 公共模块
- `dataset.py`：封装 CTRDataset 与 `collate_fn`，加载稠密/稀疏特征。
- `layers.py`：FM 交叉、DIN 注意力、Dice 激活等基础层。

这些工具被 `ranking/` 下的模型与训练脚本复用，避免重复代码。
