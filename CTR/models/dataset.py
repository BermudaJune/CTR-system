# -*- coding: utf-8 -*-
# 模块作用：加载预处理后的稠密/稀疏特征，封装 CTR 训练所需的 Dataset 与 collate 函数。
# 输入：dense/sparse/label 路径，输出：PyTorch DataLoader 可直接喂给 DeepFM、DIN。
# 核心原理：稀疏特征使用 CSR 行索引取非零项，collate 时用 EmbeddingBag 的 offsets 组织变长输入。

from typing import List, Dict, Any

import numpy as np
import torch
from scipy import sparse
from torch.utils.data import Dataset


class CTRDataset(Dataset):
    def __init__(self, dense_path: str, sparse_path: str, label_path: str, max_seq_len: int = 50):
        self.dense = np.load(dense_path)["arr_0"]
        self.sparse = sparse.load_npz(sparse_path).tocsr()
        self.labels = np.load(label_path)
        self.max_seq_len = max_seq_len

    def __len__(self):
        return self.dense.shape[0]

    def __getitem__(self, idx):
        dense = self.dense[idx].astype(np.float32)
        row = self.sparse.getrow(idx)
        # +1 预留 0 作为 padding id，方便 DIN 序列掩码
        indices = (row.indices + 1).astype(np.int64)
        values = row.data.astype(np.float32)

        # 简单构造行为序列：截断若干非零特征位置，真实业务可替换为用户点击序列
        hist_indices = indices[: self.max_seq_len]
        hist_weights = values[: self.max_seq_len]

        label = np.float32(self.labels[idx])
        return dense, indices, values, hist_indices, hist_weights, label


def collate_fn(batch: List[Any]) -> Dict[str, torch.Tensor]:
    dense_list, idx_list, val_list, hist_idx_list, hist_val_list, labels = zip(*batch)

    dense = torch.tensor(np.stack(dense_list), dtype=torch.float32)
    labels = torch.tensor(labels, dtype=torch.float32)

    # 稀疏特征拼接为 EmbeddingBag 输入
    flat_indices = torch.tensor(np.concatenate(idx_list) if len(idx_list[0]) else np.array([], dtype=np.int64), dtype=torch.int64)
    flat_values = torch.tensor(np.concatenate(val_list) if len(val_list[0]) else np.array([], dtype=np.float32), dtype=torch.float32)
    offsets = torch.tensor(np.cumsum([0] + [len(i) for i in idx_list[:-1]]), dtype=torch.int64)

    # 行为序列 padding，保留 mask
    max_hist_len = max(len(h) for h in hist_idx_list)
    padded_hist = np.zeros((len(hist_idx_list), max_hist_len), dtype=np.int64)
    padded_weights = np.zeros((len(hist_val_list), max_hist_len), dtype=np.float32)
    hist_mask = np.zeros((len(hist_idx_list), max_hist_len), dtype=np.float32)
    for i, (h_idx, h_val) in enumerate(zip(hist_idx_list, hist_val_list)):
        if len(h_idx) == 0:
            continue
        length = min(len(h_idx), max_hist_len)
        padded_hist[i, :length] = h_idx[:length]
        padded_weights[i, :length] = h_val[:length]
        hist_mask[i, :length] = 1.0

    return {
        "dense": dense,
        "sparse_indices": flat_indices,
        "sparse_weights": flat_values if len(flat_values) else None,
        "offsets": offsets,
        "hist_seq": torch.tensor(padded_hist, dtype=torch.int64),
        "hist_weights": torch.tensor(padded_weights, dtype=torch.float32) if padded_weights.size else None,
        "hist_mask": torch.tensor(hist_mask, dtype=torch.float32),
        "labels": labels,
    }
