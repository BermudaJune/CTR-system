# -*- coding: utf-8 -*-
# 模块作用：对 DeepFM 与 DIN 模型进行单独及加权融合评估，计算 AUC/LogLoss。
# 输入：各自的 checkpoint 路径、融合权重 α、测试集数据路径。
# 输出：融合后的指标与日志记录，辅助对比方案效果。
# 核心原理：分别推理得到概率，再用 α*p_din + (1-α)*p_deepfm 组合，复用 sklearn 指标。

import argparse
import json
import os

import numpy as np
import torch
from sklearn.metrics import roc_auc_score, log_loss
from torch.utils.data import DataLoader

from models.dataset import CTRDataset, collate_fn
from ranking.deepfm import DeepFM
from ranking.din import DIN
from utils.logger import log_metrics


def load_meta(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def predict(model, loader, device, mode):
    model.eval()
    preds = []
    with torch.no_grad():
        for batch in loader:
            dense = batch["dense"].to(device)
            sparse_idx = batch["sparse_indices"].to(device)
            offsets = batch["offsets"].to(device)
            sparse_weights = batch["sparse_weights"]
            sparse_weights = sparse_weights.to(device) if sparse_weights is not None and sparse_weights.numel() > 0 else None
            if mode == "deepfm":
                prob = model(dense, sparse_idx, offsets, sparse_weights)
            else:
                prob = model(
                    dense,
                    sparse_idx,
                    offsets,
                    batch["hist_seq"].to(device),
                    batch["hist_mask"].to(device),
                    sparse_weights,
                    batch["hist_weights"].to(device) if batch["hist_weights"] is not None else None,
                )
            preds.append(prob.cpu().numpy())
    return np.concatenate(preds)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="./data/processed")
    parser.add_argument("--meta", default="./data/processed/meta.json")
    parser.add_argument("--deepfm", required=True, help="DeepFM ckpt path")
    parser.add_argument("--din", required=True, help="DIN ckpt path")
    parser.add_argument("--alpha", type=float, default=0.5, help="weight for DIN in fusion")
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument("--num-workers", type=int, default=4)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    meta = load_meta(args.meta)
    num_dense = len(meta.get("scaler_mean", []))
    hash_dim = meta["hash_dim"]

    test_ds = CTRDataset(
        dense_path=os.path.join(args.data, "test_dense.npz"),
        sparse_path=os.path.join(args.data, "test_sparse.npz"),
        label_path=os.path.join(args.data, "test_labels.npy"),
        max_seq_len=50,
    )
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, num_workers=args.num_workers, collate_fn=collate_fn, shuffle=False)

    deepfm_state = torch.load(args.deepfm, map_location=device)
    din_state = torch.load(args.din, map_location=device)

    deepfm = DeepFM(hash_dim, num_dense)
    deepfm.load_state_dict(deepfm_state["model_state"])
    deepfm.to(device)

    din = DIN(hash_dim, num_dense)
    din.load_state_dict(din_state["model_state"])
    din.to(device)

    labels = test_ds.labels
    preds_deepfm = predict(deepfm, test_loader, device, "deepfm")
    preds_din = predict(din, test_loader, device, "din")

    fusion = args.alpha * preds_din + (1 - args.alpha) * preds_deepfm

    def metrics(name, pred):
        auc = roc_auc_score(labels, pred) if len(np.unique(labels)) > 1 else float("nan")
        try:
            ll = log_loss(labels, pred, eps=1e-7)
        except TypeError:
            ll = log_loss(labels, pred)
        log_metrics({"stage": "eval", "model": name, "auc": auc, "logloss": ll, "alpha": args.alpha})

    metrics("deepfm", preds_deepfm)
    metrics("din", preds_din)
    metrics("fusion", fusion)


if __name__ == "__main__":
    main()
