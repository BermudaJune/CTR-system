# -*- coding: utf-8 -*-
# 模块作用：训练 DeepFM 或 DIN 模型，支持批量加载预处理数据，输出最佳权重与验证指标。
# 输入：处理后的 dense/sparse 数据路径、模型名称、训练超参；输出：模型 checkpoint 与日志。
# 核心原理：DataLoader + EmbeddingBag 处理变长稀疏；BCE 损失；AUC/LogLoss 评估；保存最优验证表现。

import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score, log_loss
from torch.utils.data import DataLoader

from models.dataset import CTRDataset, collate_fn
from ranking.deepfm import DeepFM
from ranking.din import DIN
from utils.logger import log_metrics


def load_meta(meta_path: str):
    with open(meta_path, "r", encoding="utf-8") as f:
        meta = json.load(f)
    return meta


def build_dataloaders(data_dir: str, batch_size: int, num_workers: int, max_seq_len: int):
    def make_split(name):
        return CTRDataset(
            dense_path=os.path.join(data_dir, f"{name}_dense.npz"),
            sparse_path=os.path.join(data_dir, f"{name}_sparse.npz"),
            label_path=os.path.join(data_dir, f"{name}_labels.npy"),
            max_seq_len=max_seq_len,
        )

    train_ds = make_split("train")
    val_ds = make_split("val")
    test_ds = make_split("test")

    loader_args = dict(batch_size=batch_size, num_workers=num_workers, collate_fn=collate_fn, shuffle=True, pin_memory=True)
    train_loader = DataLoader(train_ds, **loader_args)
    loader_args["shuffle"] = False
    val_loader = DataLoader(val_ds, **loader_args)
    test_loader = DataLoader(test_ds, **loader_args)
    return train_loader, val_loader, test_loader


def evaluate(model, loader, device, model_name: str):
    model.eval()
    preds, labels = [], []
    with torch.no_grad():
        for batch in loader:
            dense = batch["dense"].to(device)
            sparse_idx = batch["sparse_indices"].to(device)
            offsets = batch["offsets"].to(device)
            sparse_weights = batch["sparse_weights"]
            sparse_weights = sparse_weights.to(device) if sparse_weights is not None and sparse_weights.numel() > 0 else None

            if model_name == "deepfm":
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
            labels.append(batch["labels"].numpy())

    preds = np.concatenate(preds)
    labels = np.concatenate(labels)
    auc = roc_auc_score(labels, preds) if len(np.unique(labels)) > 1 else float("nan")
    try:
        ll = log_loss(labels, preds, eps=1e-7)
    except TypeError:
        ll = log_loss(labels, preds)
    return auc, ll


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=["deepfm", "din"], default="deepfm")
    parser.add_argument("--data", default="./data/processed")
    parser.add_argument("--meta", default="./data/processed/meta.json")
    parser.add_argument("--exp", default="logs/run1")
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-5)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--embed-dim", type=int, default=16)
    parser.add_argument("--max-seq-len", type=int, default=50)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    meta = load_meta(args.meta)
    num_dense = len(meta.get("scaler_mean", []))
    hash_dim = meta["hash_dim"]

    train_loader, val_loader, test_loader = build_dataloaders(args.data, args.batch_size, args.num_workers, args.max_seq_len)

    if args.model == "deepfm":
        model = DeepFM(hash_dim=hash_dim, num_dense=num_dense, embed_dim=args.embed_dim)
    else:
        model = DIN(hash_dim=hash_dim, num_dense=num_dense, embed_dim=args.embed_dim)
    model.to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    criterion = nn.BCELoss()

    best_auc = -1
    exp_dir = Path(args.exp)
    exp_dir.mkdir(parents=True, exist_ok=True)
    best_path = exp_dir / "best.pt"

    for epoch in range(1, args.epochs + 1):
        model.train()
        for batch in train_loader:
            dense = batch["dense"].to(device)
            sparse_idx = batch["sparse_indices"].to(device)
            offsets = batch["offsets"].to(device)
            sparse_weights = batch["sparse_weights"]
            sparse_weights = sparse_weights.to(device) if sparse_weights is not None and sparse_weights.numel() > 0 else None
            labels = batch["labels"].to(device)

            if args.model == "deepfm":
                preds = model(dense, sparse_idx, offsets, sparse_weights)
            else:
                preds = model(
                    dense,
                    sparse_idx,
                    offsets,
                    batch["hist_seq"].to(device),
                    batch["hist_mask"].to(device),
                    sparse_weights,
                    batch["hist_weights"].to(device) if batch["hist_weights"] is not None else None,
                )

            loss = criterion(preds, labels)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        val_auc, val_ll = evaluate(model, val_loader, device, args.model)
        log_metrics({"stage": "train", "epoch": epoch, "model": args.model, "val_auc": val_auc, "val_logloss": val_ll})

        if val_auc > best_auc:
            best_auc = val_auc
            torch.save({"model_state": model.state_dict(), "meta": meta}, best_path)

    test_auc, test_ll = evaluate(model, test_loader, device, args.model)
    log_metrics({"stage": "test", "model": args.model, "auc": test_auc, "logloss": test_ll, "checkpoint": str(best_path)})


if __name__ == "__main__":
    main()
