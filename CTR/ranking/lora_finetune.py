# -*- coding: utf-8 -*-
# 模块作用：在 DIN 模型最后两层线性层上添加 LoRA 适配，并在小样本上微调。
# 输入：预训练 DIN checkpoint、LoRA 超参（rank/alpha/dropout）、训练数据。
# 输出：LoRA adapter 权重文件，可与原模型组合加载。
# 核心原理：使用 PEFT 将低秩矩阵注入目标线性层，仅更新少量参数以高效适配新域。

import argparse
import json
import os
from pathlib import Path

import torch
import torch.nn as nn
from peft import LoraConfig, get_peft_model
from torch.utils.data import DataLoader
from sklearn.metrics import roc_auc_score, log_loss

from models.dataset import CTRDataset, collate_fn
from ranking.din import DIN
from utils.logger import log_metrics


def load_meta(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def find_last_linear_names(model: nn.Module, k: int = 2):
    names = [name for name, module in model.named_modules() if isinstance(module, nn.Linear) and name.startswith("dnn")]
    return names[-k:]


def evaluate(model, loader, device):
    model.eval()
    preds, labels = [], []
    with torch.no_grad():
        for batch in loader:
            dense = batch["dense"].to(device)
            sparse_idx = batch["sparse_indices"].to(device)
            offsets = batch["offsets"].to(device)
            sparse_weights = batch["sparse_weights"]
            sparse_weights = sparse_weights.to(device) if sparse_weights is not None and sparse_weights.numel() > 0 else None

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
    import numpy as np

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
    parser.add_argument("--checkpoint", required=True, help="pretrained DIN checkpoint")
    parser.add_argument("--meta", default="./data/processed/meta.json")
    parser.add_argument("--data", default="./data/processed")
    parser.add_argument("--exp", default="logs/din_lora")
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--rank", type=int, default=8)
    parser.add_argument("--alpha", type=int, default=32)
    parser.add_argument("--dropout", type=float, default=0.05)
    parser.add_argument("--num-workers", type=int, default=2)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    meta = load_meta(args.meta)
    num_dense = len(meta.get("scaler_mean", []))
    hash_dim = meta["hash_dim"]

    train_ds = CTRDataset(
        dense_path=os.path.join(args.data, "train_dense.npz"),
        sparse_path=os.path.join(args.data, "train_sparse.npz"),
        label_path=os.path.join(args.data, "train_labels.npy"),
        max_seq_len=50,
    )
    val_ds = CTRDataset(
        dense_path=os.path.join(args.data, "val_dense.npz"),
        sparse_path=os.path.join(args.data, "val_sparse.npz"),
        label_path=os.path.join(args.data, "val_labels.npy"),
        max_seq_len=50,
    )
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers, collate_fn=collate_fn)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, collate_fn=collate_fn)

    state = torch.load(args.checkpoint, map_location=device)
    base_model = DIN(hash_dim, num_dense)
    base_model.load_state_dict(state["model_state"])

    target_modules = find_last_linear_names(base_model, k=2)
    lora_cfg = LoraConfig(
        r=args.rank,
        lora_alpha=args.alpha,
        lora_dropout=args.dropout,
        target_modules=target_modules,
        bias="none",
        task_type="SEQ_CLS",
    )
    model = get_peft_model(base_model, lora_cfg)
    # 冻结非 LoRA 权重
    for name, param in model.named_parameters():
        if "lora_" not in name:
            param.requires_grad = False
    model.to(device)

    optimizer = torch.optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=args.lr)
    criterion = nn.BCELoss()

    exp_dir = Path(args.exp)
    exp_dir.mkdir(parents=True, exist_ok=True)
    best_path = exp_dir / "lora.pt"
    best_auc = -1

    for epoch in range(1, args.epochs + 1):
        model.train()
        for batch in train_loader:
            dense = batch["dense"].to(device)
            sparse_idx = batch["sparse_indices"].to(device)
            offsets = batch["offsets"].to(device)
            sparse_weights = batch["sparse_weights"]
            sparse_weights = sparse_weights.to(device) if sparse_weights is not None and sparse_weights.numel() > 0 else None
            labels = batch["labels"].to(device)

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

        val_auc, val_ll = evaluate(model, val_loader, device)
        log_metrics({"stage": "lora_ft", "epoch": epoch, "auc": val_auc, "logloss": val_ll, "rank": args.rank, "alpha": args.alpha})
        if val_auc > best_auc:
            best_auc = val_auc
            torch.save({"peft_config": lora_cfg.to_dict(), "adapter": model.state_dict()}, best_path)


if __name__ == "__main__":
    main()
