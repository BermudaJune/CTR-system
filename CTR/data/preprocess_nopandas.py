# -*- coding: utf-8 -*-
# 模块作用：在未安装 pandas 且网络受限时，使用纯 numpy + sklearn 对 Criteo/Avazu 样例数据做最小预处理。
# 输入：带表头的 CSV（支持 train.tiny.csv），输出与 preprocess.py 相同的 npz/元信息。
# 核心原理：csv 解析 -> 数值缺失填充（中位数） -> 标准化 -> 类别哈希 -> 分层划分。

import argparse
import csv
import json
import os
from typing import List, Tuple

import numpy as np
from scipy import sparse
from sklearn.feature_extraction import FeatureHasher
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

try:
    from utils.logger import log_metrics
except Exception:
    def log_metrics(payload, log_path=None):
        print(payload)


def get_columns(dataset: str) -> Tuple[List[str], List[str], str]:
    if dataset.lower() == "criteo":
        num_cols = [f"I{i}" for i in range(1, 14)]
        cat_cols = [f"C{i}" for i in range(1, 27)]
        label_col = "label"
    elif dataset.lower() == "avazu":
        label_col = "click"
        num_cols = []
        cat_cols = [
            "hour",
            "C1",
            "banner_pos",
            "site_id",
            "site_domain",
            "site_category",
            "app_id",
            "app_domain",
            "app_category",
            "device_id",
            "device_ip",
            "device_model",
            "device_type",
            "device_conn_type",
            "C14",
            "C15",
            "C16",
            "C17",
            "C18",
            "C19",
            "C20",
            "C21",
        ]
    else:
        raise ValueError(f"Unsupported dataset: {dataset}")
    return num_cols, cat_cols, label_col


def load_csv(path: str):
    with open(path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        rows = list(reader)
    return rows, reader.fieldnames


def preprocess(rows, num_cols, cat_cols, label_col, hash_dim):
    # 处理标签与可选 Id
    labels = []
    num_data = []
    cat_data = []
    for r in rows:
        lbl = r.get(label_col) or r.get(label_col.capitalize()) or r.get("Label")
        labels.append(float(lbl))
        num_row = []
        for c in num_cols:
            v = r.get(c, "")
            num_row.append(float(v) if v not in ("", None) else np.nan)
        cat_row = []
        for c in cat_cols:
            v = r.get(c, "") or "missing"
            cat_row.append(f"{c}:{v}")
        cat_data.append(cat_row)
        num_data.append(num_row)

    num_arr = np.array(num_data, dtype=np.float32) if num_cols else np.zeros((len(rows), 0), dtype=np.float32)
    # 缺失 -> 中位数
    if num_cols:
        col_median = np.nanmedian(num_arr, axis=0)
        inds = np.where(np.isnan(num_arr))
        num_arr[inds] = np.take(col_median, inds[1])
        scaler = StandardScaler()
        dense = scaler.fit_transform(num_arr)
    else:
        scaler = None
        dense = num_arr

    hasher = FeatureHasher(n_features=hash_dim, input_type="string", alternate_sign=False)
    sparse_feats = hasher.transform(cat_data)
    return dense, sparse_feats, np.array(labels, dtype=np.float32), scaler


def split_and_save(dense, sparse_feats, labels, out_dir: str, val_size: float, test_size: float, seed: int):
    os.makedirs(out_dir, exist_ok=True)
    stratify = labels if len(np.unique(labels)) > 1 else None
    X_temp_dense, X_test_dense, X_temp_sparse, X_test_sparse, y_temp, y_test = train_test_split(
        dense, sparse_feats, labels, test_size=test_size, random_state=seed, stratify=stratify
    )
    stratify_temp = y_temp if len(np.unique(y_temp)) > 1 else None
    X_train_dense, X_val_dense, X_train_sparse, X_val_sparse, y_train, y_val = train_test_split(
        X_temp_dense, X_temp_sparse, y_temp, test_size=val_size / (1 - test_size), random_state=seed, stratify=stratify_temp
    )

    def save_split(name, d, s, y):
        np.savez_compressed(os.path.join(out_dir, f"{name}_dense.npz"), d)
        sparse.save_npz(os.path.join(out_dir, f"{name}_sparse.npz"), s)
        np.save(os.path.join(out_dir, f"{name}_labels.npy"), y)

    save_split("train", X_train_dense, X_train_sparse, y_train)
    save_split("val", X_val_dense, X_val_sparse, y_val)
    save_split("test", X_test_dense, X_test_sparse, y_test)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=["criteo", "avazu"], default="criteo")
    parser.add_argument("--data-path", default="./data/raw/train.tiny.csv")
    parser.add_argument("--out", default="./data/processed")
    parser.add_argument("--hash-dim", type=int, default=1_000_000)
    parser.add_argument("--val-size", type=float, default=0.1)
    parser.add_argument("--test-size", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    num_cols, cat_cols, label_col = get_columns(args.dataset)
    rows, fields = load_csv(args.data_path)

    dense, sparse_feats, labels, scaler = preprocess(rows, num_cols, cat_cols, label_col, args.hash_dim)
    split_and_save(dense, sparse_feats, labels, args.out, args.val_size, args.test_size, args.seed)

    meta = {
        "dataset": args.dataset,
        "num_cols": num_cols,
        "cat_cols": cat_cols,
        "hash_dim": args.hash_dim,
        "scaler_mean": scaler.mean_.tolist() if scaler is not None else [],
        "scaler_scale": scaler.scale_.tolist() if scaler is not None else [],
    }
    with open(os.path.join(args.out, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    log_metrics(
        {
            "stage": "preprocess_nopandas",
            "dataset": args.dataset,
            "hash_dim": args.hash_dim,
            "val_size": args.val_size,
            "test_size": args.test_size,
            "rows": len(rows),
        }
    )


if __name__ == "__main__":
    main()
