# -*- coding: utf-8 -*-
# 模块作用：读取公开广告点击数据（Criteo/Avazu），完成缺失值填充、类别特征哈希、数值特征标准化，并划分 train/val/test。
# 输入：原始数据目录与参数（数据集类型、hash 维度、划分比例等）。
# 输出：处理好的稠密/稀疏特征文件（npz + csr）、特征元信息 json，供召回与排序模型使用。
# 核心原理：类别特征用 FeatureHasher 避免巨大词表；数值特征用 StandardScaler；保持标签平衡的分层划分。

import argparse
import json
import os
from typing import List, Tuple

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.feature_extraction import FeatureHasher
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from utils.logger import log_metrics


def get_columns(dataset: str) -> Tuple[List[str], List[str], str]:
    if dataset.lower() == "criteo":
        num_cols = [f"I{i}" for i in range(1, 14)]
        cat_cols = [f"C{i}" for i in range(1, 27)]
        label_col = "label"
    elif dataset.lower() == "avazu":
        label_col = "click"
        num_cols = []  # Avazu 主要是类别特征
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


def load_dataframe(dataset: str, data_path: str, num_cols: List[str], cat_cols: List[str], label_col: str) -> pd.DataFrame:
    files = ["train.csv", "train.txt", f"{dataset}.csv", "train.tiny.csv"]
    for fname in files:
        candidate = os.path.join(data_path, fname)
        if os.path.exists(candidate):
            df = pd.read_csv(candidate)
            # 如果缺少表头但列数匹配，自动补齐
            expected_cols = 1 + len(num_cols) + len(cat_cols)
            if label_col not in df.columns and df.shape[1] == expected_cols:
                df.columns = [label_col] + num_cols + cat_cols
            return df
    raise FileNotFoundError(f"Cannot find raw file in {data_path}, tried {files}")


def preprocess(df: pd.DataFrame, num_cols: List[str], cat_cols: List[str], hash_dim: int):
    # 兼容大小写标签与 Id 列
    if "Label" in df.columns and "label" not in df.columns:
        df = df.rename(columns={"Label": "label"})
    if "Id" in df.columns:
        df = df.drop(columns=["Id"])
    # 填充缺失
    if num_cols:
        df[num_cols] = df[num_cols].fillna(df[num_cols].median())
    df[cat_cols] = df[cat_cols].fillna("missing").astype(str)

    # 数值特征标准化
    scaler = StandardScaler(with_mean=True, with_std=True)
    dense = scaler.fit_transform(df[num_cols]) if num_cols else np.zeros((len(df), 0))

    # 类别哈希 -> CSR 稀疏矩阵
    hasher = FeatureHasher(n_features=hash_dim, input_type="string", alternate_sign=False)
    cat_tokens = df[cat_cols].astype(str).values.tolist()
    cat_tokens = [[f"{col}:{val}" for col, val in zip(cat_cols, row)] for row in cat_tokens]
    sparse_feats = hasher.transform(cat_tokens)  # scipy.sparse.csr_matrix

    return dense, sparse_feats, scaler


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
    parser.add_argument("--data-path", default="./data/raw")
    parser.add_argument("--out", default="./data/processed")
    parser.add_argument("--hash-dim", type=int, default=1_000_000)
    parser.add_argument("--val-size", type=float, default=0.1)
    parser.add_argument("--test-size", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    num_cols, cat_cols, label_col = get_columns(args.dataset)
    df = load_dataframe(args.dataset, args.data_path, num_cols, cat_cols, label_col)

    labels = df[label_col].values.astype(np.float32)
    dense, sparse_feats, scaler = preprocess(df, num_cols, cat_cols, args.hash_dim)
    split_and_save(dense, sparse_feats, labels, args.out, args.val_size, args.test_size, args.seed)

    meta = {
        "dataset": args.dataset,
        "num_cols": num_cols,
        "cat_cols": cat_cols,
        "hash_dim": args.hash_dim,
        "scaler_mean": scaler.mean_.tolist() if num_cols else [],
        "scaler_scale": scaler.scale_.tolist() if num_cols else [],
    }
    with open(os.path.join(args.out, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    log_metrics(
        {
            "stage": "preprocess",
            "dataset": args.dataset,
            "hash_dim": args.hash_dim,
            "val_size": args.val_size,
            "test_size": args.test_size,
            "rows": len(df),
        }
    )


if __name__ == "__main__":
    main()
