# -*- coding: utf-8 -*-
# 模块作用：基于广告文本构建 Sentence-BERT 向量，并建立 Faiss IVF-PQ 索引用于高效语义召回。
# 输入：包含广告 id 与文本的 CSV，索引参数（nlist、m、bits）。
# 输出：Faiss 索引文件与 id 顺序映射，供在线检索使用。
# 核心原理：先用 all-mpnet-base-v2 生成归一化 embedding，再训练 IVF-PQ 量化器并存储 ID 映射。

import argparse
import os

import faiss
import numpy as np
import pandas as pd

from retrieval.embedder import SBertEncoder
from utils.logger import log_metrics


def build_index(embeddings: np.ndarray, ids: np.ndarray, nlist: int, m: int, bits: int, nprobe: int, index_path: str):
    dim = embeddings.shape[1]
    quantizer = faiss.IndexFlatIP(dim)
    index = faiss.IndexIVFPQ(quantizer, dim, nlist, m, bits)
    index.train(embeddings)
    id_index = faiss.IndexIDMap2(index)
    id_index.add_with_ids(embeddings, ids.astype(np.int64))
    id_index.nprobe = nprobe
    os.makedirs(os.path.dirname(index_path), exist_ok=True)
    faiss.write_index(id_index, index_path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True, help="CSV with columns: ad_id,text")
    parser.add_argument("--index", required=True, help="output faiss index path")
    parser.add_argument("--model", default="sentence-transformers/all-mpnet-base-v2")
    parser.add_argument("--nlist", type=int, default=256)
    parser.add_argument("--nprobe", type=int, default=16)
    parser.add_argument("--m", type=int, default=64)
    parser.add_argument("--bits", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=128)
    args = parser.parse_args()

    df = pd.read_csv(args.data)
    assert {"ad_id", "text"}.issubset(df.columns), "CSV 需包含 ad_id, text 字段"

    encoder = SBertEncoder(args.model)
    embeddings = encoder.encode(df["text"].tolist(), batch_size=args.batch_size, normalize=True)
    build_index(embeddings, df["ad_id"].values, args.nlist, args.m, args.bits, args.nprobe, args.index)

    log_metrics(
        {
            "stage": "build_index",
            "index_path": args.index,
            "rows": len(df),
            "nlist": args.nlist,
            "nprobe": args.nprobe,
            "m": args.m,
            "bits": args.bits,
        }
    )


if __name__ == "__main__":
    main()
