# -*- coding: utf-8 -*-
# 模块作用：加载 Faiss IVF-PQ 索引，使用 Sentence-BERT 向量对查询进行批量语义检索，返回 Top-K 广告 ID。
# 输入：查询文本列表或用户侧上下文，输出：每个查询对应的候选广告 ID 与相似度分数。
# 核心原理：查询向量归一化后与索引中的向量做内积搜索，利用 IVF-PQ 加速；支持批量查询。

from typing import List, Tuple

import faiss
import numpy as np

from retrieval.embedder import SBertEncoder


class SemanticRetriever:
    def __init__(self, index_path: str, model_name: str = "sentence-transformers/all-mpnet-base-v2", nprobe: int = 16):
        self.index = faiss.read_index(index_path)
        self.index.nprobe = nprobe
        self.encoder = SBertEncoder(model_name)

    def search(self, queries: List[str], top_k: int = 50) -> List[List[Tuple[int, float]]]:
        q_emb = self.encoder.encode(queries, normalize=True)
        scores, ids = self.index.search(q_emb.astype(np.float32), top_k)
        results = []
        for i in range(len(queries)):
            pairs = [(int(ad_id), float(score)) for ad_id, score in zip(ids[i], scores[i]) if ad_id != -1]
            results.append(pairs)
        return results
