# -*- coding: utf-8 -*-
# 模块作用：封装 Sentence-BERT 文本向量化，批量生成广告文本 embedding。
# 输入：广告文本列表、模型名称；输出：归一化后的向量矩阵，用于 Faiss 检索或排序特征。
# 核心原理：调用 sentence-transformers/all-mpnet-base-v2，支持 GPU 自动切换，批量推理加速。

from typing import List

import torch
from sentence_transformers import SentenceTransformer


class SBertEncoder:
    def __init__(self, model_name: str = "sentence-transformers/all-mpnet-base-v2", device: str = None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = SentenceTransformer(model_name, device=self.device)

    @torch.inference_mode()
    def encode(self, texts: List[str], batch_size: int = 64, normalize: bool = True):
        embeddings = self.model.encode(
            texts,
            batch_size=batch_size,
            convert_to_tensor=True,
            device=self.device,
            show_progress_bar=False,
            normalize_embeddings=normalize,
        )
        return embeddings.cpu().numpy()
