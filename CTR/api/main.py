# -*- coding: utf-8 -*-
# 模块作用：FastAPI 服务封装召回 + 排序 + 融合，提供 HTTP 接口返回排序广告及点击概率。
# 输入：推荐请求（用户特征、查询、候选广告文本）；输出：Top-K 广告 ID 及融合后的 CTR 预估。
# 核心原理：查询经 Sentence-BERT + Faiss 召回候选，再用 DeepFM & DIN 评分，按 α 融合。

import json
import os
from typing import List, Tuple

import numpy as np
import torch
from fastapi import FastAPI
from sklearn.feature_extraction import FeatureHasher
from sklearn.preprocessing import StandardScaler

from api.schemas import RecommendRequest, RecommendResponse, RankedAd
from ranking.deepfm import DeepFM
from ranking.din import DIN
from retrieval.searcher import SemanticRetriever


app = FastAPI(title="CTR Retrieval-Ranking Service")


def load_meta(meta_path: str):
    with open(meta_path, "r", encoding="utf-8") as f:
        return json.load(f)


def build_scaler(mean: List[float], scale: List[float]) -> StandardScaler:
    scaler = StandardScaler()
    scaler.mean_ = np.array(mean)
    scaler.scale_ = np.array(scale)
    scaler.n_features_in_ = len(mean)
    return scaler


def hash_tokens(tokens: List[str], hasher: FeatureHasher, hash_dim: int) -> Tuple[np.ndarray, np.ndarray]:
    vec = hasher.transform([tokens])
    row = vec.getrow(0)
    indices = row.indices + 1  # 0 预留 padding
    values = row.data.astype(np.float32)
    return indices, values


@app.on_event("startup")
def startup():
    global meta, scaler, hasher, retriever, deepfm, din, fusion_alpha, device

    meta_path = os.getenv("META_PATH", "./data/processed/meta.json")
    meta = load_meta(meta_path)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    scaler = build_scaler(meta.get("scaler_mean", []), meta.get("scaler_scale", [])) if meta.get("scaler_mean") else None
    hash_dim = meta["hash_dim"]
    hasher = FeatureHasher(n_features=hash_dim, input_type="string", alternate_sign=False)

    retriever_index = os.getenv("RETRIEVAL_INDEX", "./data/faiss_index")
    retriever_model = os.getenv("RETRIEVAL_MODEL", "sentence-transformers/all-mpnet-base-v2")
    if os.path.exists(retriever_index):
        retriever = SemanticRetriever(retriever_index, retriever_model, nprobe=meta.get("nprobe", 16))
    else:
        retriever = None

    # 加载排序模型
    deepfm_ckpt = os.getenv("DEEPFM_CKPT", "./logs/deepfm/best.pt")
    din_ckpt = os.getenv("DIN_CKPT", "./logs/din/best.pt")
    hash_dim = meta["hash_dim"]
    num_dense = len(meta.get("scaler_mean", []))

    deepfm = DeepFM(hash_dim, num_dense)
    din = DIN(hash_dim, num_dense)
    if os.path.exists(deepfm_ckpt):
        deepfm.load_state_dict(torch.load(deepfm_ckpt, map_location=device)["model_state"])
    if os.path.exists(din_ckpt):
        din.load_state_dict(torch.load(din_ckpt, map_location=device)["model_state"])
    deepfm.to(device).eval()
    din.to(device).eval()

    fusion_alpha = float(os.getenv("FUSION_ALPHA", meta.get("fusion_alpha", 0.5)))


def build_feature(request: RecommendRequest, candidate_text: str, hash_dim: int):
    # 数值特征
    if scaler:
        nums = [request.num_features.get(col, scaler.mean_[i]) for i, col in enumerate(meta.get("num_cols", []))]
        dense = scaler.transform([nums]).astype(np.float32)[0]
    else:
        dense = np.zeros((0,), dtype=np.float32)

    # 类别特征 + 候选文本
    cat_tokens = []
    for col in meta.get("cat_cols", []):
        cat_tokens.append(f"{col}:{request.cat_features.get(col, 'missing')}")
    cat_tokens.append(f"ad_text:{candidate_text}")
    indices, values = hash_tokens(cat_tokens, hasher, hash_dim)

    # 行为序列（可选）
    hist_tokens = [f"hist:{h}" for h in request.history]
    hist_indices, hist_values = hash_tokens(hist_tokens, hasher, hash_dim) if hist_tokens else (np.array([], dtype=np.int64), np.array([], dtype=np.float32))

    return dense, indices, values, hist_indices, hist_values


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/recommend", response_model=RecommendResponse)
def recommend(req: RecommendRequest):
    hash_dim = meta["hash_dim"]
    # 兼容 Pydantic 对象与字典
    candidates = [c.dict() if hasattr(c, "dict") else c for c in req.candidates] if req.candidates else None
    retrieved = []
    if candidates is None and retriever:
        retrieved = retriever.search([req.query], top_k=req.top_k)[0]
        candidates = [{"ad_id": ad_id, "text": ""} for ad_id, _ in retrieved]

    items = []
    if not candidates:
        return RecommendResponse(items=items)

    with torch.no_grad():
        for cand in candidates[: req.top_k]:
            dense, idx, val, hist_idx, hist_val = build_feature(req, cand["text"], hash_dim)
            dense_t = torch.tensor(dense, device=device).unsqueeze(0)
            idx_t = torch.tensor(idx, device=device)
            offsets = torch.tensor([0], device=device)
            val_t = torch.tensor(val, device=device) if len(val) else None
            hist_seq = torch.tensor(hist_idx, device=device).unsqueeze(0) if len(hist_idx) else torch.zeros((1, 0), dtype=torch.int64, device=device)
            hist_mask = torch.ones_like(hist_seq, dtype=torch.float32) if hist_seq.numel() else torch.zeros((1, 0), device=device)
            hist_weights = torch.tensor(hist_val, device=device).unsqueeze(0) if len(hist_val) else None

            p_deepfm = deepfm(dense_t, idx_t, offsets, val_t).item()
            p_din = din(dense_t, idx_t, offsets, hist_seq, hist_mask, val_t, hist_weights).item()
            score = fusion_alpha * p_din + (1 - fusion_alpha) * p_deepfm
            items.append(RankedAd(ad_id=int(cand["ad_id"]), score=float(score), source="fusion"))

    items = sorted(items, key=lambda x: x.score, reverse=True)
    return RecommendResponse(items=items)
