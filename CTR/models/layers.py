# -*- coding: utf-8 -*-
# 模块作用：提供 CTR 模型常用的层，包括 FM 二阶交叉、DIN 注意力池化、Dice 激活等。
# 输入：Embedding 结果/查询与历史向量；输出：交叉特征或加权表示。
# 核心原理：FM 使用 (Σv)^2 - Σ(v^2) 计算二阶项；DIN 通过 query-aware 注意力强调与候选相关的行为。

import torch
import torch.nn as nn
import torch.nn.functional as F


class FMLayer(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, D] 或 [B, F, D]
        if x.dim() == 3:
            sum_square = torch.pow(x.sum(dim=1), 2)
            square_sum = torch.pow(x, 2).sum(dim=1)
        else:
            sum_square = torch.pow(x, 2)
            square_sum = torch.pow(x, 2)
        interaction = 0.5 * (sum_square - square_sum).sum(dim=-1)
        return interaction


class Dice(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-8):
        super().__init__()
        self.alpha = nn.Parameter(torch.zeros(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # unbiased=False avoids NaN variance when batch size is 1 during online inference.
        x_norm = (x - x.mean(dim=0)) / torch.sqrt(x.var(dim=0, unbiased=False) + self.eps)
        p = torch.sigmoid(x_norm)
        return p * x + (1 - p) * self.alpha * x


class AttentionPooling(nn.Module):
    def __init__(self, embed_dim: int, hidden_dims=None, dropout: float = 0.0):
        super().__init__()
        hidden_dims = hidden_dims or [64, 32]
        layers = []
        input_dim = embed_dim * 4
        for h in hidden_dims:
            layers.append(nn.Linear(input_dim, h))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(dropout))
            input_dim = h
        layers.append(nn.Linear(input_dim, 1))
        self.mlp = nn.Sequential(*layers)

    def forward(self, query: torch.Tensor, keys: torch.Tensor, mask: torch.Tensor):
        # query: [B, D]; keys: [B, L, D]; mask: [B, L]
        q = query.unsqueeze(1).expand_as(keys)
        att_input = torch.cat([q, keys, q - keys, q * keys], dim=-1)
        scores = self.mlp(att_input).squeeze(-1)
        scores = scores.masked_fill(mask == 0, float("-inf"))
        attn = torch.softmax(scores, dim=-1)
        output = (attn.unsqueeze(-1) * keys).sum(dim=1)
        return output
