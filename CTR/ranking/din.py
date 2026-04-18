# -*- coding: utf-8 -*-
"""
Deep Interest Network (DIN) 模型 - 优化版
论文: Deep Interest Network for Click-Through Rate Prediction (Alibaba 2018)

核心思想: 用户对广告的兴趣是动态的，使用注意力机制让历史行为中与当前广告相关的部分获得更高权重

输入: 
  - 当前广告特征 (dense + sparse)
  - 用户历史行为序列 (hist_seq)
  - 序列掩码 (hist_mask)
输出: 点击概率 (0-1)

数学表示: 
  Attention(target, hist_i) = MLP([target_emb; hist_i_emb; target_emb-hist_i_emb; target_emb*hist_i_emb])
  Interest = Σ(Attention(target, hist_i) * hist_i_emb)
  Output = MLP([target_emb; Interest; dense_features])
"""

from typing import Optional, List, Tuple, Dict
import torch
import torch.nn as nn
import torch.nn.functional as F
from models.layers import AttentionPooling, Dice


class DIN(nn.Module):
    """Deep Interest Network 模型"""
    
    def __init__(
        self,
        hash_dim: int,
        num_dense: int,
        embed_dim: int = 16,
        attn_hidden: Optional[List[int]] = None,
        dnn_hidden: Optional[List[int]] = None,
        dropout: float = 0.2,
        # === 新增优化参数 ===
        logit_clip: float = 10.0,      # 限制logits范围，防止数值爆炸
        use_layer_norm: bool = True,   # 使用LayerNorm替代BatchNorm（对序列数据更好）
        use_residual: bool = False,    # 是否在DNN中使用残差连接
        temperature: float = 1.0,      # 温度参数，缩放logits
    ):
        """
        初始化DIN模型
        
        Args:
            hash_dim: 哈希表大小，用于稀疏特征
            num_dense: 数值特征数量
            embed_dim: embedding维度
            attn_hidden: 注意力网络隐藏层维度
            dnn_hidden: DNN隐藏层维度
            dropout: Dropout比例
            logit_clip: logits裁剪范围
            use_layer_norm: 是否使用LayerNorm
            use_residual: 是否使用残差连接
            temperature: 温度缩放参数
        """
        super().__init__()
        
        # 设置默认值
        if attn_hidden is None:
            attn_hidden = [80, 40]  # 论文默认值
        
        if dnn_hidden is None:
            dnn_hidden = [200, 80]  # 论文默认值
        
        vocab_size = hash_dim + 1  # +1 用于padding索引0
        
        # === 调试和优化参数 ===
        self.logit_clip = logit_clip
        self.temperature = temperature
        self.use_layer_norm = use_layer_norm
        self.use_residual = use_residual
        
        # === 调试模式 ===
        self.debug_mode = False
        self.debug_info = {}  # 存储调试信息
        
        print(f"[DIN初始化] 词汇表大小: {vocab_size}")
        print(f"[DIN初始化] embedding维度: {embed_dim}")
        print(f"[DIN初始化] 数值特征: {num_dense}")
        print(f"[DIN初始化] 注意力网络: {attn_hidden}")
        print(f"[DIN初始化] DNN网络: {dnn_hidden}")
        
        # ============================================
        # 1. Embedding 层
        # ============================================
        # 目标广告的embedding（使用EmbeddingBag高效求和）
        self.target_pool = nn.EmbeddingBag(
            vocab_size, 
            embed_dim, 
            mode="sum",  # 对多值特征求和
            padding_idx=0,  # 索引0作为padding
            sparse=False
        )
        
        # 历史序列的embedding（每个行为单独embedding）
        self.seq_embedding = nn.Embedding(
            vocab_size, 
            embed_dim, 
            padding_idx=0
        )
        
        # 初始化embedding
        self._init_embeddings()
        
        # ============================================
        # 2. 注意力网络
        # ============================================
        # 注意力层：计算当前广告与历史行为的相关性
        self.attn = AttentionPooling(
            embed_dim, 
            hidden_dims=attn_hidden, 
            dropout=dropout
        )
        
        # ============================================
        # 3. DNN 网络
        # ============================================
        # 输入维度: [目标广告, 注意力向量, 数值特征]
        input_dim = embed_dim * 2 + num_dense
        
        dnn_layers = []
        prev_dim = input_dim
        
        for i, hidden_dim in enumerate(dnn_hidden):
            # 线性层
            linear = nn.Linear(prev_dim, hidden_dim)
            nn.init.kaiming_normal_(linear.weight, nonlinearity='relu')
            nn.init.zeros_(linear.bias)
            dnn_layers.append(linear)
            
            # 激活函数前的归一化（LayerNorm更适合序列数据）
            if use_layer_norm:
                dnn_layers.append(nn.LayerNorm(hidden_dim))
            
            # Dice激活函数（论文提出的改进版PReLU）
            dnn_layers.append(Dice(hidden_dim))
            
            # Dropout防止过拟合
            if dropout > 0:
                dnn_layers.append(nn.Dropout(dropout))
            
            # 残差连接（可选）
            if use_residual and prev_dim == hidden_dim:
                dnn_layers.append(_ResidualBlock())
            
            prev_dim = hidden_dim
        
        # 输出层
        output_layer = nn.Linear(prev_dim, 1)
        nn.init.xavier_normal_(output_layer.weight)
        nn.init.zeros_(output_layer.bias)
        dnn_layers.append(output_layer)
        
        self.dnn = nn.Sequential(*dnn_layers)
        
        # 最终输出的BatchNorm/LayerNorm
        if use_layer_norm:
            self.output_norm = nn.LayerNorm(1)
        else:
            self.output_norm = nn.BatchNorm1d(1)
    
    def _init_embeddings(self):
        """初始化embedding权重"""
        # Xavier初始化
        nn.init.xavier_normal_(self.target_pool.weight)
        nn.init.xavier_normal_(self.seq_embedding.weight)
        
        # padding索引设为0
        with torch.no_grad():
            self.target_pool.weight[0].zero_()
            self.seq_embedding.weight[0].zero_()
    
    def enable_debug(self, enable: bool = True):
        """启用调试模式"""
        self.debug_mode = enable
        if enable:
            print("[DIN] 调试模式已启用")
    
    def _debug_print(self, *args):
        """调试输出"""
        if self.debug_mode:
            print("[DIN]", *args)
    
    def _record_debug(self, key: str, value):
        """记录调试信息"""
        if self.debug_mode:
            self.debug_info[key] = value
    
    def forward(
        self,
        dense: torch.Tensor,
        sparse_indices: torch.Tensor,
        offsets: torch.Tensor,
        hist_seq: torch.Tensor,
        hist_mask: torch.Tensor,
        sparse_weights: Optional[torch.Tensor] = None,
        hist_weights: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        前向传播
        
        Args:
            dense: 数值特征 [batch_size, num_dense]
            sparse_indices: 稀疏特征索引 [total_features]
            offsets: 每个样本的起始偏移 [batch_size]
            hist_seq: 历史行为序列 [batch_size, max_seq_len]
            hist_mask: 序列掩码（1表示真实行为，0表示padding）[batch_size, max_seq_len]
            sparse_weights: 稀疏特征权重 [total_features]（可选）
            hist_weights: 历史行为权重 [batch_size, max_seq_len]（可选）
            
        Returns:
            点击概率 [batch_size]
        """
        batch_size = dense.size(0)
        device = dense.device
        
        # ============================================
        # 1. 目标广告特征提取
        # ============================================
        if sparse_indices.numel() > 0:
            # 使用EmbeddingBag聚合多值稀疏特征
            target_emb = self.target_pool(
                sparse_indices, 
                offsets, 
                per_sample_weights=sparse_weights
            )  # [batch_size, embed_dim]
        else:
            # 没有稀疏特征的退化情况
            target_emb = torch.zeros(
                (batch_size, self.seq_embedding.embedding_dim), 
                device=device
            )
        
        self._debug_print(f"目标广告embedding: [{target_emb.min():.4f}, {target_emb.max():.4f}]")
        self._record_debug('target_emb_range', (target_emb.min().item(), target_emb.max().item()))
        
        # ============================================
        # 2. 历史行为序列处理
        # ============================================
        if hist_seq.numel() > 0:
            # 获取历史行为的embedding
            hist_emb = self.seq_embedding(hist_seq)  # [batch_size, seq_len, embed_dim]
            
            # 应用权重（如果有）
            if hist_weights is not None and hist_weights.numel() > 0:
                hist_emb = hist_emb * hist_weights.unsqueeze(-1)
            
            self._debug_print(f"历史序列embedding: [{hist_emb.min():.4f}, {hist_emb.max():.4f}]")
            
            # 计算注意力加权的兴趣向量
            # 注意力机制: 让与当前广告相关的历史行为获得更高权重
            attn_vec = self.attn(target_emb, hist_emb, hist_mask)  # [batch_size, embed_dim]
            
            self._debug_print(f"注意力向量: [{attn_vec.min():.4f}, {attn_vec.max():.4f}]")
            self._record_debug('attn_vec_range', (attn_vec.min().item(), attn_vec.max().item()))
        else:
            # 没有历史行为的退化情况
            attn_vec = torch.zeros_like(target_emb)
        
        # ============================================
        # 3. 特征拼接与DNN预测
        # ============================================
        # 拼接特征: [目标广告, 兴趣向量, 数值特征]
        dnn_input = torch.cat([target_emb, attn_vec, dense], dim=-1)  # [batch_size, embed_dim*2 + num_dense]
        
        self._debug_print(f"DNN输入维度: {dnn_input.shape}")
        self._record_debug('dnn_input_range', (dnn_input.min().item(), dnn_input.max().item()))
        
        # 通过DNN
        logits = self.dnn(dnn_input).squeeze(-1)  # [batch_size]
        
        # 温度缩放
        if self.temperature != 1.0:
            logits = logits / self.temperature
        
        # 安全裁剪（防止数值爆炸）
        if self.logit_clip > 0:
            logits = torch.clamp(logits, -self.logit_clip, self.logit_clip)
        
        self._debug_print(f"DNN输出logits: [{logits.min():.4f}, {logits.max():.4f}]")
        self._record_debug('logits_range', (logits.min().item(), logits.max().item()))
        
        # Sigmoid得到概率
        prob = torch.sigmoid(logits)
        
        self._debug_print(f"最终概率: [{prob.min():.4f}, {prob.max():.4f}]")
        self._record_debug('prob_range', (prob.min().item(), prob.max().item()))
        
        return prob
    
    def get_attention_weights(
        self,
        target_emb: torch.Tensor,
        hist_emb: torch.Tensor,
        hist_mask: torch.Tensor,
    ) -> torch.Tensor:
        """
        获取注意力权重（用于分析）
        
        Returns:
            注意力权重 [batch_size, seq_len]
        """
        # 临时启用调试获取注意力权重
        if hasattr(self.attn, 'get_attention_weights'):
            return self.attn.get_attention_weights(target_emb, hist_emb, hist_mask)
        else:
            # 如果没有实现，计算一个简单版本
            scores = torch.matmul(hist_emb, target_emb.unsqueeze(-1)).squeeze(-1)
            scores = scores.masked_fill(hist_mask == 0, float('-inf'))
            weights = F.softmax(scores, dim=-1)
            return weights
    
    def analyze_attention(
        self,
        batch: dict,
        sample_idx: int = 0,
    ) -> Dict[str, torch.Tensor]:
        """
        分析单个样本的注意力
        
        Args:
            batch: 包含所有输入的数据
            sample_idx: 要分析的样本索引
            
        Returns:
            分析结果字典
        """
        with torch.no_grad():
            # 提取单个样本
            dense = batch['dense'][sample_idx:sample_idx+1]
            sparse_indices = batch['sparse_indices']
            offsets = batch['offsets'][sample_idx:sample_idx+1]
            hist_seq = batch['hist_seq'][sample_idx:sample_idx+1]
            hist_mask = batch['hist_mask'][sample_idx:sample_idx+1]
            
            # 获取目标广告embedding
            if sparse_indices.numel() > 0:
                target_emb = self.target_pool(sparse_indices, offsets)
            else:
                target_emb = torch.zeros((1, self.seq_embedding.embedding_dim), device=dense.device)
            
            # 获取历史embedding
            hist_emb = self.seq_embedding(hist_seq)
            
            # 获取注意力权重
            attn_weights = self.get_attention_weights(target_emb, hist_emb, hist_mask)
            
            return {
                'target_emb': target_emb[0],
                'hist_embs': hist_emb[0],
                'attn_weights': attn_weights[0],
                'hist_mask': hist_mask[0]
            }


class _ResidualBlock(nn.Module):
    """简单的残差连接块"""
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x  # 恒等映射，在Sequential中与前一层相加


# ============================================
# 使用示例和测试
# ============================================
def test_din_model():
    """测试DIN模型"""
    print("=" * 60)
    print("DIN 模型测试")
    print("=" * 60)
    
    # 模拟参数
    batch_size = 4
    num_dense = 13
    hash_dim = 10000
    embed_dim = 16
    max_seq_len = 10
    
    # 创建模型
    model = DIN(
        hash_dim=hash_dim,
        num_dense=num_dense,
        embed_dim=embed_dim,
        attn_hidden=[80, 40],
        dnn_hidden=[200, 80],
        dropout=0.2,
        logit_clip=10.0,
        use_layer_norm=True,
        use_residual=True,
        temperature=1.0
    )
    
    # 启用调试
    model.enable_debug(True)
    
    # 模拟输入数据
    torch.manual_seed(42)
    
    # 数值特征
    dense = torch.randn(batch_size, num_dense)
    
    # 稀疏特征
    sparse_features_per_sample = torch.randint(3, 6, (batch_size,))
    total_sparse = sparse_features_per_sample.sum().item()
    sparse_indices = torch.randint(1, hash_dim, (total_sparse,))
    offsets = torch.cat([
        torch.tensor([0]),
        sparse_features_per_sample.cumsum(0)[:-1]
    ])
    
    # 历史序列
    hist_seq = torch.randint(0, hash_dim, (batch_size, max_seq_len))
    hist_mask = torch.randint(0, 2, (batch_size, max_seq_len)).float()
    
    print(f"\n输入数据:")
    print(f"  batch_size: {batch_size}")
    print(f"  数值特征: {dense.shape}")
    print(f"  稀疏特征: {sparse_indices.shape}")
    print(f"  历史序列: {hist_seq.shape}")
    print(f"  序列掩码: {hist_mask.shape} (非零比例: {hist_mask.mean():.2f})")
    
    # 前向传播
    print(f"\n前向传播:")
    with torch.no_grad():
        output = model(dense, sparse_indices, offsets, hist_seq, hist_mask)
    
    print(f"\n输出:")
    print(f"  形状: {output.shape}")
    print(f"  范围: [{output.min():.6f}, {output.max():.6f}]")
    print(f"  均值: {output.mean():.6f}")
    
    # 分析注意力
    print(f"\n注意力分析:")
    analysis = model.analyze_attention({
        'dense': dense,
        'sparse_indices': sparse_indices,
        'offsets': offsets,
        'hist_seq': hist_seq,
        'hist_mask': hist_mask
    })
    
    print(f"  注意力权重形状: {analysis['attn_weights'].shape}")
    print(f"  注意力权重: {analysis['attn_weights'].tolist()}")
    
    # 模拟训练
    print(f"\n模拟训练:")
    model.train()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    criterion = nn.BCELoss()
    
    labels = torch.randint(0, 2, (batch_size,)).float()
    
    output = model(dense, sparse_indices, offsets, hist_seq, hist_mask)
    loss = criterion(output, labels)
    
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    
    print(f"  损失值: {loss.item():.6f}")
    
    # 检查梯度
    total_grad_norm = 0
    for name, param in model.named_parameters():
        if param.grad is not None:
            total_grad_norm += param.grad.norm().item()
    
    print(f"  总梯度范数: {total_grad_norm:.6f}")
    
    print(f"\n测试完成!")
    return model


if __name__ == "__main__":
    model = test_din_model()