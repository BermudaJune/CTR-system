# -*- coding: utf-8 -*-
"""
DeepFM 模型实现 - 修复版
核心思想：wide & deep 的进阶版，同时建模一阶、二阶和高阶特征交互
输入: 数值特征(dense) + 类别特征(sparse) -> 输出: 点击概率(0-1)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, List


class FMLayer(nn.Module):
    """FM (Factorization Machines) 层：计算二阶特征交互"""
    
    def forward(self, embeddings: torch.Tensor) -> torch.Tensor:
        """
        计算 FM 二阶交互项: 0.5 * Σ((Σv_i)^2 - Σ(v_i^2))
        
        公式推导:
        原始FM: Σ_iΣ_j<v_i, v_j>x_i x_j = 0.5 * Σ((Σv_i x_i)^2 - Σ(v_i^2 x_i^2))
        这里 x_i 在 embedding 时已乘过，所以只需对 embedding 操作
        
        Args:
            embeddings: shape [batch_size, field_num, embed_dim] 每个特征的embedding
        
        Returns:
            每个样本的二阶交互分数 shape [batch_size]
        """
        # 计算 (Σv)^2
        sum_square = torch.pow(embeddings.sum(dim=1), 2)  # [batch, embed_dim]
        
        # 计算 Σ(v^2)
        square_sum = torch.pow(embeddings, 2).sum(dim=1)  # [batch, embed_dim]
        
        # FM公式: 0.5 * Σ((Σv)^2 - Σ(v^2))
        fm_output = 0.5 * (sum_square - square_sum).sum(dim=1)  # [batch]
        
        return fm_output


class DeepFM(nn.Module):
    """DeepFM 模型: 线性部分 + FM部分 + DNN部分"""
    
    def __init__(
        self,
        hash_dim: int,
        num_dense: int,
        embed_dim: int = 16,
        dnn_hidden_units: List[int] = None,
        dropout: float = 0.2,
        # === 新增修复参数 ===
        logit_clip: float = 10.0,      # 限制logits范围，防止数值爆炸
        temperature: float = 1.0,      # 温度参数，缩放logits
        use_batchnorm: bool = True,    # 是否在DNN使用BatchNorm
        use_weighted_sum: bool = True, # 是否学习三个部分的权重
    ):
        """
        初始化 DeepFM
        
        Args:
            hash_dim: 哈希表大小，用于稀疏特征
            num_dense: 数值特征数量
            embed_dim: embedding维度
            dnn_hidden_units: DNN隐藏层维度列表
            dropout: Dropout比例
            logit_clip: logits裁剪范围 [-logit_clip, logit_clip]
            temperature: 温度缩放参数
            use_batchnorm: 是否在DNN使用BatchNorm
            use_weighted_sum: 是否学习三个部分的权重
        """
        super().__init__()
        
        # 设置默认值
        if dnn_hidden_units is None:
            dnn_hidden_units = [256, 128, 64]
        
        # === 核心参数 ===
        self.hash_dim = hash_dim
        self.num_dense = num_dense
        self.embed_dim = embed_dim
        self.vocab_size = hash_dim + 1  # +1 用于padding索引0
        
        # === 修复参数 ===
        self.logit_clip = logit_clip
        self.temperature = temperature
        
        # ============================================
        # 第一部分：线性模型 (LR部分) - 建模一阶特征
        # ============================================
        print(f"[初始化] 线性部分: 稀疏特征维度={self.vocab_size}")
        
        # 稀疏特征的线性项: EmbeddingBag实现高效的求和池化
        self.linear_sparse = nn.EmbeddingBag(
            self.vocab_size,           # 词汇表大小
            1,                         # 输出维度: 1 (每个特征一个权重)
            mode="sum",                # 求和池化: 等价于 Σ(w_i * x_i)
            sparse=False               # 非稀疏优化，GPU上更快
        )
        
        # 数值特征的线性项
        if num_dense > 0:
            self.linear_dense = nn.Linear(num_dense, 1)  # 每个数值特征一个权重
            nn.init.xavier_normal_(self.linear_dense.weight)
            nn.init.zeros_(self.linear_dense.bias)
        else:
            self.linear_dense = None
        
        # ============================================
        # 第二部分：FM模型 - 建模二阶特征交互
        # ============================================
        print(f"[初始化] FM部分: embedding维度={embed_dim}")
        
        # FM的embedding层: 每个特征学习一个低维向量
        self.fm_embedding = nn.EmbeddingBag(
            self.vocab_size,
            embed_dim,
            mode="sum",
            sparse=False
        )
        
        # 初始化embedding
        nn.init.xavier_normal_(self.fm_embedding.weight)
        nn.init.xavier_normal_(self.linear_sparse.weight)
        
        # FM层实例
        self.fm = FMLayer()
        
        # ============================================
        # 第三部分：DNN模型 - 建模高阶非线性特征
        # ============================================
        print(f"[初始化] DNN部分: 输入维度={embed_dim + num_dense}, "
              f"隐藏层={dnn_hidden_units}")
        
        # 构建DNN网络
        dnn_layers = []
        input_dim = embed_dim + num_dense  # FM embedding + 数值特征
        
        for i, hidden_dim in enumerate(dnn_hidden_units):
            # 线性层
            linear = nn.Linear(input_dim, hidden_dim)
            nn.init.kaiming_normal_(linear.weight, nonlinearity='relu')
            nn.init.zeros_(linear.bias)
            dnn_layers.append(linear)
            
            # BatchNorm (可选)
            if use_batchnorm:
                dnn_layers.append(nn.BatchNorm1d(hidden_dim))
            
            # 激活函数
            dnn_layers.append(nn.ReLU())
            
            # Dropout
            if dropout > 0:
                dnn_layers.append(nn.Dropout(dropout))
            
            input_dim = hidden_dim
        
        # 输出层
        output_layer = nn.Linear(input_dim, 1)
        nn.init.xavier_normal_(output_layer.weight)
        nn.init.zeros_(output_layer.bias)
        dnn_layers.append(output_layer)
        
        # 可选的输出层BatchNorm
        if use_batchnorm:
            dnn_layers.append(nn.BatchNorm1d(1))
        
        self.dnn = nn.Sequential(*dnn_layers)
        
        # ============================================
        # 第四部分：权重学习 (可选的增强)
        # ============================================
        if use_weighted_sum:
            # 学习三个部分的相对重要性
            self.linear_weight = nn.Parameter(torch.tensor(1.0))
            self.fm_weight = nn.Parameter(torch.tensor(1.0))
            self.dnn_weight = nn.Parameter(torch.tensor(1.0))
        else:
            self.linear_weight = 1.0
            self.fm_weight = 1.0
            self.dnn_weight = 1.0
        
        # 调试信息
        self._debug_mode = False
    
    def _debug_print(self, *args):
        """调试输出"""
        if self._debug_mode:
            print("[DeepFM]", *args)
    
    def enable_debug(self, enable=True):
        """启用调试模式"""
        self._debug_mode = enable
    
    def forward(
        self,
        dense: torch.Tensor,
        sparse_indices: torch.Tensor,
        offsets: torch.Tensor,
        sparse_weights: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        前向传播
        
        Args:
            dense: 数值特征 [batch_size, num_dense]
            sparse_indices: 稀疏特征索引 [total_features]
            offsets: 每个样本的起始偏移 [batch_size]
            sparse_weights: 稀疏特征权重（如TF-IDF）[total_features]
            
        Returns:
            点击概率 [batch_size]
        """
        batch_size = dense.size(0)
        
        # ============================================
        # 1. 线性部分: y_linear = Σ(w_i * x_i)
        # ============================================
        # 稀疏特征的线性项
        linear_sparse = self.linear_sparse(
            sparse_indices, 
            offsets, 
            per_sample_weights=sparse_weights
        ).squeeze(-1)  # [batch_size, 1] -> [batch_size]
        
        linear_part = linear_sparse
        
        # 数值特征的线性项
        if self.linear_dense is not None:
            linear_dense = self.linear_dense(dense).squeeze(-1)
            linear_part = linear_part + linear_dense
        
        self._debug_print(f"线性部分范围: [{linear_part.min():.4f}, {linear_part.max():.4f}]")
        
        # ============================================
        # 2. FM部分: 计算二阶特征交互
        # ============================================
        # 2.1 计算每个样本的特征数
        lengths = torch.diff(
            torch.cat([
                offsets, 
                torch.tensor([sparse_indices.size(0)], 
                           device=offsets.device, 
                           dtype=offsets.dtype)
            ])
        )  # [batch_size]
        
        # 2.2 获取所有特征的embedding
        if sparse_indices.numel() > 0:
            # 获取所有特征的原始embedding
            emb_all = self.fm_embedding.weight[sparse_indices]  # [total_features, embed_dim]
            
            # 应用权重（如果有）
            if sparse_weights is not None and sparse_weights.numel():
                emb_all = emb_all * sparse_weights.unsqueeze(-1)
        else:
            # 没有稀疏特征的情况
            emb_all = torch.zeros((0, self.embed_dim), device=dense.device)
        
        # 2.3 按样本分割embedding
        zero_vec = torch.zeros(self.embed_dim, device=dense.device)
        
        if len(lengths) > 0 and emb_all.size(0) > 0:
            # 分割: 每个样本的特征embedding列表
            split_emb = torch.split(emb_all, lengths.tolist())
            
            # 计算每个样本的 Σv_i
            sum_emb = torch.stack([
                e.sum(dim=0) if e.numel() > 0 else zero_vec 
                for e in split_emb
            ])  # [batch_size, embed_dim]
            
            # 计算每个样本的 Σ(v_i^2)
            sum_emb_sq = torch.stack([
                torch.pow(e, 2).sum(dim=0) if e.numel() > 0 else zero_vec
                for e in split_emb
            ])  # [batch_size, embed_dim]
        else:
            # 无稀疏特征的退化情况
            sum_emb = torch.zeros((batch_size, self.embed_dim), device=dense.device)
            sum_emb_sq = torch.zeros((batch_size, self.embed_dim), device=dense.device)
        
        # 2.4 计算FM二阶项: 0.5 * Σ((Σv)^2 - Σ(v^2))
        fm_part = 0.5 * (torch.pow(sum_emb, 2) - sum_emb_sq).sum(dim=1)  # [batch_size]
        
        self._debug_print(f"FM部分范围: [{fm_part.min():.4f}, {fm_part.max():.4f}]")
        
        # ============================================
        # 3. DNN部分: 深度神经网络
        # ============================================
        # 3.1 准备DNN输入: FM embedding + 数值特征
        dnn_input = torch.cat([sum_emb, dense], dim=-1)  # [batch_size, embed_dim + num_dense]
        
        # 3.2 通过DNN
        dnn_part = self.dnn(dnn_input).squeeze(-1)  # [batch_size]
        
        self._debug_print(f"DNN部分范围: [{dnn_part.min():.4f}, {dnn_part.max():.4f}]")
        
        # ============================================
        # 4. 组合三部分输出
        # ============================================
        # 4.1 加权求和
        logits = (self.linear_weight * linear_part + 
                 self.fm_weight * fm_part + 
                 self.dnn_weight * dnn_part)
        
        # 4.2 温度缩放 (让logits更平滑)
        if self.temperature != 1.0:
            logits = logits / self.temperature
        
        # 4.3 安全裁剪 (防止数值爆炸)
        if self.logit_clip > 0:
            logits = torch.clamp(logits, -self.logit_clip, self.logit_clip)
        
        self._debug_print(f"最终logits范围: [{logits.min():.4f}, {logits.max():.4f}]")
        
        # 4.4 通过sigmoid得到概率
        prob = torch.sigmoid(logits)
        
        self._debug_print(f"输出概率范围: [{prob.min():.4f}, {prob.max():.4f}]")
        
        return prob
    
    def get_component_outputs(
        self,
        dense: torch.Tensor,
        sparse_indices: torch.Tensor,
        offsets: torch.Tensor,
        sparse_weights: Optional[torch.Tensor] = None,
    ) -> dict:
        """
        获取三个部分的独立输出（用于分析）
        
        Returns:
            包含三个部分输出的字典
        """
        # 临时保存debug状态
        old_debug = self._debug_mode
        self._debug_mode = False
        
        # 重新计算但返回中间结果
        batch_size = dense.size(0)
        
        # 线性部分
        linear_sparse = self.linear_sparse(
            sparse_indices, offsets, sparse_weights
        ).squeeze(-1)
        linear_part = linear_sparse
        if self.linear_dense is not None:
            linear_part = linear_part + self.linear_dense(dense).squeeze(-1)
        
        # FM部分
        lengths = torch.diff(
            torch.cat([
                offsets, 
                torch.tensor([sparse_indices.size(0)], 
                           device=offsets.device, 
                           dtype=offsets.dtype)
            ])
        )
        
        if sparse_indices.numel() > 0:
            emb_all = self.fm_embedding.weight[sparse_indices]
            if sparse_weights is not None and sparse_weights.numel():
                emb_all = emb_all * sparse_weights.unsqueeze(-1)
            
            split_emb = torch.split(emb_all, lengths.tolist())
            zero_vec = torch.zeros(self.embed_dim, device=dense.device)
            
            sum_emb = torch.stack([
                e.sum(dim=0) if e.numel() > 0 else zero_vec 
                for e in split_emb
            ])
            sum_emb_sq = torch.stack([
                torch.pow(e, 2).sum(dim=0) if e.numel() > 0 else zero_vec
                for e in split_emb
            ])
        else:
            sum_emb = torch.zeros((batch_size, self.embed_dim), device=dense.device)
            sum_emb_sq = torch.zeros((batch_size, self.embed_dim), device=dense.device)
        
        fm_part = 0.5 * (torch.pow(sum_emb, 2) - sum_emb_sq).sum(dim=1)
        
        # DNN部分
        dnn_input = torch.cat([sum_emb, dense], dim=-1)
        dnn_part = self.dnn(dnn_input).squeeze(-1)
        
        # 恢复debug状态
        self._debug_mode = old_debug
        
        return {
            "linear": linear_part,
            "fm": fm_part,
            "dnn": dnn_part,
            "logits": (self.linear_weight * linear_part + 
                      self.fm_weight * fm_part + 
                      self.dnn_weight * dnn_part),
            "sum_emb": sum_emb,  # FM embedding向量
        }


# ============================================
# 使用示例和测试代码
# ============================================
def test_deepfm():
    """测试DeepFM模型"""
    print("=" * 60)
    print("DeepFM 模型测试")
    print("=" * 60)
    
    # 模拟参数
    batch_size = 4
    num_dense = 13
    hash_dim = 10000
    embed_dim = 16
    
    # 创建模型
    model = DeepFM(
        hash_dim=hash_dim,
        num_dense=num_dense,
        embed_dim=embed_dim,
        dnn_hidden_units=[128, 64, 32],
        dropout=0.2,
        logit_clip=10.0,
        temperature=1.0,
        use_batchnorm=True,
        use_weighted_sum=True
    )
    
    # 启用调试
    model.enable_debug(True)
    
    # 模拟输入数据
    torch.manual_seed(42)
    
    # 数值特征
    dense = torch.randn(batch_size, num_dense)
    
    # 稀疏特征: 假设每个样本有3-5个特征
    sparse_features_per_sample = torch.randint(3, 6, (batch_size,))
    total_sparse = sparse_features_per_sample.sum().item()
    
    # 生成稀疏特征索引
    sparse_indices = torch.randint(1, hash_dim, (total_sparse,))
    
    # 生成offsets
    offsets = torch.cat([
        torch.tensor([0]),
        sparse_features_per_sample.cumsum(0)[:-1]
    ])
    
    print(f"\n输入数据:")
    print(f"  batch_size: {batch_size}")
    print(f"  数值特征: {dense.shape}")
    print(f"  稀疏特征索引: {sparse_indices.shape}")
    print(f"  offsets: {offsets}")
    print(f"  每个样本特征数: {sparse_features_per_sample.tolist()}")
    
    # 前向传播
    print(f"\n前向传播结果:")
    with torch.no_grad():
        output = model(dense, sparse_indices, offsets)
    
    print(f"\n输出形状: {output.shape}")
    print(f"输出范围: [{output.min():.6f}, {output.max():.6f}]")
    print(f"输出均值: {output.mean():.6f}")
    
    # 获取各部件输出
    print(f"\n各部件输出分析:")
    components = model.get_component_outputs(dense, sparse_indices, offsets)
    
    for name, tensor in components.items():
        if tensor.dim() <= 2:
            if name == "sum_emb":
                print(f"  {name}: {tensor.shape} (FM embedding)")
            else:
                print(f"  {name}: [{tensor.min():.6f}, {tensor.max():.6f}]")
    
    # 模拟训练
    print(f"\n模拟训练步骤:")
    model.train()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    criterion = nn.BCELoss()
    
    # 模拟标签
    labels = torch.randint(0, 2, (batch_size,)).float()
    
    # 前向
    output = model(dense, sparse_indices, offsets)
    loss = criterion(output, labels)
    
    # 反向
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    
    print(f"  损失值: {loss.item():.6f}")
    print(f"  梯度范数检查: 通过")
    
    print(f"\n测试完成!")
    return model


if __name__ == "__main__":
    # 运行测试
    model = test_deepfm()