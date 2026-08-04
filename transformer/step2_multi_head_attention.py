"""
Step 2: Multi-Head Attention
==============================
论文公式（Section 3.2.2）：

    MultiHead(Q, K, V) = Concat(head₁, ..., headₕ) W^O
    head_i = Attention(Q W_i^Q, K W_i^K, V W_i^V)

思路：
    - 与其在 d_model 维空间做一次注意力，
      不如把 Q/K/V 投影到 h 个低维子空间，分别做注意力，再拼接。
    - 每个头可以关注不同类型的语言关系（句法、指代、局部/全局...）

本文配置：h=8, d_model=512 → d_k = d_v = 512/8 = 64

运行方式：
    python step2_multi_head_attention.py
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F

# ── 复用 Step 1 的 ScaledDotProductAttention ──────────────────────
class ScaledDotProductAttention(nn.Module):
    def __init__(self, dropout=0.0):
        super().__init__()
        self.dropout = nn.Dropout(dropout)

    def forward(self, q, k, v, mask=None):
        d_k = q.size(-1)
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(d_k)
        if mask is not None:
            scores = scores.masked_fill(mask, float('-inf'))
        weights = F.softmax(scores, dim=-1)
        weights = self.dropout(weights)
        return torch.matmul(weights, v), weights


# ══════════════════════════════════════════════════════════════════
class MultiHeadAttention(nn.Module):
    """
    多头注意力。

    参数
    ----
    d_model : 输入/输出的总维度（如 512）
    h       : 注意力头数（如 8）
    dropout : 注意力权重上的 dropout 概率
    """

    def __init__(self, d_model, h, dropout=0.0):
        super().__init__()
        assert d_model % h == 0, "d_model 必须能被 h 整除"

        self.h       = h
        self.d_model = d_model
        self.d_k     = d_model // h   # 每个头的 key/query 维度
        self.d_v     = d_model // h   # 每个头的 value 维度

        # 四个线性投影：Q、K、V 的输入投影，以及输出投影
        # 注意：W^Q/K/V 的形状是 (d_model, h*d_k) = (d_model, d_model)
        # 一次矩阵乘法同时完成所有头的投影，效率更高
        self.W_q = nn.Linear(d_model, d_model, bias=False)
        self.W_k = nn.Linear(d_model, d_model, bias=False)
        self.W_v = nn.Linear(d_model, d_model, bias=False)
        self.W_o = nn.Linear(d_model, d_model, bias=False)

        self.attention = ScaledDotProductAttention(dropout=dropout)

    def _split_heads(self, x):
        """
        把 (B, seq, d_model) 拆成 (B, h, seq, d_k)，让每个头独立计算。

        步骤：
            (B, seq, d_model)
          → (B, seq, h, d_k)   reshape
          → (B, h, seq, d_k)   transpose，让 h 维在前，方便批量计算
        """
        B, seq, _ = x.size()
        x = x.view(B, seq, self.h, self.d_k)   # 切分出 h 个头
        return x.transpose(1, 2)                # (B, h, seq, d_k)

    def _merge_heads(self, x):
        """
        把 (B, h, seq, d_v) 合并回 (B, seq, d_model)，与 _split_heads 互为逆操作。

        步骤：
            (B, h, seq, d_v)
          → (B, seq, h, d_v)   transpose
          → (B, seq, h*d_v)    reshape = (B, seq, d_model)
        """
        B, h, seq, d_v = x.size()
        x = x.transpose(1, 2)                  # (B, seq, h, d_v)
        return x.contiguous().view(B, seq, -1) # (B, seq, d_model)

    def forward(self, q, k, v, mask=None):
        """
        参数
        ----
        q, k, v : (B, seq, d_model)
        mask    : (B, 1, seq_q, seq_k) 或 (B, 1, 1, seq_k)
                  在 h 维上会自动广播到所有头

        返回
        ----
        out     : (B, seq_q, d_model)
        weights : (B, h, seq_q, seq_k)  每个头的注意力权重
        """
        # ── 1. 线性投影：把输入映射到 Q/K/V 空间 ──────────────
        # 每次 Linear 输出 (B, seq, d_model)，包含所有头的投影结果
        Q = self.W_q(q)   # (B, seq_q, d_model)
        K = self.W_k(k)   # (B, seq_k, d_model)
        V = self.W_v(v)   # (B, seq_k, d_model)

        # ── 2. 拆分成 h 个头 ────────────────────────────────────
        Q = self._split_heads(Q)   # (B, h, seq_q, d_k)
        K = self._split_heads(K)   # (B, h, seq_k, d_k)
        V = self._split_heads(V)   # (B, h, seq_k, d_v)

        # ── 3. 每个头独立做 Scaled Dot-Product Attention ────────
        # mask 在 h 维广播，所有头共用同一个 mask
        # out : (B, h, seq_q, d_v)
        out, weights = self.attention(Q, K, V, mask=mask)

        # ── 4. 合并所有头 ────────────────────────────────────────
        out = self._merge_heads(out)   # (B, seq_q, d_model)

        # ── 5. 输出线性投影 W^O ──────────────────────────────────
        out = self.W_o(out)            # (B, seq_q, d_model)

        return out, weights


# ══════════════════════════════════════════════════════════════════
# 测试
# ══════════════════════════════════════════════════════════════════
if __name__ == '__main__':
    torch.manual_seed(0)

    B       = 2
    seq     = 6
    d_model = 512
    h       = 8

    mha = MultiHeadAttention(d_model=d_model, h=h, dropout=0.0)

    x = torch.randn(B, seq, d_model)   # 模拟编码器输入

    # ── 测试1：Self-Attention（Q=K=V=x）──────────────────────────
    print("=" * 55)
    print("【Self-Attention】Q = K = V = x")
    out, weights = mha(x, x, x)
    print(f"  输入  shape : {x.shape}")
    print(f"  输出  shape : {out.shape}")        # 期望 (2, 6, 512)
    print(f"  权重  shape : {weights.shape}")    # 期望 (2, 8, 6, 6)
    print(f"  权重行和（应为1）: {weights[0, 0].sum(dim=-1)}")

    # ── 测试2：Cross-Attention（解码器关注编码器输出）─────────────
    print()
    print("=" * 55)
    print("【Cross-Attention】Q 来自解码器，K/V 来自编码器")
    seq_dec = 4
    seq_enc = 6
    q_dec = torch.randn(B, seq_dec, d_model)
    k_enc = torch.randn(B, seq_enc, d_model)
    out2, weights2 = mha(q_dec, k_enc, k_enc)
    print(f"  Q（解码器）shape : {q_dec.shape}")
    print(f"  K/V（编码器）shape : {k_enc.shape}")
    print(f"  输出 shape : {out2.shape}")        # 期望 (2, 4, 512)
    print(f"  权重 shape : {weights2.shape}")    # 期望 (2, 8, 4, 6)

    # ── 测试3：带因果掩码的 Self-Attention（解码器自注意力）────────
    print()
    print("=" * 55)
    print("【Masked Self-Attention】解码器不能看到未来")
    L = seq
    causal_mask = torch.triu(torch.ones(L, L, dtype=torch.bool), diagonal=1)
    causal_mask = causal_mask.unsqueeze(0).unsqueeze(0)  # (1, 1, L, L) → 广播到 (B, h, L, L)
    out3, weights3 = mha(x, x, x, mask=causal_mask)
    print(f"  掩码 shape : {causal_mask.shape}（广播到所有 batch 和 head）")
    print(f"  输出 shape : {out3.shape}")
    print(f"\n  头 0 的注意力权重矩阵（行=query，列=key）:")
    print(weights3[0, 0].detach().round(decimals=3))
    print("  → 右上角应全为 0")

    # ── 测试4：验证参数量 ──────────────────────────────────────────
    print()
    print("=" * 55)
    print("【参数量验证】")
    total = sum(p.numel() for p in mha.parameters())
    expected = 4 * d_model * d_model   # W_q + W_k + W_v + W_o
    print(f"  实际参数量 : {total:,}")
    print(f"  理论参数量 : {expected:,}  (4 × {d_model} × {d_model})")
    print(f"  d_k per head = {d_model // h}  (={d_model}/{h})")
