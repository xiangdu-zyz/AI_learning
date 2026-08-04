"""
Step 1: Scaled Dot-Product Attention
=====================================
论文公式（Section 3.2.1）：

    Attention(Q, K, V) = softmax(Q K^T / sqrt(d_k)) V

形状约定：
    Q : (batch, seq_q, d_k)   — 查询
    K : (batch, seq_k, d_k)   — 键
    V : (batch, seq_k, d_v)   — 值
    输出: (batch, seq_q, d_v)

运行方式：
    python step1_scaled_dot_product_attention.py
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class ScaledDotProductAttention(nn.Module):
    def __init__(self, dropout=0.0):
        super().__init__()
        self.dropout = nn.Dropout(dropout)

    def forward(self, q, k, v, mask=None):
        """
        参数
        ----
        q    : (B, seq_q, d_k)
        k    : (B, seq_k, d_k)
        v    : (B, seq_k, d_v)
        mask : (B, seq_q, seq_k) bool 张量，True 的位置会被屏蔽（设为 -inf）

        返回
        ----
        out     : (B, seq_q, d_v)   加权聚合后的输出
        weights : (B, seq_q, seq_k) 注意力权重（可用于可视化）
        """
        d_k = q.size(-1)

        # ── 第一步：计算相似度得分 ──────────────────────────────
        # Q K^T → (B, seq_q, seq_k)
        # 每行 i 代表：query i 与所有 key 的点积
        scores = torch.matmul(q, k.transpose(-2, -1))   # (B, seq_q, seq_k)

        # ── 第二步：缩放 ────────────────────────────────────────
        # 除以 sqrt(d_k) 防止点积过大导致 softmax 梯度消失
        scores = scores / math.sqrt(d_k)

        # ── 第三步：掩码（可选）────────────────────────────────
        # 用于解码器：屏蔽未来位置；或用于 padding 位置
        if mask is not None:
            scores = scores.masked_fill(mask, float('-inf'))

        # ── 第四步：softmax → 注意力权重 ───────────────────────
        # 对 seq_k 维度做 softmax，权重之和 = 1
        weights = F.softmax(scores, dim=-1)             # (B, seq_q, seq_k)
        weights = self.dropout(weights)

        # ── 第五步：加权聚合 Value ──────────────────────────────
        # 每个 query 位置的输出 = 对所有 value 的加权和
        out = torch.matmul(weights, v)                  # (B, seq_q, d_v)

        return out, weights


# ══════════════════════════════════════════════════════════════════
# 手动测试：用小数值验证每一步
# ══════════════════════════════════════════════════════════════════
if __name__ == '__main__':
    torch.manual_seed(42)

    B     = 2    # batch size
    seq_q = 3    # query 序列长度（解码器侧）
    seq_k = 5    # key/value 序列长度（编码器侧）
    d_k   = 8    # key/query 维度
    d_v   = 16   # value 维度（可以与 d_k 不同）

    Q = torch.randn(B, seq_q, d_k)
    K = torch.randn(B, seq_k, d_k)
    V = torch.randn(B, seq_k, d_v)

    attn = ScaledDotProductAttention(dropout=0.0)
    out, weights = attn(Q, K, V)

    print("=" * 50)
    print("【无掩码】基本 attention 测试")
    print(f"  Q shape      : {Q.shape}")
    print(f"  K shape      : {K.shape}")
    print(f"  V shape      : {V.shape}")
    print(f"  输出 shape   : {out.shape}")       # 期望 (2, 3, 16)
    print(f"  权重 shape   : {weights.shape}")   # 期望 (2, 3, 5)
    print(f"  权重行和（应为1）: {weights[0].sum(dim=-1)}")

    # ── 验证 mask 效果 ──────────────────────────────────────────
    print()
    print("=" * 50)
    print("【因果掩码】模拟解码器自注意力（不能看到未来）")
    # seq_q == seq_k == 4 的自注意力
    L = 4
    Q2 = torch.randn(1, L, d_k)
    K2 = torch.randn(1, L, d_k)
    V2 = torch.randn(1, L, d_v)

    # 上三角掩码：位置 i 只能看到 j <= i
    # triu(k=1) 取对角线右上方（未来位置）→ 设为 True → 被屏蔽
    causal_mask = torch.triu(torch.ones(L, L, dtype=torch.bool), diagonal=1)
    causal_mask = causal_mask.unsqueeze(0)   # (1, L, L) — broadcast over batch

    print(f"  因果掩码（True=屏蔽）:")
    print(causal_mask[0].int())

    out2, weights2 = attn(Q2, K2, V2, mask=causal_mask)
    print(f"\n  注意力权重（行=query，列=key）:")
    print(weights2[0].detach().round(decimals=3))
    print("  → 上三角权重应全为 0（屏蔽未来）")

    # ── 直觉示例：极端得分下 softmax 的行为 ───────────────────
    print()
    print("=" * 50)
    print("【直觉验证】当某个 key 得分远高于其他时，权重集中在它上面")
    scores_demo = torch.tensor([[[1.0, 10.0, 1.0]]])   # (1,1,3)
    w_demo = F.softmax(scores_demo / math.sqrt(d_k), dim=-1)
    print(f"  得分: {scores_demo[0,0].tolist()}")
    print(f"  权重: {w_demo[0,0].detach().tolist()}")
    print("  → 得分最高的 key 获得绝大部分权重")
