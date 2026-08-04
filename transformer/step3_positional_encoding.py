"""
Step 3: Positional Encoding
============================
论文公式（Section 3.5）：

    PE(pos, 2i)   = sin(pos / 10000^(2i/d_model))
    PE(pos, 2i+1) = cos(pos / 10000^(2i/d_model))

pos  = 序列中的位置（第几个 token）
i    = 维度索引（第几个特征维）
d_model = 总维度（如 512）

运行方式：
    python step3_positional_encoding.py
"""

import math
import torch
import torch.nn as nn


class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=5000, dropout=0.1):
        super().__init__()
        self.dropout = nn.Dropout(dropout)

        # ── 预计算所有位置的编码，存为 buffer（不参与梯度）──────
        pe = torch.zeros(max_len, d_model)                          # (max_len, d_model)

        position = torch.arange(0, max_len).unsqueeze(1).float()   # (max_len, 1)

        # 用 log 空间计算除数，数值更稳定
        # div_term[i] = 1 / 10000^(2i/d_model)
        div_term = torch.exp(
            torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model)
        )                                                            # (d_model/2,)

        pe[:, 0::2] = torch.sin(position * div_term)   # 偶数维 → sin
        pe[:, 1::2] = torch.cos(position * div_term)   # 奇数维 → cos

        pe = pe.unsqueeze(0)                            # (1, max_len, d_model)
        self.register_buffer('pe', pe)

    def forward(self, x):
        """
        x : (B, seq, d_model)  token 嵌入
        返回: (B, seq, d_model)  嵌入 + 位置编码
        """
        x = x + self.pe[:, :x.size(1)]   # 广播到 batch 维
        return self.dropout(x)


# ══════════════════════════════════════════════════════════════════
# 测试与可视化
# ══════════════════════════════════════════════════════════════════
if __name__ == '__main__':
    d_model = 16   # 用小维度方便可视化
    max_len = 10
    pe_module = PositionalEncoding(d_model=d_model, max_len=max_len, dropout=0.0)
    pe = pe_module.pe[0]   # (max_len, d_model)

    # ── 测试1：形状和基本性质 ──────────────────────────────────
    print("=" * 55)
    print("【基本性质】")
    B, seq = 2, 6
    x = torch.zeros(B, seq, d_model)
    out = pe_module(x)
    print(f"  输入 shape : {x.shape}")
    print(f"  输出 shape : {out.shape}")
    print(f"  编码值范围 : [{pe.min():.3f}, {pe.max():.3f}]  (sin/cos 值域 [-1,1])")

    # ── 测试2：ASCII 热力图——观察各维度的波形 ─────────────────
    print()
    print("=" * 55)
    print("【位置编码热力图】行=位置 pos，列=维度 i")
    print("  符号含义：██=高正值  ▓▓=低正值  ░░=接近0  ··=负值")
    print()

    def to_char(v):
        if v > 0.6:  return '██'
        if v > 0.2:  return '▓▓'
        if v > -0.2: return '░░'
        return '··'

    header = '     ' + ''.join(f'{i:2d}' for i in range(d_model))
    print(header)
    for pos in range(max_len):
        row = f'pos{pos:2d} ' + ''.join(to_char(pe[pos, i].item()) for i in range(d_model))
        print(row)

    print()
    print("  观察：左边（低维）变化快（高频），右边（高维）变化慢（低频）")
    print("  每个 pos 的编码是唯一的，模型可以区分任意两个位置")

    # ── 测试3：任意偏移 k，PE(pos+k) 可由 PE(pos) 线性表示 ────
    print()
    print("=" * 55)
    print("【相对位置性质】PE(pos+k) 可由 PE(pos) 线性变换得到")
    print("  直觉：sin(a+b) = sin(a)cos(b) + cos(a)sin(b)")
    print("  → 偏移 k 对应一个固定的旋转矩阵，与 pos 无关")

    pos, k = 2, 3
    # 偶数维 i：sin(pos+k) = sin(pos)cos(k) + cos(pos)sin(k)
    i = 0
    freq = 1.0 / (10000 ** (2 * i / d_model))
    sin_pos_k = math.sin((pos + k) * freq)
    sin_reconstructed = math.sin(pos * freq) * math.cos(k * freq) + \
                        math.cos(pos * freq) * math.sin(k * freq)
    print(f"\n  sin(({pos}+{k})×freq) = {sin_pos_k:.6f}")
    print(f"  线性重建结果        = {sin_reconstructed:.6f}  ✓")

    # ── 测试4：不同位置的编码之间的距离 ──────────────────────
    print()
    print("=" * 55)
    print("【位置可区分性】相邻位置之间的余弦相似度")
    for pos in range(5):
        sim = torch.cosine_similarity(
            pe[pos].unsqueeze(0), pe[pos+1].unsqueeze(0)
        ).item()
        print(f"  cos(PE[{pos}], PE[{pos+1}]) = {sim:.4f}")
    print("  → 相邻位置相似但不相同，模型可以感知位置顺序")
