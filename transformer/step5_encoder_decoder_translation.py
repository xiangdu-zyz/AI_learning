"""
Step 5: 完整 Encoder-Decoder + 序列翻译任务
============================================
任务：序列逆序（seq2seq toy task）
  输入：[3, 1, 4, 1, 5]
  输出：[5, 1, 4, 1, 3]

选择逆序任务的原因：
  - 不需要外部数据集
  - 需要模型理解整个输入序列才能生成输出（不能靠局部模式作弊）
  - 收敛快，几分钟内可以看到效果
  - 验证 cross-attention 是否真的学会了"对齐"输入和输出

特殊 token：
  PAD=0, BOS=1（Begin Of Sequence）, EOS=2（End Of Sequence）
  实际数字 n → id = n + 3

运行方式：
    python step5_encoder_decoder_translation.py
"""

import math
import random
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

# ══════════════════════════════════════════════════════════════════
# 基础组件（来自 Step 1-3）
# ══════════════════════════════════════════════════════════════════

class ScaledDotProductAttention(nn.Module):
    def __init__(self, dropout=0.0):
        super().__init__()
        self.dropout = nn.Dropout(dropout)

    def forward(self, q, k, v, mask=None):
        d_k = q.size(-1)
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(d_k)
        if mask is not None:
            scores = scores.masked_fill(mask, float('-inf'))
        weights = self.dropout(F.softmax(scores, dim=-1))
        return torch.matmul(weights, v), weights


class MultiHeadAttention(nn.Module):
    def __init__(self, d_model, h, dropout=0.0):
        super().__init__()
        self.h = h; self.d_k = d_model // h
        self.W_q = nn.Linear(d_model, d_model, bias=False)
        self.W_k = nn.Linear(d_model, d_model, bias=False)
        self.W_v = nn.Linear(d_model, d_model, bias=False)
        self.W_o = nn.Linear(d_model, d_model, bias=False)
        self.attn = ScaledDotProductAttention(dropout)

    def forward(self, q, k, v, mask=None):
        B = q.size(0)
        def split(x): return x.view(B, -1, self.h, self.d_k).transpose(1, 2)
        def merge(x): return x.transpose(1, 2).contiguous().view(B, -1, self.h * self.d_k)
        out, w = self.attn(split(self.W_q(q)), split(self.W_k(k)), split(self.W_v(v)), mask)
        return self.W_o(merge(out)), w


class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=512, dropout=0.1):
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(max_len).unsqueeze(1).float()
        div = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer('pe', pe.unsqueeze(0))

    def forward(self, x):
        return self.dropout(x + self.pe[:, :x.size(1)])


class FeedForward(nn.Module):
    def __init__(self, d_model, d_ff, dropout=0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_model, d_ff), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
        )
    def forward(self, x): return self.net(x)


# ══════════════════════════════════════════════════════════════════
# Encoder
# ══════════════════════════════════════════════════════════════════

class EncoderLayer(nn.Module):
    def __init__(self, d_model, h, d_ff, dropout=0.1):
        super().__init__()
        self.self_attn = MultiHeadAttention(d_model, h, dropout)
        self.ff        = FeedForward(d_model, d_ff, dropout)
        self.norm1     = nn.LayerNorm(d_model)
        self.norm2     = nn.LayerNorm(d_model)
        self.drop      = nn.Dropout(dropout)

    def forward(self, x, src_mask=None):
        attn, _ = self.self_attn(x, x, x, src_mask)
        x = self.norm1(x + self.drop(attn))
        x = self.norm2(x + self.drop(self.ff(x)))
        return x


class Encoder(nn.Module):
    def __init__(self, d_model, h, d_ff, N, dropout=0.1):
        super().__init__()
        self.layers = nn.ModuleList([EncoderLayer(d_model, h, d_ff, dropout) for _ in range(N)])
        self.norm   = nn.LayerNorm(d_model)

    def forward(self, x, src_mask=None):
        for layer in self.layers:
            x = layer(x, src_mask)
        return self.norm(x)


# ══════════════════════════════════════════════════════════════════
# Decoder
# ══════════════════════════════════════════════════════════════════

class DecoderLayer(nn.Module):
    """
    三个子层：
    1. Masked Self-Attention  → 解码器不能看到未来的输出词
    2. Cross-Attention        → Q 来自解码器，K/V 来自编码器输出
    3. FFN
    每个子层都有残差 + LayerNorm
    """
    def __init__(self, d_model, h, d_ff, dropout=0.1):
        super().__init__()
        self.self_attn  = MultiHeadAttention(d_model, h, dropout)   # 子层1
        self.cross_attn = MultiHeadAttention(d_model, h, dropout)   # 子层2
        self.ff         = FeedForward(d_model, d_ff, dropout)
        self.norm1      = nn.LayerNorm(d_model)
        self.norm2      = nn.LayerNorm(d_model)
        self.norm3      = nn.LayerNorm(d_model)
        self.drop       = nn.Dropout(dropout)

    def forward(self, x, enc_out, tgt_mask=None, src_mask=None):
        # 子层1：Masked Self-Attention（防止看到未来）
        attn1, _   = self.self_attn(x, x, x, tgt_mask)
        x = self.norm1(x + self.drop(attn1))

        # 子层2：Cross-Attention（Q=解码器，K/V=编码器）
        attn2, cross_w = self.cross_attn(x, enc_out, enc_out, src_mask)
        x = self.norm2(x + self.drop(attn2))

        # 子层3：FFN
        x = self.norm3(x + self.drop(self.ff(x)))
        return x, cross_w


class Decoder(nn.Module):
    def __init__(self, d_model, h, d_ff, N, dropout=0.1):
        super().__init__()
        self.layers = nn.ModuleList([DecoderLayer(d_model, h, d_ff, dropout) for _ in range(N)])
        self.norm   = nn.LayerNorm(d_model)

    def forward(self, x, enc_out, tgt_mask=None, src_mask=None):
        cross_weights = None
        for layer in self.layers:
            x, cross_weights = layer(x, enc_out, tgt_mask, src_mask)
        return self.norm(x), cross_weights


# ══════════════════════════════════════════════════════════════════
# 完整 Encoder-Decoder 模型
# ══════════════════════════════════════════════════════════════════

class Seq2SeqTransformer(nn.Module):
    def __init__(self, vocab_size, d_model, h, d_ff, N, dropout=0.1):
        super().__init__()
        self.scale         = math.sqrt(d_model)
        self.src_embed     = nn.Embedding(vocab_size, d_model)
        self.tgt_embed     = nn.Embedding(vocab_size, d_model)
        self.src_pe        = PositionalEncoding(d_model, dropout=dropout)
        self.tgt_pe        = PositionalEncoding(d_model, dropout=dropout)
        self.encoder       = Encoder(d_model, h, d_ff, N, dropout)
        self.decoder       = Decoder(d_model, h, d_ff, N, dropout)
        self.output_proj   = nn.Linear(d_model, vocab_size)

        self._init_weights()

    def _init_weights(self):
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)

    def encode(self, src, src_mask=None):
        x = self.src_pe(self.src_embed(src) * self.scale)
        return self.encoder(x, src_mask)

    def decode(self, tgt, enc_out, tgt_mask=None, src_mask=None):
        x = self.tgt_pe(self.tgt_embed(tgt) * self.scale)
        return self.decoder(x, enc_out, tgt_mask, src_mask)

    def forward(self, src, tgt, src_mask=None, tgt_mask=None):
        enc_out = self.encode(src, src_mask)
        dec_out, cross_w = self.decode(tgt, enc_out, tgt_mask, src_mask)
        return self.output_proj(dec_out), cross_w


def make_causal_mask(sz, device):
    """生成上三角因果掩码 (1, 1, sz, sz)，屏蔽未来位置"""
    mask = torch.triu(torch.ones(sz, sz, dtype=torch.bool, device=device), diagonal=1)
    return mask.unsqueeze(0).unsqueeze(0)


# ══════════════════════════════════════════════════════════════════
# 数据集
# ══════════════════════════════════════════════════════════════════

PAD, BOS, EOS = 0, 1, 2
OFFSET = 3   # 实际数字 n 的 token id = n + OFFSET

class ReverseDataset(Dataset):
    """
    输入：随机数字序列  [3, 1, 4, 1, 5, 9, 2, 6]
    目标（含BOS/EOS）：[BOS, 6, 2, 9, 5, 1, 4, 1, 3, EOS]
    """
    def __init__(self, size=8000, seq_len=8, num_range=10):
        self.data = []
        random.seed(42)
        for _ in range(size):
            seq = [random.randint(0, num_range - 1) for _ in range(seq_len)]
            src = [n + OFFSET for n in seq]
            tgt = [BOS] + [n + OFFSET for n in reversed(seq)] + [EOS]
            self.data.append((src, tgt))

    def __len__(self): return len(self.data)

    def __getitem__(self, idx):
        src, tgt = self.data[idx]
        return torch.tensor(src), torch.tensor(tgt)


# ══════════════════════════════════════════════════════════════════
# 训练
# ══════════════════════════════════════════════════════════════════

def train():
    # ── 超参数 ─────────────────────────────────────────────────
    d_model    = 64
    h          = 4
    d_ff       = 256
    N          = 2
    dropout    = 0.1
    batch_size = 128
    epochs     = 30
    lr         = 5e-4
    vocab_size = 10 + OFFSET   # 0-9 数字 + PAD/BOS/EOS

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"使用设备：{device}")

    # ── 数据 ────────────────────────────────────────────────────
    dataset  = ReverseDataset(size=8000)
    n_train  = 7000
    n_val    = 1000
    train_ds = torch.utils.data.Subset(dataset, range(n_train))
    val_ds   = torch.utils.data.Subset(dataset, range(n_train, n_train + n_val))
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader   = DataLoader(val_ds,   batch_size=batch_size)

    # ── 模型 ────────────────────────────────────────────────────
    model = Seq2SeqTransformer(vocab_size, d_model, h, d_ff, N, dropout).to(device)
    print(f"参数量：{sum(p.numel() for p in model.parameters()):,}\n")

    optimizer = torch.optim.Adam(model.parameters(), lr=lr, betas=(0.9, 0.98), eps=1e-9)
    criterion = nn.CrossEntropyLoss(ignore_index=PAD)

    # ── 训练循环 ────────────────────────────────────────────────
    print(f"{'Epoch':>5}  {'训练Loss':>9}  {'Token准确率':>10}  {'完整序列准确率':>13}")
    print("-" * 48)

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss, tok_correct, tok_total = 0.0, 0, 0

        for src, tgt in train_loader:
            src, tgt = src.to(device), tgt.to(device)
            tgt_in  = tgt[:, :-1]   # 去掉最后一个 token（EOS）作为解码器输入
            tgt_out = tgt[:, 1:]    # 去掉第一个 token（BOS）作为训练目标

            T = tgt_in.size(1)
            tgt_mask = make_causal_mask(T, device)

            logits, _ = model(src, tgt_in, tgt_mask=tgt_mask)  # (B, T, vocab)

            loss = criterion(logits.reshape(-1, vocab_size), tgt_out.reshape(-1))
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            total_loss  += loss.item() * src.size(0)
            tok_correct += (logits.argmax(-1) == tgt_out).sum().item()
            tok_total   += tgt_out.numel()

        train_loss = total_loss / len(train_ds)
        tok_acc    = tok_correct / tok_total

        # 验证：逐 token 准确率 + 整条序列完全正确的比例
        model.eval()
        seq_correct, seq_total = 0, 0
        with torch.no_grad():
            for src, tgt in val_loader:
                src, tgt = src.to(device), tgt.to(device)
                tgt_in  = tgt[:, :-1]
                tgt_out = tgt[:, 1:]
                T = tgt_in.size(1)
                tgt_mask = make_causal_mask(T, device)
                logits, _ = model(src, tgt_in, tgt_mask=tgt_mask)
                preds = logits.argmax(-1)
                seq_correct += (preds == tgt_out).all(dim=1).sum().item()
                seq_total   += src.size(0)

        seq_acc = seq_correct / seq_total
        print(f"{epoch:>5}  {train_loss:>9.4f}  {tok_acc:>10.1%}  {seq_acc:>13.1%}")

    # ── 推理示例 ────────────────────────────────────────────────
    print("\n" + "=" * 55)
    print("【贪心解码推理】")
    model.eval()

    def greedy_decode(src_ids, max_len=20):
        src = torch.tensor([src_ids]).to(device)
        enc_out = model.encode(src)
        tgt = torch.tensor([[BOS]]).to(device)
        for _ in range(max_len):
            T = tgt.size(1)
            tgt_mask = make_causal_mask(T, device)
            dec_out, cross_w = model.decode(tgt, enc_out, tgt_mask)
            next_token = model.output_proj(dec_out[:, -1]).argmax(-1, keepdim=True)
            tgt = torch.cat([tgt, next_token], dim=1)
            if next_token.item() == EOS:
                break
        tokens = tgt[0, 1:].tolist()
        if EOS in tokens:
            tokens = tokens[:tokens.index(EOS)]
        return tokens, cross_w

    test_cases = [
        [3+OFFSET, 1+OFFSET, 4+OFFSET, 1+OFFSET, 5+OFFSET, 9+OFFSET, 2+OFFSET, 6+OFFSET],
        [1+OFFSET, 2+OFFSET, 3+OFFSET, 4+OFFSET, 5+OFFSET, 6+OFFSET, 7+OFFSET, 8+OFFSET],
        [9+OFFSET, 9+OFFSET, 9+OFFSET, 0+OFFSET, 0+OFFSET, 0+OFFSET, 1+OFFSET, 1+OFFSET],
    ]

    for src_ids in test_cases:
        src_nums  = [i - OFFSET for i in src_ids]
        pred_ids, cross_w = greedy_decode(src_ids)
        pred_nums = [i - OFFSET for i in pred_ids]
        expected  = list(reversed(src_nums))
        ok = "✓" if pred_nums == expected else "✗"
        print(f"  {ok} 输入: {src_nums}")
        print(f"      预测: {pred_nums}")
        print(f"      期望: {expected}")
        print()

    # ── 可视化 cross-attention 权重（最后一个样本）──────────────
    print("=" * 55)
    print("【Cross-Attention 可视化】最后一个解码层，头 0")
    print("  行 = 解码器输出位置（输出序列），列 = 编码器输入位置（输入序列）")
    print("  权重高 → 生成该输出时主要参考了对应的输入位置\n")
    src_ids  = test_cases[0]
    src_nums = [i - OFFSET for i in src_ids]

    with torch.no_grad():
        pred_ids, cross_w = greedy_decode(src_ids)

    # cross_w : (1, h, tgt_len, src_len)
    w = cross_w[0, 0].cpu()   # 头 0，(tgt_len, src_len)
    pred_nums = [i - OFFSET for i in pred_ids]

    header = '       ' + '  '.join(f'{n}' for n in src_nums)
    print(header)
    for i, out_n in enumerate(pred_nums):
        if i >= w.size(0): break
        row_vals = '  '.join(f'{w[i,j]:.2f}' for j in range(w.size(1)))
        print(f"  [{out_n}]  {row_vals}")

    print("\n  理想情况：生成位置 i 的输出时，应主要关注输入的第 (n-1-i) 个位置")


if __name__ == '__main__':
    train()
