"""
Step 4: 完整 Transformer Encoder + 文本分类
=============================================
任务：情感分类（toy dataset）
  - 词表 20 个词：0-9 为正面词，10-19 为负面词
  - 序列长度 12，label = 1（正面）若正面词 > 负面词，否则 0
  - 这是个需要理解整个序列才能做对的任务，适合验证 attention

模型结构：
    Embedding → PositionalEncoding
        → EncoderLayer × N     (MHA + FFN + Add&Norm)
        → 取 [CLS] 位置输出
        → Linear → 分类

运行方式：
    python step4_transformer_encoder_classify.py
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader


# ══════════════════════════════════════════════════════════════════
# 组件（来自 Step 1-3）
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
        weights = F.softmax(scores, dim=-1)
        weights = self.dropout(weights)
        return torch.matmul(weights, v), weights


class MultiHeadAttention(nn.Module):
    def __init__(self, d_model, h, dropout=0.0):
        super().__init__()
        assert d_model % h == 0
        self.h = h
        self.d_k = d_model // h
        self.W_q = nn.Linear(d_model, d_model, bias=False)
        self.W_k = nn.Linear(d_model, d_model, bias=False)
        self.W_v = nn.Linear(d_model, d_model, bias=False)
        self.W_o = nn.Linear(d_model, d_model, bias=False)
        self.attention = ScaledDotProductAttention(dropout)

    def forward(self, q, k, v, mask=None):
        B = q.size(0)
        def split(x):
            return x.view(B, -1, self.h, self.d_k).transpose(1, 2)
        def merge(x):
            return x.transpose(1, 2).contiguous().view(B, -1, self.h * self.d_k)
        Q, K, V = split(self.W_q(q)), split(self.W_k(k)), split(self.W_v(v))
        out, w = self.attention(Q, K, V, mask)
        return self.W_o(merge(out)), w


class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=512, dropout=0.1):
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(0, max_len).unsqueeze(1).float()
        print(pos)
        div = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        print(div)
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer('pe', pe.unsqueeze(0))

    def forward(self, x):
        return self.dropout(x + self.pe[:, :x.size(1)])


# ══════════════════════════════════════════════════════════════════
# Encoder 组件
# ══════════════════════════════════════════════════════════════════

class FeedForward(nn.Module):
    """Position-wise FFN：两层线性 + ReLU，内层维度 = 4 × d_model"""
    def __init__(self, d_model, d_ff, dropout=0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
        )

    def forward(self, x):
        return self.net(x)


class EncoderLayer(nn.Module):
    """
    单个编码器层 = 子层1（Self-Attention） + 子层2（FFN）
    每个子层都有残差连接和 LayerNorm：output = LayerNorm(x + Sublayer(x))
    """
    def __init__(self, d_model, h, d_ff, dropout=0.1):
        super().__init__()
        self.self_attn  = MultiHeadAttention(d_model, h, dropout)
        self.ff         = FeedForward(d_model, d_ff, dropout)
        self.norm1      = nn.LayerNorm(d_model)
        self.norm2      = nn.LayerNorm(d_model)
        self.dropout    = nn.Dropout(dropout)

    def forward(self, x, mask=None):
        # 子层1：Self-Attention + 残差
        attn_out, _ = self.self_attn(x, x, x, mask)
        x = self.norm1(x + self.dropout(attn_out))

        # 子层2：FFN + 残差
        x = self.norm2(x + self.dropout(self.ff(x)))
        return x


class TransformerEncoder(nn.Module):
    """
    完整编码器 = N 个 EncoderLayer 堆叠
    """
    def __init__(self, d_model, h, d_ff, N, dropout=0.1):
        super().__init__()
        self.layers = nn.ModuleList([EncoderLayer(d_model, h, d_ff, dropout) for _ in range(N)])
        self.norm   = nn.LayerNorm(d_model)

    def forward(self, x, mask=None):
        for layer in self.layers:
            x = layer(x, mask)
        return self.norm(x)


# ══════════════════════════════════════════════════════════════════
# 分类模型
# ══════════════════════════════════════════════════════════════════

class SentimentClassifier(nn.Module):
    """
    Embedding → PositionalEncoding → TransformerEncoder → CLS → Linear
    第 0 个位置是特殊 [CLS] token，其输出向量用于分类（类似 BERT）
    """
    def __init__(self, vocab_size, d_model, h, d_ff, N, num_classes, dropout=0.1):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, d_model)
        self.pe        = PositionalEncoding(d_model, dropout=dropout)
        self.encoder   = TransformerEncoder(d_model, h, d_ff, N, dropout)
        self.classifier = nn.Linear(d_model, num_classes)

        # 缩放嵌入，防止嵌入向量太小被位置编码淹没（论文做法）
        self.scale = math.sqrt(d_model)

    def forward(self, x):
        # x : (B, seq)  token ids
        emb = self.embedding(x) * self.scale   # (B, seq, d_model)
        emb = self.pe(emb)
        enc = self.encoder(emb)                 # (B, seq, d_model)
        cls = enc[:, 0]                         # 取 [CLS] 位置 (B, d_model)
        return self.classifier(cls)             # (B, num_classes)


# ══════════════════════════════════════════════════════════════════
# Toy Dataset
# ══════════════════════════════════════════════════════════════════

class SentimentDataset(Dataset):
    """
    词表 20 个词：0-9 正面，10-19 负面，20 = [CLS]
    序列格式：[CLS, w1, w2, ..., w12]  共 13 个 token
    标签：正面词数量 > 负面词数量 → 1，否则 → 0
    """
    def __init__(self, size=4000, seq_len=12):
        self.CLS  = 20
        self.data = []
        torch.manual_seed(99)
        for _ in range(size):
            tokens = torch.randint(0, 20, (seq_len,))
            pos_count = (tokens < 10).sum().item()
            neg_count = (tokens >= 10).sum().item()
            if pos_count == neg_count:   # 平票跳过，避免歧义
                continue
            label = 1 if pos_count > neg_count else 0
            seq = torch.cat([torch.tensor([self.CLS]), tokens])
            self.data.append((seq, label))

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        seq, label = self.data[idx]
        return seq, torch.tensor(label, dtype=torch.long)


# ══════════════════════════════════════════════════════════════════
# 训练
# ══════════════════════════════════════════════════════════════════

def train():
    # ── 超参数 ─────────────────────────────────────────────────
    d_model    = 64
    h          = 4
    d_ff       = 256
    N          = 2       # encoder 层数
    dropout    = 0.1
    batch_size = 64
    epochs     = 15
    lr         = 1e-3
    vocab_size = 21      # 0-19 普通词 + 20 CLS

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"使用设备：{device}")

    # ── 数据 ────────────────────────────────────────────────────
    dataset  = SentimentDataset(size=4000)
    n_train  = int(len(dataset) * 0.8)
    n_val    = len(dataset) - n_train
    train_ds, val_ds = torch.utils.data.random_split(dataset, [n_train, n_val],
                                                      generator=torch.Generator().manual_seed(42))
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader   = DataLoader(val_ds,   batch_size=batch_size)

    # ── 模型 ────────────────────────────────────────────────────
    model = SentimentClassifier(vocab_size, d_model, h, d_ff, N, num_classes=2, dropout=dropout)
    model = model.to(device)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"参数量：{total_params:,}\n")

    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()

    # ── 训练循环 ────────────────────────────────────────────────
    print(f"{'Epoch':>5}  {'训练Loss':>9}  {'训练Acc':>8}  {'验证Acc':>8}")
    print("-" * 40)

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss, correct, total = 0.0, 0, 0
        for seqs, labels in train_loader:
            seqs, labels = seqs.to(device), labels.to(device)
            logits = model(seqs)
            loss   = criterion(logits, labels)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * seqs.size(0)
            correct    += (logits.argmax(1) == labels).sum().item()
            total      += seqs.size(0)

        train_loss = total_loss / total
        train_acc  = correct / total

        model.eval()
        val_correct, val_total = 0, 0
        with torch.no_grad():
            for seqs, labels in val_loader:
                seqs, labels = seqs.to(device), labels.to(device)
                preds = model(seqs).argmax(1)
                val_correct += (preds == labels).sum().item()
                val_total   += seqs.size(0)
        val_acc = val_correct / val_total

        print(f"{epoch:>5}  {train_loss:>9.4f}  {train_acc:>7.1%}  {val_acc:>7.1%}")

    # ── 推理示例 ────────────────────────────────────────────────
    print("\n" + "=" * 55)
    print("【推理示例】（词 0-9 正面，词 10-19 负面）")
    model.eval()
    CLS = 20
    examples = [
        ([CLS, 1, 2, 3, 4, 5, 6, 11, 12, 13, 14, 15, 16], "正面词=6, 负面词=6，平票（难例）"),
        ([CLS, 1, 2, 3, 4, 5, 6, 7,  12, 13, 14, 15, 16], "正面词=7, 负面词=5，应为正面"),
        ([CLS, 1, 2, 13, 14, 15, 16, 17, 18, 19, 10, 11, 12], "正面词=2, 负面词=10，应为负面"),
    ]
    label_map = {0: "负面", 1: "正面"}
    with torch.no_grad():
        for tokens, desc in examples:
            x = torch.tensor([tokens]).to(device)
            logits = model(x)
            probs  = torch.softmax(logits, dim=-1)[0]
            pred   = logits.argmax(1).item()
            print(f"  {desc}")
            print(f"    预测：{label_map[pred]}  (正面概率 {probs[1]:.1%})")


if __name__ == '__main__':
    train()
