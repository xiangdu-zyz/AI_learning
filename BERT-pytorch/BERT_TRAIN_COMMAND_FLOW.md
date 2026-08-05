# `bert` 训练命令执行流程示例

本文档解释下面这条训练命令在当前代码中会怎么执行：

```bash
bert \
  -c data/corpus.small \
  -v data/vocab.small \
  -o output/bert.model \
  -hs 64 \
  -l 2 \
  -a 2 \
  -s 32 \
  -b 2 \
  -e 1 \
  -w 0
```

这条命令做的是 BERT 预训练，不是分类、问答或推理。训练目标包含两个：

- MLM：Masked Language Model，预测被 `<mask>` 遮住的 token。
- NSP：Next Sentence Prediction，判断第二句话是否是第一句话的下一句。

## 1. 命令入口在哪里

`bert` 是项目安装后注册的 console script，入口定义在 `setup.py`：

```python
entry_points={
    'console_scripts': [
        'bert = bert_pytorch.__main__:train',
        'bert-vocab = bert_pytorch.dataset.vocab:build',
    ]
}
```

所以运行 `bert ...` 等价于调用：

```python
bert_pytorch.__main__.train()
```

## 2. 命令参数会解析成什么

训练入口在 `bert_pytorch/__main__.py`：

```python
parser.add_argument("-c", "--train_dataset", required=True, type=str)
parser.add_argument("-v", "--vocab_path", required=True, type=str)
parser.add_argument("-o", "--output_path", required=True, type=str)
parser.add_argument("-hs", "--hidden", type=int, default=256)
parser.add_argument("-l", "--layers", type=int, default=8)
parser.add_argument("-a", "--attn_heads", type=int, default=8)
parser.add_argument("-s", "--seq_len", type=int, default=20)
parser.add_argument("-b", "--batch_size", type=int, default=64)
parser.add_argument("-e", "--epochs", type=int, default=10)
parser.add_argument("-w", "--num_workers", type=int, default=5)
```

对当前命令来说，核心参数是：

```text
train_dataset = data/corpus.small
vocab_path    = data/vocab.small
output_path   = output/bert.model

hidden        = 64
layers        = 2
attn_heads    = 2
seq_len       = 32

batch_size    = 2
epochs        = 1
num_workers   = 0
```

没有传 `-t/--test_dataset`，所以本次没有测试集，只训练。

## 3. 当前词表是什么样子

训练开始时会先加载词表：

```python
vocab = WordVocab.load_vocab(args.vocab_path)
```

当前 `data/vocab.small` 的词表大小是 26：

```text
0   <pad>
1   <unk>
2   <eos>
3   <sos>
4   <mask>
5   很
6   语言
7   一个
8   今天
9   使用
10  公园
11  去
12  喜欢
13  处理BERT
14  天气
15  好我们
16  学习
17  我
18  散步
19  是
20  有趣Transformer
21  机制
22  模型
23  注意力
24  深度
25  自然
```

注意：当前词表里有 `处理BERT`、`好我们`、`有趣Transformer`，这是因为构建词表时代码把 tab
直接删掉了。训练数据读取时又会按 tab 拆成两句话，所以第一行里的 `处理` 和 `BERT` 会分别查词表，
但当前词表里没有它们，最后会变成 `<unk>`，也就是 id `1`。

例如第一行语料：

```text
我 喜欢 自然 语言 处理	BERT 是 一个 语言 模型
```

被 `BERTDataset` 按 tab 拆成：

```text
t1 = 我 喜欢 自然 语言 处理
t2 = BERT 是 一个 语言 模型
```

按当前词表转 id：

```text
t1:
我    -> 17
喜欢  -> 12
自然  -> 25
语言  -> 6
处理  -> 1   # 当前词表没有，变成 <unk>

t2:
BERT  -> 1   # 当前词表没有，变成 <unk>
是    -> 19
一个  -> 7
语言  -> 6
模型  -> 22
```

## 4. 数据集如何构造训练样本

训练入口会创建数据集：

```python
train_dataset = BERTDataset(
    args.train_dataset,
    vocab,
    seq_len=args.seq_len,
    corpus_lines=args.corpus_lines,
    on_memory=args.on_memory,
)
```

代入当前命令后相当于：

```python
train_dataset = BERTDataset(
    "data/corpus.small",
    vocab,
    seq_len=32,
    corpus_lines=None,
    on_memory=True,
)
```

`on_memory=True` 是默认值，所以 `BERTDataset` 会一次性把语料读到内存：

```python
self.lines = [line[:-1].split("\t") for line in f]
```

当前 `data/corpus.small` 有 3 行，所以：

```python
len(train_dataset) == 3
```

每次取一条数据时，会执行：

```python
t1, t2, is_next_label = self.random_sent(item)
t1_random, t1_label = self.random_word(t1)
t2_random, t2_label = self.random_word(t2)
```

这里有两个随机过程：

- `random_sent()`：50% 概率保留真实第二句，标签 `is_next=1`；50% 概率换成随机第二句，标签 `is_next=0`。
- `random_word()`：每个 token 有 15% 概率成为 MLM 预测目标。

MLM 选中某个 token 后：

```text
80% 替换成 <mask>
10% 替换成随机 token id
10% 保持原 token id 不变
```

## 5. 根据当前词表举一个训练样本

假设这次随机过程保留第一行的真实第二句，也就是：

```text
is_next = 1
```

再假设 MLM 选中了 `语言` 和 `一个`，并且都替换成 `<mask>`。那么输入会从：

```text
我 喜欢 自然 语言 处理    BERT 是 一个 语言 模型
```

变成：

```text
<sos> 我 喜欢 自然 <mask> <unk> <eos> <unk> 是 <mask> 语言 模型 <eos>
```

对应 id 是：

```text
<sos>  -> 3
我     -> 17
喜欢   -> 12
自然   -> 25
<mask> -> 4
<unk>  -> 1
<eos>  -> 2
<unk>  -> 1
是     -> 19
<mask> -> 4
语言   -> 6
模型   -> 22
<eos>  -> 2
```

因为 `seq_len=32`，后面补 `<pad>`，也就是 id `0`：

```python
bert_input = [
    3, 17, 12, 25, 4, 1, 2,
    1, 19, 4, 6, 22, 2,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
]
```

`bert_label` 只在被 MLM 选中的位置保存原始 token id，其他位置都是 `0`：

```python
bert_label = [
    0, 0, 0, 0, 6, 0, 0,
    0, 0, 7, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
]
```

这里位置 4 的答案是 `语言 -> 6`，位置 9 的答案是 `一个 -> 7`。

`segment_label` 标记每个 token 属于第几句话：

```python
segment_label = [
    1, 1, 1, 1, 1, 1, 1,
    2, 2, 2, 2, 2, 2,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
]
```

最终一条样本返回：

```python
{
    "bert_input": tensor([...]),
    "bert_label": tensor([...]),
    "segment_label": tensor([...]),
    "is_next": tensor(1),
}
```

## 6. DataLoader 如何组 batch

训练入口创建 DataLoader：

```python
train_data_loader = DataLoader(
    train_dataset,
    batch_size=args.batch_size,
    num_workers=args.num_workers,
)
```

代入当前参数：

```python
train_data_loader = DataLoader(train_dataset, batch_size=2, num_workers=0)
```

当前数据集只有 3 条，`batch_size=2`，所以一个 epoch 有 2 个 batch：

```text
batch 0: 2 条样本
batch 1: 1 条样本
```

每个 batch 中主要张量形状是：

```text
bert_input      [batch_size, 32]
bert_label      [batch_size, 32]
segment_label   [batch_size, 32]
is_next         [batch_size]
```

## 7. 训练模型框架

这一节单独解释本命令创建出来的模型结构。

训练入口构建 BERT encoder：

```python
bert = BERT(
    len(vocab),
    hidden=args.hidden,
    n_layers=args.layers,
    attn_heads=args.attn_heads,
)
```

代入当前参数：

```python
bert = BERT(vocab_size=26, hidden=64, n_layers=2, attn_heads=2)
```

然后 `BERTTrainer` 会把它包成完整预训练模型：

```python
self.model = BERTLM(bert, vocab_size)
```

所以实际训练的是：

```text
BERTLM
  ├── BERT encoder
  │   ├── BERTEmbedding
  │   │   ├── TokenEmbedding(vocab_size=26, hidden=64)
  │   │   ├── PositionalEmbedding(hidden=64)
  │   │   └── SegmentEmbedding(num_segments=3, hidden=64)
  │   ├── TransformerBlock 1
  │   │   ├── MultiHeadedAttention(heads=2, d_k=32)
  │   │   └── FeedForward(64 -> 256 -> 64)
  │   └── TransformerBlock 2
  │       ├── MultiHeadedAttention(heads=2, d_k=32)
  │       └── FeedForward(64 -> 256 -> 64)
  ├── NextSentencePrediction: Linear(64 -> 2) + LogSoftmax
  └── MaskedLanguageModel: Linear(64 -> 26) + LogSoftmax
```

当前配置下：

```text
vocab_size = 26
hidden     = 64
layers     = 2
heads      = 2
d_k        = hidden / heads = 32
ff_hidden  = hidden * 4 = 256
seq_len    = 32
```

模型参数量约为：

```text
BERT encoder 参数量: 101824
BERTLM 总参数量:    103644
```

### 7.1 Embedding 层

输入 `bert_input` 是 token id：

```text
[batch_size, seq_len] = [2, 32]
```

`BERTEmbedding` 会把三种 embedding 相加：

```python
x = self.token(sequence) + self.position(sequence) + self.segment(segment_label)
```

三种 embedding 含义是：

```text
TokenEmbedding       当前 token 是什么，例如 "语言" 的 id 是 6
PositionalEmbedding  当前 token 在序列第几个位置
SegmentEmbedding     当前 token 属于第一句、第二句还是 padding
```

输出形状：

```text
[2, 32, 64]
```

#### 7.1.1 Embedding 代码是怎么实现的

Embedding 相关代码在 `bert_pytorch/model/embedding/` 下，核心入口是：

```python
class BERTEmbedding(nn.Module):
    def __init__(self, vocab_size, embed_size, dropout=0.1):
        super().__init__()
        self.token = TokenEmbedding(vocab_size=vocab_size, embed_size=embed_size)
        self.position = PositionalEmbedding(d_model=self.token.embedding_dim)
        self.segment = SegmentEmbedding(embed_size=self.token.embedding_dim)
        self.dropout = nn.Dropout(p=dropout)
        self.embed_size = embed_size

    def forward(self, sequence, segment_label):
        x = self.token(sequence) + self.position(sequence) + self.segment(segment_label)
        return self.dropout(x)
```

也就是说，`BERTEmbedding` 本身不只是一张词向量表，而是把三种向量加起来：

```text
最终输入向量 =
TokenEmbedding
+ PositionalEmbedding
+ SegmentEmbedding
```

`TokenEmbedding` 的实现很短：

```python
class TokenEmbedding(nn.Embedding):
    def __init__(self, vocab_size, embed_size=512):
        super().__init__(vocab_size, embed_size, padding_idx=0)
```

它继承 PyTorch 的 `nn.Embedding`。当前训练命令里：

```text
vocab_size = 26
embed_size = hidden = 64
```

所以它本质上是一张 `26 x 64` 的表。输入 token id：

```text
[3, 17, 12, 25, 6]
```

会查表变成：

```text
[5, 64]
```

如果放进 batch，并且 `seq_len=32`，形状就是：

```text
[batch_size, 32, 64]
```

`padding_idx=0` 表示 `<pad>` 对应的 id 0 是 padding。

`PositionalEmbedding` 用 sin/cos 公式提前算好位置向量：

```python
pe[:, 0::2] = torch.sin(position * div_term)
pe[:, 1::2] = torch.cos(position * div_term)
pe = pe.unsqueeze(0)
self.register_buffer('pe', pe)
```

forward 时按当前序列长度截取：

```python
def forward(self, x):
    return self.pe[:, :x.size(1)]
```

如果输入长度是 32，它返回：

```text
[1, 32, 64]
```

`SegmentEmbedding` 也是 `nn.Embedding`：

```python
class SegmentEmbedding(nn.Embedding):
    def __init__(self, embed_size=512):
        super().__init__(3, embed_size, padding_idx=0)
```

它只有 3 类 segment：

```text
0: padding
1: 第一句
2: 第二句
```

所以如果 `segment_label` 是：

```text
[1, 1, 1, 2, 2, 0, 0]
```

它会查出每个位置对应的 segment 向量。

最后三者形状可以相加：

```text
TokenEmbedding:      [batch, seq_len, 64]
PositionalEmbedding: [1, seq_len, 64]
SegmentEmbedding:    [batch, seq_len, 64]
```

相加后得到：

```text
[batch, seq_len, 64]
```

这就是送进后面 TransformerBlock 的输入。

#### 7.1.2 Embedding 是否需要训练

不能简单说 embedding 都是提前做好的、不需要训练。这个项目里的 embedding 分两类：

```text
需要训练：
TokenEmbedding
SegmentEmbedding

不需要训练：
PositionalEmbedding
```

`TokenEmbedding` 是词向量表，例如：

```text
语言(id=6) -> 64 维向量
我(id=17)  -> 64 维向量
```

这张表一开始是随机初始化的，训练过程中会通过反向传播不断更新，所以它需要训练。

`SegmentEmbedding` 也是 `nn.Embedding`，用于表示第一句、第二句和 padding，也会参与训练。

只有 `PositionalEmbedding` 是固定的。它通过 sin/cos 公式提前算好，并用 `register_buffer` 存起来，
不是模型参数，不会被优化器更新。

所以准确说：

```text
embedding 层整体参与训练；
其中 token/segment embedding 会训练；
position embedding 在这个项目里是固定的。
```

### 7.2 Padding mask

BERT forward 里先创建 mask：

```python
mask = (x > 0).unsqueeze(1).repeat(1, x.size(1), 1).unsqueeze(1)
```

因为 `<pad>` 的 id 是 0，所以 `x > 0` 可以区分真实 token 和 padding：

```text
真实 token: id > 0
padding:   id = 0
```

这个 mask 会传给 attention，避免模型关注 padding 位置。

### 7.3 Multi-head self-attention

每个 `TransformerBlock` 里执行 self-attention：

```python
x = self.input_sublayer(
    x,
    lambda _x: self.attention.forward(_x, _x, _x, mask=mask)
)
```

这里 query、key、value 都来自同一个输入，所以是 encoder-only self-attention。

当前 `hidden=64`，`attn_heads=2`，所以每个 head 的维度：

```text
d_k = 64 / 2 = 32
```

attention 内部大致形状变化是：

```text
输入 x                 [2, 32, 64]
线性投影 Q/K/V         [2, 32, 64]
拆成 2 个 head         [2, 2, 32, 32]
attention scores       [2, 2, 32, 32]
合并 heads             [2, 32, 64]
输出线性层             [2, 32, 64]
```

### 7.4 Feed-forward 层

attention 之后进入前馈网络：

```python
PositionwiseFeedForward(d_model=64, d_ff=256)
```

也就是：

```text
Linear(64 -> 256)
GELU
Dropout
Linear(256 -> 64)
```

每个位置独立做同样的前馈变换，输出形状仍然是：

```text
[2, 32, 64]
```

### 7.5 两个预训练预测头

`BERTLM.forward()`：

```python
x = self.bert(x, segment_label)
return self.next_sentence(x), self.mask_lm(x)
```

BERT encoder 输出：

```text
x: [2, 32, 64]
```

NSP 头只看第一个位置，也就是 `<sos>` / `[CLS]` 位置：

```python
self.linear(x[:, 0])
```

输出：

```text
next_sent_output: [2, 2]
```

两类含义是：

```text
0: not_next
1: is_next
```

MLM 头会对每个位置预测词表里的 26 个 token：

```text
mask_lm_output: [2, 32, 26]
```

例如某个 `<mask>` 位置输出的是长度为 26 的 log-probability，训练目标可能是：

```text
位置 4 原词是 "语言"，标签 id 是 6
```

那这个位置的目标就是让模型把 id `6` 的概率调高。

## 8. Trainer 如何训练

训练入口创建 trainer：

```python
trainer = BERTTrainer(
    bert,
    len(vocab),
    train_dataloader=train_data_loader,
    test_dataloader=test_data_loader,
    lr=args.lr,
    betas=(args.adam_beta1, args.adam_beta2),
    weight_decay=args.adam_weight_decay,
    with_cuda=args.with_cuda,
    cuda_devices=args.cuda_devices,
    log_freq=args.log_freq,
)
```

当前命令没有显式传学习率参数，所以使用默认值：

```text
lr                = 1e-3
adam_beta1        = 0.9
adam_beta2        = 0.999
adam_weight_decay = 0.01
log_freq          = 10
with_cuda         = True
```

如果机器有可用 CUDA，就用 `cuda:0`；否则用 CPU：

```python
cuda_condition = torch.cuda.is_available() and with_cuda
self.device = torch.device("cuda:0" if cuda_condition else "cpu")
```

优化器是 Adam，并外面包了一层 warmup 学习率调度：

```python
self.optim = Adam(self.model.parameters(), lr=lr, betas=betas, weight_decay=weight_decay)
self.optim_schedule = ScheduledOptim(self.optim, self.bert.hidden, n_warmup_steps=10000)
```

loss 使用：

```python
self.criterion = nn.NLLLoss(ignore_index=0)
```

`ignore_index=0` 很重要，因为 `bert_label` 里没有被 mask 的位置都是 0，也就是 `<pad>` id。这样 MLM loss
只会计算真正需要预测的位置。

## 9. 一个 batch 的训练步骤

每个 batch 会进入 `BERTTrainer.iteration()`：

```python
for i, data in data_iter:
    data = {key: value.to(self.device) for key, value in data.items()}
    next_sent_output, mask_lm_output = self.model.forward(
        data["bert_input"],
        data["segment_label"],
    )
```

然后分别计算两个 loss：

```python
next_loss = self.criterion(next_sent_output, data["is_next"])
mask_loss = self.criterion(mask_lm_output.transpose(1, 2), data["bert_label"])
loss = next_loss + mask_loss
```

这里 `mask_lm_output` 原本是：

```text
[batch_size, seq_len, vocab_size]
```

而 PyTorch 的 `NLLLoss` 对序列分类要求类别维度在中间，所以要转成：

```text
[batch_size, vocab_size, seq_len]
```

也就是：

```python
mask_lm_output.transpose(1, 2)
```

训练模式下继续执行：

```python
self.optim_schedule.zero_grad()
loss.backward()
self.optim_schedule.step_and_update_lr()
```

也就是：

```text
清空梯度
-> 反向传播
-> 更新学习率
-> Adam 更新参数
```

## 10. Epoch 和 checkpoint 保存

训练入口最后执行：

```python
for epoch in range(args.epochs):
    trainer.train(epoch)
    trainer.save(epoch, args.output_path)
```

当前 `-e 1`，所以只跑：

```text
epoch = 0
```

训练完成后保存：

```python
output_path = file_path + ".ep%d" % epoch
lm_output_path = file_path + ".lm.ep%d" % epoch
```

代入 `-o output/bert.model` 和 `epoch=0`：

```text
output/bert.model.ep0       # 只保存 BERT encoder
output/bert.model.lm.ep0    # 保存完整 BERTLM，也就是 encoder + MLM/NSP head
```

如果这些文件已经存在，再运行这条命令会覆盖同名 checkpoint。

## 11. 完整执行链路

整体串起来是：

```text
Shell 执行 bert ...
  -> setup.py 注册的 bert console script
  -> bert_pytorch.__main__.train()
  -> argparse 解析训练参数
  -> WordVocab.load_vocab("data/vocab.small")
  -> BERTDataset("data/corpus.small", seq_len=32)
  -> DataLoader(batch_size=2, num_workers=0)
  -> BERT(vocab_size=26, hidden=64, layers=2, heads=2)
  -> BERTTrainer 把 BERT 包成 BERTLM
  -> epoch 0
  -> 每个 batch 构造 MLM/NSP 随机训练样本
  -> BERTLM forward
  -> next_loss + mask_loss
  -> backward
  -> ScheduledOptim 更新学习率并执行 Adam step
  -> 保存 output/bert.model.ep0
  -> 保存 output/bert.model.lm.ep0
```

这条命令使用的是极小语料和小模型配置，适合验证代码流程和理解 BERT 预训练机制，不适合期待稳定的真实语言模型效果。
