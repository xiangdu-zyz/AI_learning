# BERT-pytorch 项目运行、训练 Pipeline 与代码解释

这份说明按“从源码跑起来 -> 准备数据 -> 构建词表 -> 训练 -> 查看效果 -> 阅读代码”的顺序整理。

## 1. 项目是做什么的

这个项目是一个简化版 BERT 预训练实现，主要用于学习 BERT 的结构和预训练流程。

它实现了两个 BERT 预训练任务：

- MLM, Masked Language Model：随机遮住输入中的一部分词，让模型预测原词。
- NSP, Next Sentence Prediction：判断第二句话是不是第一句话的下一句。

它不是一个开箱即用的中文分类、问答或向量服务项目。它的核心目标是：给定你自己的语料，从头训练一个小型 BERT 编码器。

## 2. 项目结构

```text
BERT-pytorch/
├── bert_pytorch/
│   ├── __main__.py                  # 命令行训练入口，提供 bert 命令
│   ├── dataset/
│   │   ├── dataset.py               # BERTDataset，构造 MLM/NSP 训练样本
│   │   └── vocab.py                 # WordVocab，构建和保存词表
│   ├── model/
│   │   ├── bert.py                  # BERT 编码器主体
│   │   ├── language_model.py        # BERTLM，MLM + NSP 预测头
│   │   ├── transformer.py           # TransformerBlock
│   │   ├── attention/               # self-attention 实现
│   │   ├── embedding/               # token/position/segment embedding
│   │   └── utils/                   # feed-forward、layer norm、GELU
│   └── trainer/
│       ├── pretrain.py              # 训练循环、loss、保存模型
│       └── optim_schedule.py        # Transformer 学习率 warmup schedule
├── data/
│   ├── corpus.small                 # 示例语料
│   └── vocab.small                  # 构建出来的词表
├── output/                          # 训练输出模型
├── probe_mlm.py                     # 查看 MLM/NSP 预测效果的脚本
├── requirements.txt
├── setup.py
└── README.md
```

## 3. 跑起来

先在项目根目录安装本地包：

```bash
python -m pip install -e .
```

如果 pip 使用的镜像报 SSL、Proxy 或 ConnectionResetError，可以临时切到官方源：

```bash
python -m pip install -i https://pypi.org/simple -e .
```

安装后会注册两个命令：

```text
bert-vocab    # 构建词表
bert          # 训练模型
```

对应关系在 `setup.py` 中：

```python
entry_points={
    'console_scripts': [
        'bert = bert_pytorch.__main__:train',
        'bert-vocab = bert_pytorch.dataset.vocab:build',
    ]
}
```

## 4. 数据格式

语料文件要求每一行包含两句话，中间用 tab 分隔。

每句话内部需要提前分词，词之间用空格分开：

```text
我 喜欢 自然 语言 处理	BERT 是 一个 语言 模型
今天 天气 很 好	我们 去 公园 散步
深度 学习 很 有趣	Transformer 使用 注意力 机制
```

注意：

- 一行只能有一对句子。
- 两句话中间必须是 tab，不是普通空格。
- 这个项目不自带中文分词器，所以中文语料要先分好词。

## 5. 训练 Pipeline

### 5.1 构建词表

```bash
bert-vocab -c data/corpus.small -o data/vocab.small
```

可选参数：

```bash
bert-vocab \
  -c data/corpus.small \
  -o data/vocab.small \
  -s 30000 \
  -m 2
```

参数含义：

```text
-c / --corpus_path    语料路径
-o / --output_path    词表保存路径
-s / --vocab_size     最大词表大小，默认不限制
-m / --min_freq       最小词频，默认 1
-e / --encoding       文件编码，默认 utf-8
```

词表会自动加入特殊 token：

```text
<pad>   id 0，padding
<unk>   id 1，未知词
<eos>   id 2，在本项目中当作 [SEP]
<sos>   id 3，在本项目中当作 [CLS]
<mask>  id 4，MLM 遮盖 token
```

### 5.2 训练一个小模型

快速测试建议先用很小的模型：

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

训练参数：

```text
-c / --train_dataset    训练语料
-t / --test_dataset     测试语料，可选
-v / --vocab_path       词表路径
-o / --output_path      模型输出前缀

-hs / --hidden          hidden size，默认 256
-l / --layers           Transformer 层数，默认 8
-a / --attn_heads       attention head 数，默认 8
-s / --seq_len          最大序列长度，默认 20

-b / --batch_size       batch size，默认 64
-e / --epochs           epoch 数，默认 10
-w / --num_workers      DataLoader worker 数

--with_cuda             是否使用 CUDA，默认 True
--lr                    Adam 初始学习率，默认 1e-3
--log_freq              每多少 step 打印一次日志
```

训练输出示例：

```text
output/bert.model.ep0       # 只包含 BERT encoder
output/bert.model.lm.ep0    # 包含 BERTLM，也就是 encoder + MLM/NSP head
```

如果想用脚本查看 `<mask>` 预测结果，应使用 `*.lm.ep*` 文件。

### 5.3 查看训练效果

用 `probe_mlm.py` 看 MLM 和 NSP 预测：

```bash
python probe_mlm.py \
  --vocab data/vocab.small \
  --model output/bert.model.lm.ep0 \
  --text "我 喜欢 <mask> 语言 处理" \
  --text2 "BERT 是 一个 语言 模型" \
  --seq-len 32 \
  --topk 5
```

输出包含：

```text
Next sentence probability:
  not_next: ...
  is_next : ...

Mask position ... predictions:
  自然    ...
  深度    ...
  ...
```

当前示例语料太小，预测结果通常会很随机。想看到稳定效果，需要更多语料、更长训练和合适的模型规模。

## 6. 代码执行流程总览

整体训练链路如下：

```text
data/corpus.small
    |
    | bert-vocab
    v
data/vocab.small
    |
    | bert 命令
    v
bert_pytorch.__main__.train()
    |
    | 加载词表 WordVocab.load_vocab()
    | 构造 BERTDataset
    | 构造 DataLoader
    | 构造 BERT encoder
    | 构造 BERTTrainer
    v
BERTTrainer.train()
    |
    | batch 数据:
    |   bert_input
    |   bert_label
    |   segment_label
    |   is_next
    v
BERTLM.forward()
    |
    | BERT encoder
    | NextSentencePrediction head
    | MaskedLanguageModel head
    v
loss = next_loss + mask_loss
    |
    | backward
    | optimizer step
    v
save checkpoint
```

## 7. 入口代码：`bert_pytorch/__main__.py`

`train()` 是 `bert` 命令实际调用的函数。

核心流程：

```python
vocab = WordVocab.load_vocab(args.vocab_path)

train_dataset = BERTDataset(
    args.train_dataset,
    vocab,
    seq_len=args.seq_len,
    corpus_lines=args.corpus_lines,
    on_memory=args.on_memory,
)

train_data_loader = DataLoader(
    train_dataset,
    batch_size=args.batch_size,
    num_workers=args.num_workers,
)

bert = BERT(
    len(vocab),
    hidden=args.hidden,
    n_layers=args.layers,
    attn_heads=args.attn_heads,
)

trainer = BERTTrainer(...)
```

之后进入 epoch 循环：

```python
for epoch in range(args.epochs):
    trainer.train(epoch)
    trainer.save(epoch, args.output_path)
```

也就是说，命令行参数最终会控制：

- 数据路径
- 词表路径
- 模型大小
- batch size
- epoch 数
- 是否使用 GPU
- 学习率和 Adam 参数

## 8. 词表代码：`dataset/vocab.py`

`WordVocab` 的作用是把文本 token 映射成数字 id。

构建词表时，它会遍历语料：

```python
for line in texts:
    words = line.replace("\n", "").replace("\t", "").split()
    for word in words:
        counter[word] += 1
```

然后按词频排序，生成：

```text
itos: index to string，例如 ["<pad>", "<unk>", ...]
stoi: string to index，例如 {"<pad>": 0, "<unk>": 1, ...}
```

常用方法：

```python
vocab.to_seq("我 喜欢 自然", seq_len=8)
```

把词转成 id，并按 `seq_len` padding 或截断。

```python
vocab.from_seq([3, 5, 6, 2], join=True)
```

把 id 转回 token。

词表通过 pickle 保存：

```python
vocab.save_vocab(path)
WordVocab.load_vocab(path)
```

## 9. 数据集代码：`dataset/dataset.py`

`BERTDataset` 负责把原始语料变成训练 batch 中的一条样本。

它返回的每条数据是：

```python
{
    "bert_input": tensor(...),
    "bert_label": tensor(...),
    "segment_label": tensor(...),
    "is_next": tensor(...),
}
```

字段含义：

```text
bert_input      输入 token id，形如 [CLS] 句子1 [SEP] 句子2 [SEP]
bert_label      MLM 答案，只有被 mask 的位置保留原词 id，其他位置为 0
segment_label   句子段标记，第一句为 1，第二句为 2，padding 为 0
is_next         NSP 标签，1 表示原始下一句，0 表示随机句
```

### 9.1 `__getitem__`

每取一条样本时：

```python
t1, t2, is_next_label = self.random_sent(item)
t1_random, t1_label = self.random_word(t1)
t2_random, t2_label = self.random_word(t2)
```

先构造 NSP 样本，再对两句话做 MLM。

然后添加特殊符号：

```python
t1 = [self.vocab.sos_index] + t1_random + [self.vocab.eos_index]
t2 = t2_random + [self.vocab.eos_index]
```

在这个项目中：

```text
<sos> 相当于 [CLS]
<eos> 相当于 [SEP]
```

最后拼接、截断、padding：

```python
bert_input = (t1 + t2)[:self.seq_len]
bert_label = (t1_label + t2_label)[:self.seq_len]
```

### 9.2 `random_word`

实现 MLM。

对每个 token，有 15% 概率被选中作为预测目标：

```text
80% 替换成 <mask>
10% 替换成随机 token
10% 保持原 token 不变
```

被选中的位置，`bert_label` 保存原词 id。没被选中的位置，`bert_label` 是 0。

训练时 loss 使用：

```python
nn.NLLLoss(ignore_index=0)
```

所以 label 为 0 的位置不会参与 MLM loss。

### 9.3 `random_sent`

实现 NSP。

```python
if random.random() > 0.5:
    return t1, t2, 1
else:
    return t1, self.get_random_line(), 0
```

一半概率使用原始第二句，标签为 1；一半概率随机抽一句作为第二句，标签为 0。

## 10. 模型代码：`model/`

### 10.1 `BERT`

`model/bert.py` 中的 `BERT` 是编码器主体。

输入：

```text
x             token id，shape: [batch, seq_len]
segment_info  句子段 id，shape: [batch, seq_len]
```

先构造 padding mask：

```python
mask = (x > 0).unsqueeze(1).repeat(1, x.size(1), 1).unsqueeze(1)
```

然后进入 embedding：

```python
x = self.embedding(x, segment_info)
```

再依次通过多个 Transformer block：

```python
for transformer in self.transformer_blocks:
    x = transformer.forward(x, mask)
```

输出：

```text
[batch, seq_len, hidden]
```

### 10.2 `BERTEmbedding`

`model/embedding/bert.py` 中三种 embedding 相加：

```python
x = self.token(sequence) + self.position(sequence) + self.segment(segment_label)
```

分别表示：

```text
TokenEmbedding       词本身的 embedding
PositionalEmbedding  位置编码，使用 sin/cos
SegmentEmbedding     第一句/第二句标记
```

### 10.3 `TransformerBlock`

`model/transformer.py` 中一个 block 包含：

```text
MultiHeadedAttention
PositionwiseFeedForward
SublayerConnection
Dropout
```

前向：

```python
x = self.input_sublayer(
    x,
    lambda _x: self.attention.forward(_x, _x, _x, mask=mask)
)
x = self.output_sublayer(x, self.feed_forward)
```

这是 encoder-only self-attention，query/key/value 都来自同一个输入。

### 10.4 Attention

`model/attention/single.py` 实现 scaled dot-product attention：

```python
scores = torch.matmul(query, key.transpose(-2, -1)) / math.sqrt(query.size(-1))
```

如果有 padding mask，会把 padding 位置设成极小值：

```python
scores = scores.masked_fill(mask == 0, -1e9)
```

再 softmax，最后加权 value：

```python
p_attn = F.softmax(scores, dim=-1)
return torch.matmul(p_attn, value), p_attn
```

### 10.5 `BERTLM`

`model/language_model.py` 把 BERT 编码器接上两个预测头：

```python
x = self.bert(x, segment_label)
return self.next_sentence(x), self.mask_lm(x)
```

`NextSentencePrediction` 使用第一个 token，也就是 `[CLS]`/`<sos>` 位置的输出：

```python
self.linear(x[:, 0])
```

输出 2 类：

```text
0: not_next
1: is_next
```

`MaskedLanguageModel` 对每个位置输出词表大小的分布：

```text
[batch, seq_len, vocab_size]
```

## 11. 训练代码：`trainer/pretrain.py`

`BERTTrainer` 初始化时会：

1. 选择 CPU/GPU。
2. 把 `BERT` 包成 `BERTLM`。
3. 创建 Adam optimizer。
4. 创建学习率 schedule。
5. 创建 loss。

核心 loss：

```python
next_loss = self.criterion(next_sent_output, data["is_next"])
mask_loss = self.criterion(mask_lm_output.transpose(1, 2), data["bert_label"])
loss = next_loss + mask_loss
```

这里：

- `next_loss` 训练 NSP。
- `mask_loss` 训练 MLM。
- 两个 loss 直接相加。

训练 step：

```python
self.optim_schedule.zero_grad()
loss.backward()
self.optim_schedule.step_and_update_lr()
```

保存模型：

```python
torch.save(self.bert.cpu(), output_path)
torch.save(self.model.cpu(), lm_output_path)
```

其中：

- `*.ep*` 只保存 BERT encoder。
- `*.lm.ep*` 保存完整 BERTLM，可以用来查看 MLM/NSP 预测。

## 12. 学习率调度：`trainer/optim_schedule.py`

这个类实现 Transformer 常见的 warmup 学习率：

```python
lr = d_model^-0.5 * min(step^-0.5, step * warmup^-1.5)
```

含义是：

- 训练初期学习率逐步升高。
- 超过 warmup steps 后学习率逐步下降。

## 13. 一个 batch 的数据形状

假设：

```text
batch_size = 2
seq_len = 32
hidden = 64
vocab_size = 30
```

则主要张量形状是：

```text
bert_input          [2, 32]
segment_label       [2, 32]
bert_label          [2, 32]
is_next             [2]

BERT output         [2, 32, 64]
NSP output          [2, 2]
MLM output          [2, 32, 30]
```

MLM loss 前会做一次 transpose：

```python
mask_lm_output.transpose(1, 2)
```

变成：

```text
[batch, vocab_size, seq_len]
```

这是 PyTorch `NLLLoss` 对多维分类输入要求的格式。

## 14. 常见问题

### 14.1 为什么训练结果很差

如果只用 `data/corpus.small` 这种几行语料，模型几乎学不到语言规律。需要更大的语料。

### 14.2 为什么要提前分词

项目内部用的是：

```python
sentence.split()
```

它只按空格切词，不会自动中文分词。

### 14.3 为什么 `<mask>` 不是 `[MASK]`

这个项目的特殊 token 是：

```text
<pad> <unk> <eos> <sos> <mask>
```

所以预测脚本和训练数据中应使用 `<mask>`。`probe_mlm.py` 兼容输入 `[MASK]`，会自动替换成 `<mask>`。

### 14.4 旧模型能不能直接看 mask 预测

旧的 `output/bert.model.ep0` 只保存了 encoder，不能直接看 MLM 词预测。

要重新训练，生成：

```text
output/bert.model.lm.ep0
```

然后用 `probe_mlm.py` 查看。

### 14.5 这个项目适合生产使用吗

更适合学习和实验。真实任务中通常会使用 Hugging Face `transformers` 里已经预训练好的 BERT/RoBERTa/DeBERTa 等模型，再做 fine-tune。

